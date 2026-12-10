"""The Linux build for a project that runs Docker: as execdocker, never as the runner.

MCPs board tasks a8ee9b21 and 6c4516af, card 722ed843. A project that
declares the ``docker`` tag builds images and runs containers in its own
``make check`` (slime's staging image and browser smoke; the deploy suite's
small compose project). On diphtheria the runner's own user, ``corvis``, is in
the ``docker`` group, so ANY docker command a job ran as that user would
reach ``/var/run/docker.sock``: the production stack's daemon, its images,
its volumes and its running services. A suite that tears down what it
started would tear down production.

So a docker project's build never runs as the runner. The tree the runner
staged is copied into the home of ``execdocker``, a user MCPs'
``scripts/host/lib/fleet-exec-docker.sh`` creates OUTSIDE the docker group
with a rootless daemon of its own, and every install step and the recipe
run as that user through ``sudo -n -u execdocker`` with a cleared
environment whose ``DOCKER_HOST`` is that user's rootless socket. Three
facts, each measured by provisioning or by the host case in
``tests/test_dialect_linux_isolated.py``, make that an isolation rather than
a convention:

- ``execdocker`` cannot open ``/var/run/docker.sock`` (provision refuses to
  finish when it can), so a ``-H`` pointing back at the stack is refused by
  the kernel, not by this script.
- ``env -i`` starts the build from nothing, so no ``DOCKER_HOST``,
  ``DOCKER_CONTEXT`` or credential the runner carries reaches it.
- ``execdocker`` cannot read the runner's home (mode 750), which is why the
  tree is copied rather than read in place.

The runner keeps everything the protocol reads: the transcript and the
result file stay in the dispatch directory, appended to by the runner's own
shell around each ``sudo``. The copy is removed after the recipe, as root,
because a rootless container writes files under subordinate ids its user
cannot delete; a failure to remove it ends the script before the result is
written, which the collector reads as a crashed build rather than a pass. A
build stopped before that line leaves its copy, so the retire removes it too
(:func:`fleet.core.retire_script.retire_script`): measured
2026-10-18, lavender-wsl held eight such copies, 11 GB, from 2026-10-01 on.

execdocker's npm, poetry and playwright caches are one generation at a time, as the
node's are (:mod:`fleet.core.tool_caches`); the generation's marker is in the
copy, so the generation stays while the copy does.

The recipe runs under ``flock --shared`` on :data:`EXEC_LANE_LOCK` (MCPs
board task 86186077). MCPs' ``fleet-exec-docker.sh`` installs an hourly
prune of the lane's daemon, which takes that file exclusively, so it never
runs while a check is between listing the images it needs and using them:
an image removed in that gap fails a check with every test green. A check
waits only while a prune runs, since Linux flock lets a new shared holder in
while an exclusive one waits.

Containers the suite leaves running belong to execdocker's daemon, not to
the build's unit, so stopping the unit does not stop them. The run's retire
removes each one that mounts the run's copy (:mod:`fleet.core.lane_containers`,
MCPs board task 5418dfd3), whatever ended the run.
"""

from __future__ import annotations

import shlex

from fleet.contracts.probe import make_invocation
from fleet.contracts.project import MAKE_TARGET
from fleet.contracts.release_artifact import ReleaseArtifact
from fleet.contracts.source import InstallStep
from fleet.core import names
from fleet.core.agent_label import AGENT_LABEL_VARIABLE
from fleet.core.build_steps import PREBUILD_LOG_RELATIVE, prebuild_pointer_path
from fleet.core.check_results import sh_isolated_results_lines
from fleet.core.container_cpu import sh_container_cpu_lines
from fleet.core.names import (
    CACHE_VARIABLE,
    POETRY_IN_PROJECT,
    POETRY_KEYRING_OFF,
    REGISTRY_VARIABLE,
    WORKSPACE_VARIABLE,
)
from fleet.core.node_programs import EXEC_PATH
from fleet.core.phase_markers import sh_phase_lines
from fleet.core.release_artifact import sh_artifact_lines
from fleet.core.run_summary import sh_run_summary_line
from fleet.core.slice_load import (
    CGROUP_ROOT,
    MEASURED_SLICES,
    PressureCgroup,
    pressure_state_path,
    sh_pressure_start_lines,
    sh_slice_load_end_lines,
    sh_slice_load_start_lines,
)
from fleet.core.tool_caches import (
    PLAYWRIGHT_KEEP_BROWSERS,
    POETRY_CACHE_DIRECTORY,
    sh_build_lines,
    tool_caches_directory,
)
from fleet.core.vm_tests import sh_vm_test_lines

#: The user whose rootless daemon a docker project's build runs against.
EXEC_USER = "execdocker"

#: The sh line that sets ``$exec_home`` to that user's home.
EXEC_HOME_LINE = f'exec_home="$(getent passwd {EXEC_USER} | cut -d : -f 6)"'

#: The sh line that sets ``$exec_uid`` to that user's id.
EXEC_UID_LINE = f'exec_uid="$(id -u {EXEC_USER})"'

#: The command prefix that runs one program as that user, over ``$exec_home``
#: and ``$exec_uid``: a cleared environment carrying its home, the system's
#: tools and its rootless daemon's socket, nothing of the caller's.
EXEC_SESSION = (
    f"sudo -n -u {EXEC_USER} env -i "
    f'HOME="$exec_home" USER={EXEC_USER} LOGNAME={EXEC_USER} PATH={EXEC_PATH} '
    'XDG_RUNTIME_DIR="/run/user/$exec_uid" '
    'DOCKER_HOST="unix:///run/user/$exec_uid/docker.sock"'
)

#: Where that user's copies of the staged trees live, over ``$exec_home``.
EXEC_STAGE = "$exec_home/fleet/stage"

#: That user's cache root, over ``$exec_home``.
EXEC_CACHE = "$exec_home/fleet/cache"

# The isolated build starts from :data:`fleet.core.node_programs.EXEC_PATH`:
# the system's tools only, since ``env -i`` leaves none, and the runner's own
# ``~/.local/bin`` is unreadable (MCPs board task c2e3f31f).

#: The library path the isolated build carries across ``env -i``: the one the
#: check's unit was started with, or empty where it set none. A NixOS node's
#: fleet-check-unit sets it over the C++ runtime, zlib and libpython, because
#: a wheel's extension finds none of them there by itself; cleared, execdocker
#: on loki could not import greenlet ("libstdc++.so.6: cannot open shared
#: object file") and carried it could (MCPs board task c2e3f31f). An Ubuntu
#: node's unit sets none, and an empty value is read as no path at all.
EXEC_LIBRARY_PATH = 'LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}"'

#: The lock every check on the lane holds shared and the lane's prune holds
#: exclusively, in that user's runtime directory, over ``$exec_uid``. MCPs'
#: scripts/host/lib/fleet-exec-docker.sh names the same file, EXEC_LANE_LOCK.
EXEC_LANE_LOCK = "/run/user/$exec_uid/fleet-exec-docker.lock"

#: The cgroup whose pressure stalls a docker project's build reports: execdocker's
#: user manager, which holds its rootless daemon and every container that daemon
#: starts, read with ``$exec_uid`` set. The check's unit holds only the shell
#: that runs ``sudo``: on lavender on 2026-11-15 osrs-lab/observer's unit used 1
#: CPU-s of its run while the manager used 8 cores (MCPs board task 2e2df92a).
#: Every check on the lane shares the manager, so the line says so.
EXEC_LANE_CGROUP = PressureCgroup(
    field="lane",
    subject="the docker lane cgroup, which every check on the lane shares,",
    locate='systemctl show --property=ControlGroup --value "user@$exec_uid.service"',
)


def exec_root(run: str) -> str:
    """Where one run's tree is copied for execdocker, over ``$exec_home``.

    Args:
        run: The run's id, its directory's name under the stage root.

    Returns:
        ``$exec_home/fleet/stage/<run>``.
    """
    return f"{EXEC_STAGE}/{run}"


def isolated_build_lines(
    *,
    target: str,
    path: str,
    workers: int,
    ram_gb: float,
    install: tuple[InstallStep, ...],
    agent: str,
    artifact: ReleaseArtifact | None,
    make_target: str = MAKE_TARGET,
    test_filter: str | None = None,
) -> list[str]:
    """The build's lines after the prologue, running every step as execdocker.

    Each install step, and the recipe as the phase ``check``, is timed in
    the runner's transcript (:mod:`fleet.core.phase_markers`), around the
    ``sudo`` that runs it.

    Args:
        target: Absolute remote directory holding the staged tree, its root,
            owned by the runner.
        path: The project's directory inside the export, ``""`` for the root.
        workers: Test workers the capacity check granted.
        ram_gb: The memory the check was booked, carried into the cleared
            environment as :data:`~fleet.core.names.RAM_VARIABLE`.
        install: The project's declared install steps, each with its phase.
        agent: The job's submitting agent label, already held to the board's
            grammar, carried into the cleared environment as
            ``BOARD_AGENT_LABEL``: MCPs' disposable deploy takes a fleet hold,
            which refuses to run unattributed (MCPs board task 6c4516af A4).
        artifact: The project's declared release archive, read as execdocker
            from the copy once the recipe ends and before the copy is removed
            (:mod:`fleet.core.release_artifact`), or None. The recipe's check
            results are copied out of the copy then too, and given to the
            runner's user (:mod:`fleet.core.check_results`).

    Returns:
        The lines, in order. The last writes the recipe's exit status to the
        result file, as the runner's own build does, so the collector reads
        both the same way.
    """
    log = names.log_path(target)
    result = f"{target}/{names.RESULT_NAME}"
    run = target.rstrip("/").rsplit("/", 1)[-1]
    lines = [
        EXEC_UID_LINE,
        EXEC_HOME_LINE,
        f'exec_root="{exec_root(run)}"',
        f'exec_registry="{names.registry_directory(exec_root(run))}"',
        f'exec_cache="{EXEC_CACHE}"',
        'sudo -n rm -rf "$exec_root" "$exec_registry"',
        'sudo -n mkdir -p "$exec_root" "$exec_registry" "$exec_cache"',
        f"sudo -n cp -a '{target}/.' \"$exec_root/\"",
        f"sudo -n cp -a '{names.registry_directory(target)}/.' \"$exec_registry/\"",
        *sh_build_lines(
            tools=f'"{tool_caches_directory("$exec_cache")}"',
            marker=f'"$exec_root/{names.GENERATION_MARKER_NAME}"',
            run_as="sudo -n ",
            says_began=True,
        ),
        f'sudo -n chown -R {EXEC_USER}:{EXEC_USER} "$exec_root" "$exec_registry" "$exec_cache"',
        "as_exec() {",
        f"  {EXEC_SESSION} "
        f"{EXEC_LIBRARY_PATH} "
        'npm_config_cache="$tool_cache/npm" '
        f'POETRY_CACHE_DIR="$tool_cache/{POETRY_CACHE_DIRECTORY}" '
        f"{POETRY_IN_PROJECT[0]}='{POETRY_IN_PROJECT[1]}' "
        f"{POETRY_KEYRING_OFF[0]}='{POETRY_KEYRING_OFF[1]}' "
        'PLAYWRIGHT_BROWSERS_PATH="$tool_cache/ms-playwright" '
        f"{PLAYWRIGHT_KEEP_BROWSERS[0]}='{PLAYWRIGHT_KEEP_BROWSERS[1]}' "
        f"PYTEST_XDIST_AUTO_NUM_WORKERS='{workers}' "
        f"{names.WORKERS_VARIABLE}='{workers}' "
        f"{names.RAM_VARIABLE}='{ram_gb!r}' "
        f"{AGENT_LABEL_VARIABLE}='{agent}' "
        f'{CACHE_VARIABLE}="$exec_cache" '
        f"{WORKSPACE_VARIABLE}={shlex.quote(path or '.')} "
        f'{REGISTRY_VARIABLE}="$exec_registry" '
        'sh -eu -c "$1"',
        "}",
        "status=0",
        (
            f"printf '%s\\n' \"$exec_root/{PREBUILD_LOG_RELATIVE}\""
            f" > '{prebuild_pointer_path(target)}'"
        ),
        *sh_pressure_start_lines(
            CGROUP_ROOT, EXEC_LANE_CGROUP, state_file=pressure_state_path(target)
        ),
    ]
    for step in install:
        command = " ".join(step["argv"])
        lines.append(f"printf '$ %s\\n' '{command}' >> '{log}'")
        lines.extend(
            sh_phase_lines(
                phase=step["phase"], command=f"as_exec \"cd '$exec_root' && {command}\"", log=log
            )
        )
        lines.append('if [ "$status" -ne 0 ]; then')
        lines.append(f"  {sh_run_summary_line(log)}")
        lines.append('  sudo -n rm -rf "$exec_root"')
        lines.append(f"  printf '%s\\n' \"$status\" > '{result}'")
        lines.append("  exit 0")
        lines.append("fi")
    recipe = names.recipe_directory("$exec_root", path)
    shared = f"flock --shared '{EXEC_LANE_LOCK}'"
    lines.extend(
        sh_slice_load_start_lines(
            MEASURED_SLICES, CGROUP_ROOT, EXEC_LANE_CGROUP, state_file=pressure_state_path(target)
        )
    )
    invoke = make_invocation(make_target, test_filter)
    lines.extend(
        sh_phase_lines(
            phase=make_target,
            command=f"as_exec \"cd '{recipe}' && {shared} {invoke}\"",
            log=log,
        )
    )
    lines.extend(sh_slice_load_end_lines(MEASURED_SLICES, log, EXEC_LANE_CGROUP))
    lines.extend(sh_container_cpu_lines(log))
    lines.extend(sh_vm_test_lines(log))
    lines.extend(
        sh_artifact_lines(
            log=log, root="$exec_root", artifact=artifact, run_as=f"sudo -n -u {EXEC_USER} "
        )
    )
    lines.extend(sh_isolated_results_lines(recipe=recipe, target=target))
    lines.append(sh_run_summary_line(log))
    lines.append('sudo -n rm -rf "$exec_root"')
    lines.append(f"printf '%s\\n' \"$status\" > '{result}'")
    return lines


__all__ = [
    "EXEC_CACHE",
    "EXEC_HOME_LINE",
    "EXEC_LANE_CGROUP",
    "EXEC_LANE_LOCK",
    "EXEC_LIBRARY_PATH",
    "EXEC_SESSION",
    "EXEC_STAGE",
    "EXEC_UID_LINE",
    "EXEC_USER",
    "exec_root",
    "isolated_build_lines",
]
