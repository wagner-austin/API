"""A shared virtualenv's lock is filled on its node before the check's lease.

WHY (MCPs board task 1123a7e6). A ``shared_venv`` project's check fills the
node's virtualenv for its lock in its ``deps`` phase (:mod:`fleet.core.shared_venv`),
inside the unit and so inside the 300 s budget. When a lock names wheels the
node's poetry artifact store has never held, that phase is a download. The
cu128 torch and nvidia-* set is about 5.7 GB, and on 2026-12-10 the nodes
measured 3.5 (loki) to 26.7 (demure) MB/s from PyPI. So every node's first
check of such a lock spent its budget fetching and failed, whatever the
commit changed:

- MCPs/doc-extract-api on loki, log MCPs-doc-extract-api-loki-1796872287,
  was stopped at its budget in ``deps``, 150 installs in, still fetching.
- The next run on loki (fleet job 63bf611a) found that half-filled
  virtualenv warm and spent 199 s in ``deps`` fetching the cudnn, cublas,
  nccl and cusparselt wheels, 1.9 GB written into the store from 03:22 to
  03:24Z.
- MCPs/transcriber-api on lenovold (fleet job 69b28a87) fetched 128 MB of
  wheels its new lock named, 03:48:26 to 03:49:23Z, then unpacked a cold
  virtualenv, 111 s of ``deps`` in a run stopped at 301 s.

Each such failure refused a publish whose gate landed there for a change it
never made.

SO THE NODE RUNNER FILLS IT FIRST. Once the claim has the job's commit in
the hub's mirror (:func:`fleet.cli.node_prepare.prepare`) and before it
takes the job's lease, the launch (:func:`fleet.cli.node_launch.launch_claimed`)
sends the project's ``pyproject.toml`` and ``poetry.lock`` at that commit to
the node and runs one script there. The script reads the node's current
cache generation as a build does (:func:`fleet.core.tool_caches.sh_build_lines`),
names the virtualenv by the same key, takes the same lock, and runs the
project's ``deps`` steps inside it with ``--no-root --no-directory``
(:func:`fleet.core.shared_venv.fill_lines`). A virtualenv already filled
answers at once. The check that follows reads it warm, and its own ``deps``
step installs only the project and its path dependencies from the export.

WHY BEFORE THE LEASE. A lease holds the project's exclusive resources: every
check of doc-extract-api holds the node's ``corvis-fleet-testdb``, so a
fill under the lease would hold every testdb check off the node for as long
as the download takes. Before it, the host claim the launch already holds
(:mod:`fleet.core.host_claims`) keeps a second job of the project from being
claimed on the host, and nothing else waits.

NO GENERATION MARKER. A build writes the generation it reads into its run
directory, so :mod:`fleet.core.cache_generations` keeps that generation
while the run lives. The fill has no run directory and gives the generation
lines ``/dev/null`` instead. A generation is removed only
:data:`~fleet.core.tool_caches.REMOVAL_GRACE_SECONDS` after it stopped
being current, and no fill outlives :data:`FILL_SECONDS`, which is shorter.

ITS BOUND. A fill that outlives :data:`FILL_SECONDS` ends as
``NODE_UNREACHABLE``, which gives the job back to the queue, since nothing
ran. Every wheel it finished stays in the store: poetry 2.4.2 writes a
download through ``atomic_open`` and unlinks it on error, so a fill cut
short leaves only whole wheels.
"""

from __future__ import annotations

import pathlib
import shlex
from typing import Final

from platform_core.error_codes_fleet import FleetErrorCode

from fleet.contracts.project import ProjectConfig
from fleet.contracts.source import InstallStep, ProjectSource
from fleet.core import _test_hooks, dialect, mirror_fetch, names, remote
from fleet.core.names import POETRY_IN_PROJECT, POETRY_KEYRING_OFF
from fleet.core.shared_venv import fill_lines, install_order
from fleet.core.tool_caches import POETRY_CACHE_DIRECTORY, sh_build_lines, tool_caches_directory

#: How long a fill may run on its node, in seconds. Half an hour fetches
#: 6.3 GB at loki's 3.5 MB/s, the slowest rate measured on 2026-12-10, so
#: the whole cu128 set (about 5.7 GB) on the slowest node, with nothing in
#: the store. It stays under the queue claim's hour, which also covers the
#: commit's fetch and the staging, and under the removal grace, so no fill
#: outlives the generation it fills.
FILL_SECONDS: Final = 1800

#: The files a fill sends, the two the virtualenv's key is a digest of.
FILL_FILES: Final = ("pyproject.toml", "poetry.lock")

#: The fill's script inside its directory, without the extension.
FILL_STEM: Final = "fill"

#: Where the fill writes each step's output, inside its directory.
OUTPUT_NAME: Final = "deps.log"

#: How the fill's own line opens.
FILL_LINE_PREFIX: Final = "shared-venv: "


def fill_steps(plan: ProjectConfig, source: ProjectSource) -> tuple[InstallStep, ...]:
    """The steps a fill runs for a project: its ``deps`` steps when it shares a virtualenv.

    Args:
        plan: The project's declaration.
        source: Its source, holding its install steps.

    Returns:
        The ``deps`` steps of a ``shared_venv`` project, in declared order;
        empty for any other project, which no fill serves.
    """
    return install_order(source["install"], shared_venv=plan["shared_venv"])[1]


def fill_directory(stage_root: str, job_id: str) -> str:
    """The directory on the node one job's fill writes into and removes.

    Args:
        stage_root: The node's stage root.
        job_id: The queue's job, unique to one claim of it.

    Returns:
        ``<stage_root>/venv-fill-<job_id>``.
    """
    return f"{stage_root}/venv-fill-{job_id}"


def fill_script(
    *, directory: str, path: str, steps: tuple[InstallStep, ...], cache_root: str
) -> str:
    """The script that fills a lock's virtualenv on its node.

    Args:
        directory: The fill's directory, holding the project's two files
            under ``path``; the script is written there and removes it.
        path: The project's directory inside the export, ``""`` for the root.
        steps: The project's ``deps`` steps.
        cache_root: The node's cache root.

    Returns:
        The script's text. It prints one line,
        ``shared-venv: <warm|filled> <virtualenv> before the check, in <n>s``.
    """
    recipe = f"{directory}/{path}" if path else directory
    lines = (
        f"fill='{directory}'",
        "trap 'rm -rf \"$fill\"' EXIT",
        "began=$(date +%s)",
        *sh_build_lines(
            tools=shlex.quote(tool_caches_directory(cache_root)),
            marker="/dev/null",
            run_as="",
            says_began=False,
        ),
        f'POETRY_CACHE_DIR="$tool_cache/{POETRY_CACHE_DIRECTORY}"',
        f"{POETRY_IN_PROJECT[0]}='{POETRY_IN_PROJECT[1]}'",
        f"{POETRY_KEYRING_OFF[0]}='{POETRY_KEYRING_OFF[1]}'",
        f"export POETRY_CACHE_DIR {POETRY_IN_PROJECT[0]} {POETRY_KEYRING_OFF[0]}",
        'cd "$fill"',
        *fill_lines(recipe=recipe, path=path, steps=steps, output=f"{directory}/{OUTPUT_NAME}"),
        f"printf '{FILL_LINE_PREFIX}%s %s before the check, in %ss\\n' "
        '"$venv_state" "$shared_venv" "$(($(date +%s) - began))"',
    )
    return dialect.PROLOGUE + "\n".join(lines) + "\n"


def _blob(mirror: pathlib.Path, sha: str, path: str) -> str:
    """A file's text at a commit in the hub's mirror.

    Args:
        mirror: The project's mirror, holding the commit.
        sha: The commit.
        path: The file's path in the repository.

    Returns:
        Its text, decoded as UTF-8, which a TOML file is.

    Raises:
        AppError: ``EXPORT_FAILED`` when git cannot read it.
    """
    read = _test_hooks.run(
        ("git", "-C", str(mirror), "cat-file", "blob", f"{sha}:{path}"),
        timeout_seconds=mirror_fetch.INIT_TIMEOUT_SECONDS,
    )
    if read["returncode"] != 0:
        raise mirror_fetch.git_failure(
            FleetErrorCode.EXPORT_FAILED,
            f"reading {path} at {sha} for its shared virtualenv's fill",
            read["stderr"],
        )
    return read["stdout"]


def fill(
    host: str,
    *,
    stage_root: str,
    job_id: str,
    plan: ProjectConfig,
    source: ProjectSource,
    mirror: pathlib.Path,
    sha: str,
) -> str | None:
    """Fill the node's virtualenv for a job's lock, before the job's lease.

    Args:
        host: The node's SSH destination.
        stage_root: Its stage root, whose cache the virtualenv is in.
        job_id: The queue's job, which names the fill's directory.
        plan: The project's declaration.
        source: Its source, naming its directory and its steps.
        mirror: The hub's mirror, holding the commit.
        sha: The job's commit.

    Returns:
        What the node printed, its lines joined by ``; ``: the fill's line,
        after the carry's count line when the fill began a generation; or
        None for a project no fill serves.

    Raises:
        AppError: ``EXPORT_FAILED`` when the mirror cannot give a file;
            ``NODE_UNREACHABLE`` when the node cannot be reached or the fill
            outlives :data:`FILL_SECONDS`; ``DISPATCH_FAILED`` when a step
            failed, carrying its output's tail.
    """
    steps = fill_steps(plan, source)
    if not steps:
        return None
    path = source["path"]
    directory = fill_directory(stage_root, job_id)
    for name in FILL_FILES:
        in_repository = f"{path}/{name}" if path else name
        remote.send_script(host, f"{directory}/{in_repository}", _blob(mirror, sha, in_repository))
    answer = remote.run_script(
        host,
        dialect.script_path(directory, FILL_STEM),
        fill_script(
            directory=directory,
            path=path,
            steps=steps,
            cache_root=names.cache_root(stage_root),
        ),
        timeout_seconds=FILL_SECONDS,
    )
    return "; ".join(answer.splitlines())


__all__ = [
    "FILL_FILES",
    "FILL_LINE_PREFIX",
    "FILL_SECONDS",
    "FILL_STEM",
    "OUTPUT_NAME",
    "fill",
    "fill_directory",
    "fill_script",
    "fill_steps",
]
