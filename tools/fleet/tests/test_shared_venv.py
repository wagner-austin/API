"""A CUDA project's checks share one virtualenv per lock on a node (MCPs board task 1410260c).

MCPs/embed-api's ``make check`` unpacked torch 2.10.0+cu128 and the nvidia-*
wheels into a fresh in-project ``.venv`` on every run: journalctl on
pendragon read 6.6 to 7.2 GB written by each of four runs on 2026-11-28. A
project declaring ``shared_venv`` runs its recipe with ``VIRTUAL_ENV`` naming
one virtualenv per lock in the node's cache generation, held by one run at a
time (:mod:`fleet.core.shared_venv`).

These cases hold the declaration, the recipe, where the rendered build puts
the lines, and the shipped registry. The rest run the rendered lines for
real, under ``/bin/sh`` with util-linux's ``flock`` and this host's
``python3 -m venv``, against a cache generation under ``tmp_path``. They make
the lines fail the ways the world fails them: a second run of one lock waits
for the first until ``timeout`` kills it, a missing lock file fails the
build, a half-made virtualenv is made again, and a process the recipe leaves
behind does not keep the lock.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import shutil
import signal
import subprocess
from typing import Final

import pytest
from platform_core.json_utils import JSONObject, JSONTypeError, JSONValue, load_json_str

from fleet.contracts.project import (
    decode_project_config,
    decode_shared_venv,
    encode_project_config,
)
from fleet.contracts.source import DEPS_PHASE, InstallStep, decode_install
from fleet.contracts.workspace import decode_fleet_workspace
from fleet.core import dialect, names, recipe
from fleet.core.phase_markers import PHASE_MARKER
from fleet.core.shared_venv import (
    FILLED_LINE,
    FILLED_MARKER,
    ROOT_PROJECT_DIRECTORY,
    VENVS_DIRECTORY,
    closes_lock,
    install_order,
    project_directory,
    shared_venv_lines,
)
from tests._registry import CUDA_PROJECTS, shipped_document

#: The export a run is staged to.
TARGET: Final = "/home/corvis/fleet/stage/MCPs-embed-api-pendragon-1795900000"

#: How long a run blocked on another's lock is given before it is killed.
BLOCKED_SECONDS: Final = 2


def _project(**extra: JSONValue) -> JSONObject:
    """A project row like embed-api's, with the keys given added to it."""
    row: JSONObject = {
        "worker_ram_gb": 2.4,
        "minimum_workers": 2,
        "expected_minutes": 10,
        "required_tags": [],
        "source": None,
    }
    return {**row, **extra}


class TestTheDeclaration:
    def test_it_is_false_when_absent_and_read_as_written_otherwise(self) -> None:
        assert decode_project_config(_project())["shared_venv"] is False
        assert decode_project_config(_project(shared_venv=True))["shared_venv"] is True
        assert decode_project_config(_project(shared_venv=False))["shared_venv"] is False

    @pytest.mark.parametrize("value", ["true", 1, 0, [True]])
    def test_any_value_but_a_boolean_is_refused_by_name(self, value: JSONValue) -> None:
        with pytest.raises(JSONTypeError, match=r"project\.shared_venv must be true, false"):
            decode_shared_venv(value)

    @pytest.mark.parametrize(
        "extra",
        [{"loopback_only": True}, {"required_tags": ["docker"]}],
    )
    def test_it_is_refused_where_the_recipe_runs_outside_the_build_s_environment(
        self, extra: JSONObject
    ) -> None:
        with pytest.raises(JSONTypeError, match="VIRTUAL_ENV reaches neither"):
            decode_project_config(_project(shared_venv=True, **extra))
        assert decode_project_config(_project(shared_venv=False, **extra))["shared_venv"] is False

    @pytest.mark.parametrize(
        "argv",
        [["make", "deps"], ["poetry", "-C", "embed-api", "run", "true"], ["pip", "install", "x"]],
    )
    def test_its_deps_steps_must_be_a_poetry_install_or_sync_the_fill_can_run(
        self, argv: list[JSONValue]
    ) -> None:
        # MCPs board task 1123a7e6: the node runner fills the lock's virtualenv
        # by running each deps step with --no-root --no-directory.
        source: JSONObject = {
            "remote": "https://github.com/wagner-austin/MCPs.git",
            "path": "embed-api",
            "install": [{"phase": "deps", "argv": argv}],
            "companions": [],
        }
        with pytest.raises(JSONTypeError, match="must be a poetry install or sync"):
            decode_project_config(_project(shared_venv=True, source=source))
        assert decode_project_config(_project(source=source))["shared_venv"] is False

    @pytest.mark.parametrize("verb", ["install", "sync"])
    def test_a_poetry_install_or_sync_is_a_deps_step_the_fill_can_run(self, verb: str) -> None:
        source: JSONObject = {
            "remote": "https://github.com/wagner-austin/MCPs.git",
            "path": "embed-api",
            "install": [
                {"phase": "install", "argv": ["make", "-s", "-C", "scripts/fleet-prepare"]},
                {"phase": "deps", "argv": ["poetry", "-C", "embed-api", verb, "--with", "dev"]},
            ],
            "companions": [],
        }

        assert decode_project_config(_project(shared_venv=True, source=source))["shared_venv"]

    @pytest.mark.parametrize("shared", [True, False])
    def test_it_round_trips_through_the_encoder(self, shared: bool) -> None:
        decoded = decode_project_config(_project(shared_venv=shared))

        assert decode_project_config(encode_project_config(decoded)) == decoded

    def test_the_four_cuda_projects_and_no_other_declare_it(self) -> None:
        workspace = decode_fleet_workspace(shipped_document())
        declared = sorted(
            name for name, project in workspace["projects"].items() if project["shared_venv"]
        )

        assert declared == list(CUDA_PROJECTS)

    def test_the_recipe_carries_it(self) -> None:
        plan = decode_project_config(_project(shared_venv=True))

        assert recipe.recipe_for(plan, path="embed-api", install=())["shared_venv"] is True
        assert recipe.working_tree_recipe("embed-api", plan)["shared_venv"] is True


def _build(*, shared: bool, install: tuple[InstallStep, ...]) -> list[str]:
    """embed-api's Linux build, as lines.

    Args:
        shared: Whether the project declares ``shared_venv``.
        install: The declared install steps.

    Returns:
        The script's lines.
    """
    return dialect.build_script(
        target=TARGET,
        path="embed-api",
        workers=2,
        ram_gb=4.8,
        install=install,
        cache_root="/home/corvis/fleet/stage/cache",
        isolated_docker=False,
        agent="opus-demo-0929",
        loopback_unit=None,
        shared_venv=shared,
        artifact=None,
    ).splitlines()


class TestTheBuild:
    def test_the_lines_run_after_the_install_steps_and_the_recipe_closes_the_lock(
        self,
    ) -> None:
        step = InstallStep(phase="install", argv=("make", "-s", "-C", "scripts/fleet-prepare"))
        lines = _build(shared=True, install=(step,))
        log = names.log_path(TARGET)
        project = names.recipe_directory(TARGET, "embed-api")
        rendered = list(shared_venv_lines(recipe=project, path="embed-api", log=log))

        installed = lines.index(f"make -s -C scripts/fleet-prepare >> '{log}' 2>&1")
        first = lines.index(rendered[0])
        assert installed < first
        assert lines[first : first + len(rendered)] == rendered
        assert lines.index(f"cd '{project}'") > first + len(rendered) - 1
        # Descriptor 9 is opened on the lock, locked, and closed for the recipe.
        assert rendered[5:7] == ['exec 9>"$shared_venv.lock"', "flock 9"]
        assert f"make check 9>&- >> '{log}' 2>&1" in lines

    def test_its_deps_steps_sync_inside_the_virtualenv_before_the_check_s_clock(self) -> None:
        # MCPs board task e486b11b: voice-call's check on sedona spent 400 of its
        # 411 s filling a cold virtualenv inside the clock (fleet job 84376b52).
        prepare = InstallStep(phase="install", argv=("make", "-s", "-C", "scripts/fleet-prepare"))
        sync = InstallStep(
            phase="deps", argv=("poetry", "-C", "embed-api", "install", "--with", "dev")
        )
        lines = _build(shared=True, install=(sync, prepare))
        log = names.log_path(TARGET)
        project = names.recipe_directory(TARGET, "embed-api")
        rendered = list(shared_venv_lines(recipe=project, path="embed-api", log=log))

        prepared = lines.index(f"make -s -C scripts/fleet-prepare >> '{log}' 2>&1")
        locked = lines.index(rendered[0])
        exported = lines.index("export VIRTUAL_ENV")
        synced = lines.index(f"poetry -C embed-api install --with dev 9>&- >> '{log}' 2>&1")
        entered = lines.index(f"cd '{project}'")
        checked = lines.index(f"make check 9>&- >> '{log}' 2>&1")
        filled = lines.index(FILLED_LINE)
        # Declared first, the sync still runs after every other step and after the
        # virtualenv is locked and exported, and the virtualenv is marked filled
        # only once it succeeded, before the recipe.
        assert prepared < locked < exported < synced < filled < entered < checked
        assert lines.count(FILLED_LINE) == 1
        started = f"printf '{PHASE_MARKER} %s started %s\\n' 'deps' "
        assert [line for line in lines[exported:synced] if line.startswith(started)] != []
        echoed = f"printf '$ %s\\n' 'poetry -C embed-api install --with dev' >> '{log}'"
        assert lines.count(echoed) == 1

    def test_a_project_that_does_not_declare_it_runs_its_deps_steps_in_declared_order(self) -> None:
        sync = InstallStep(phase="deps", argv=("poetry", "-C", "libs/a", "sync", "--with", "dev"))
        prepare = InstallStep(phase="install", argv=("make", "-s", "-C", "scripts/fleet-prepare"))
        lines = _build(shared=False, install=(sync, prepare))
        log = names.log_path(TARGET)

        synced = lines.index(f"poetry -C libs/a sync --with dev >> '{log}' 2>&1")
        assert synced < lines.index(f"make -s -C scripts/fleet-prepare >> '{log}' 2>&1")
        assert not [line for line in lines if "VIRTUAL_ENV" in line or "9>&-" in line]

    def test_the_steps_are_split_around_the_virtualenv_only_for_a_shared_project(self) -> None:
        first = InstallStep(phase="deps", argv=("poetry", "-C", "a", "install"))
        prepare = InstallStep(phase="install", argv=("make", "prepare"))
        second = InstallStep(phase="deps", argv=("poetry", "-C", "a", "run", "true"))
        steps = (first, prepare, second)

        assert install_order(steps, shared_venv=True) == ((prepare,), (first, second))
        assert install_order(steps, shared_venv=False) == (steps, ())
        assert install_order((), shared_venv=True) == ((), ())
        assert DEPS_PHASE == "deps"

    def test_a_decoded_deps_step_is_found_by_its_phase_s_text_alone(self) -> None:
        # Decoded as the registry is read, each phase is a string of its own, not
        # the interned literal, and "browsers" sorts before "deps" yet stays out.
        document = load_json_str(
            '[{"phase": "browsers", "argv": ["make", "browsers"]},'
            ' {"phase": "deps", "argv": ["poetry", "-C", "a", "install"]},'
            ' {"phase": "install", "argv": ["make", "prepare"]}]'
        )
        browsers, sync, prepare = decode_install(document, field="install")

        assert sync["phase"] is not DEPS_PHASE
        assert install_order((browsers, sync, prepare), shared_venv=True) == (
            (browsers, prepare),
            (sync,),
        )

    def test_a_project_that_does_not_declare_it_sets_no_virtualenv(self) -> None:
        lines = _build(shared=False, install=())

        assert not [line for line in lines if "VIRTUAL_ENV" in line or "flock" in line]
        assert FILLED_LINE not in lines
        assert f"make check >> '{names.log_path(TARGET)}' 2>&1" in lines

    def test_each_project_keeps_its_virtualenvs_in_a_directory_of_its_own(self) -> None:
        assert project_directory("embed-api") == "embed-api"
        assert project_directory("packages/a") == "packages/a"
        assert project_directory("") == ROOT_PROJECT_DIRECTORY


def _recipe(
    root: pathlib.Path,
    lock: str,
    *,
    pyproject: str = '[tool.poetry]\nname = "embed-api"\n',
) -> pathlib.Path:
    """A project directory holding a lock and a project file.

    Args:
        root: Where to make it.
        lock: The lock file's text.
        pyproject: The pyproject.toml text.

    Returns:
        The directory.
    """
    project = root / "export" / "embed-api"
    project.mkdir(parents=True, exist_ok=True)
    (project / "poetry.lock").write_text(lock, encoding="utf-8")
    (project / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    return project


def _script(
    root: pathlib.Path,
    project: pathlib.Path,
    *,
    after: str,
    before: tuple[str, ...] = (),
) -> pathlib.Path:
    """The shared virtualenv's lines in a script, then a command, then the answers.

    Args:
        root: The case's directory, holding the cache generation and the log.
        project: The project directory.
        after: A command run once the lines have, under the lock.
        before: Optional POSIX sh setup lines run before ``shared_venv_lines``.

    Returns:
        The script's path.
    """
    lines = shared_venv_lines(recipe=str(project), path="embed-api", log=str(root / "log"))
    body = "\n".join(
        (
            "set -eu",
            *before,
            f"tool_cache='{root / 'generation'}'",
            *lines,
            after,
            'printf \'%s\\n%s\\n\' "$venv_state" "$VIRTUAL_ENV"',
        )
    )
    path = root / "build.sh"
    path.write_text(body + "\n", encoding="utf-8")
    return path


def _run(script: pathlib.Path, *, seconds: int = 60) -> subprocess.CompletedProcess[str]:
    """Run a script under ``/bin/sh``, killed after ``seconds`` by ``timeout``.

    Args:
        script: The script.
        seconds: How long it may run.

    Returns:
        The finished process.
    """
    return subprocess.run(
        ["timeout", str(seconds), "/bin/sh", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )


def _require_executable(name: str) -> str:
    """Locate a required executable on PATH for a real shell test.

    Args:
        name: The executable basename.

    Returns:
        Its resolved path on PATH.
    """
    found = shutil.which(name)
    if found is None:
        raise AssertionError(f"{name} not found on PATH")
    return found


def _key(project: pathlib.Path) -> str:
    """The virtualenv's name, worked here from the files and the interpreter.

    Args:
        project: The project directory.

    Returns:
        The first 16 hex characters of SHA-256 over the lock, the project file
        and the real path of the ``python3`` the shell finds.
    """
    python = shutil.which("python3")
    assert python is not None
    digest = hashlib.sha256()
    digest.update((project / "poetry.lock").read_bytes())
    digest.update((project / "pyproject.toml").read_bytes())
    digest.update(os.path.realpath(python).encode())
    return digest.hexdigest()[:16]


def _holder(lock: pathlib.Path) -> subprocess.Popen[str]:
    """A process holding a run's lock, as another run would.

    Args:
        lock: The lock file.

    Returns:
        The process, which has taken the lock once it printed ``held``, in a
        session of its own, since the command ``flock`` runs inherits the
        locked descriptor and :func:`_release` must end both.
    """
    holder = subprocess.Popen(
        ["flock", str(lock), "sh", "-c", "echo held; exec sleep 60"],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline() == "held\n"
    return holder


def _release(holder: subprocess.Popen[str]) -> None:
    """End a holder and every process holding its descriptor.

    Args:
        holder: A process :func:`_holder` started.
    """
    os.killpg(holder.pid, signal.SIGKILL)
    holder.wait()
    assert holder.stdout is not None
    holder.stdout.close()


def _venvs(root: pathlib.Path) -> pathlib.Path:
    """The project's directory of virtualenvs in the case's generation."""
    return root / "generation" / VENVS_DIRECTORY / "embed-api"


class TestTheLinesRunForReal:
    def test_a_cold_run_makes_the_virtualenv_and_a_warm_one_reuses_it(
        self, tmp_path: pathlib.Path
    ) -> None:
        project = _recipe(tmp_path, "lock one\n")
        venv = _venvs(tmp_path) / _key(project)

        cold = _run(_script(tmp_path, project, after=FILLED_LINE))

        assert cold.returncode == 0, cold.stderr
        assert cold.stdout.splitlines() == ["cold", str(venv)]
        assert (venv / "bin" / "python").exists()
        assert (venv / FILLED_MARKER).exists()
        assert not (venv / "bin" / "pip").exists()
        (venv / "installed").write_text("torch\n", encoding="utf-8")

        warm = _run(_script(tmp_path, project, after=":"))

        assert warm.returncode == 0, warm.stderr
        assert warm.stdout.splitlines() == ["warm", str(venv)]
        assert (venv / "installed").read_text(encoding="utf-8") == "torch\n"
        assert (tmp_path / "log").read_text(encoding="utf-8").splitlines() == [
            f"shared-venv: cold {venv}",
            f"shared-venv: warm {venv}",
        ]

    def test_a_half_made_virtualenv_is_made_again(self, tmp_path: pathlib.Path) -> None:
        project = _recipe(tmp_path, "lock one\n")
        venv = _venvs(tmp_path) / _key(project)
        venv.mkdir(parents=True)
        (venv / "left").write_text("by a killed run\n", encoding="utf-8")

        made = _run(_script(tmp_path, project, after=FILLED_LINE))

        assert made.returncode == 0, made.stderr
        assert made.stdout.splitlines()[0] == "cold"
        assert not (venv / "left").exists()
        assert (venv / FILLED_MARKER).exists()

    def test_a_run_stopped_before_its_sync_ended_leaves_one_the_next_run_makes_again(
        self, tmp_path: pathlib.Path
    ) -> None:
        # MCPs board task 1123a7e6: the marker was written when the virtualenv
        # was made, so loki's fleet job 63bf611a read the one a run stopped at
        # its budget mid-sync had left as warm, and fetched the rest in its own.
        project = _recipe(tmp_path, "lock one\n")
        venv = _venvs(tmp_path) / _key(project)
        stopped = _run(_script(tmp_path, project, after="touch \"$VIRTUAL_ENV/half\"; exit 3"))
        assert stopped.returncode == 3
        assert (venv / "half").exists()
        assert not (venv / FILLED_MARKER).exists()

        again = _run(_script(tmp_path, project, after=FILLED_LINE))

        assert again.returncode == 0, again.stderr
        assert again.stdout.splitlines() == ["cold", str(venv)]
        assert not (venv / "half").exists()
        assert (venv / FILLED_MARKER).exists()
        assert _run(_script(tmp_path, project, after=":")).stdout.splitlines()[0] == "warm"

    def test_a_new_lock_gets_its_own_and_the_old_one_goes_unless_a_run_holds_it(
        self, tmp_path: pathlib.Path
    ) -> None:
        project = _recipe(tmp_path, "lock one\n")
        assert _run(_script(tmp_path, project, after=":")).returncode == 0
        first = _venvs(tmp_path) / _key(project)
        _recipe(tmp_path, "lock two\n")
        second = _venvs(tmp_path) / _key(project)
        holder = _holder(pathlib.Path(f"{first}.lock"))
        try:
            held = _run(_script(tmp_path, project, after=":"))
        finally:
            _release(holder)

        assert held.returncode == 0, held.stderr
        assert held.stdout.splitlines() == ["cold", str(second)]
        assert first.is_dir()

        _recipe(tmp_path, "lock three\n")
        third = _venvs(tmp_path) / _key(project)
        freed = _run(_script(tmp_path, project, after=":"))

        assert freed.returncode == 0, freed.stderr
        assert not first.exists()
        assert not second.exists()
        assert third.is_dir()
        assert sorted(path.name for path in _venvs(tmp_path).iterdir() if path.is_dir()) == [
            third.name
        ]
        log = (tmp_path / "log").read_text(encoding="utf-8").splitlines()
        assert log[:2] == [f"shared-venv: cold {first}", f"shared-venv: cold {second}"]
        # The glob lists the lock files by name, so the two removals come in
        # the order of their keys.
        assert sorted(log[2:4]) == sorted(
            [
                f"shared-venv: removed {first}, which no run holds",
                f"shared-venv: removed {second}, which no run holds",
            ]
        )
        assert log[4:] == [f"shared-venv: cold {third}"]

    def test_a_second_run_of_one_lock_waits_for_the_first(self, tmp_path: pathlib.Path) -> None:
        project = _recipe(tmp_path, "lock one\n")
        _venvs(tmp_path).mkdir(parents=True)
        holder = _holder(_venvs(tmp_path) / f"{_key(project)}.lock")
        try:
            blocked = _run(_script(tmp_path, project, after=":"), seconds=BLOCKED_SECONDS)
        finally:
            _release(holder)

        # timeout's own status for a command it killed.
        assert blocked.returncode == 124
        assert blocked.stdout == ""
        assert not (_venvs(tmp_path) / _key(project)).exists()
        assert _run(_script(tmp_path, project, after=":")).returncode == 0

    def test_a_process_the_recipe_leaves_behind_does_not_keep_the_lock(
        self, tmp_path: pathlib.Path
    ) -> None:
        project = _recipe(tmp_path, "lock one\n")
        pid_file = tmp_path / "orphan.pid"
        orphan = f"sh -c 'sleep 60 >/dev/null 2>&1 & echo $! > {pid_file}'"
        try:
            left = _run(_script(tmp_path, project, after=f"{FILLED_LINE}\n{closes_lock(orphan)}"))
            assert left.returncode == 0, left.stderr

            again = _run(_script(tmp_path, project, after=":"), seconds=BLOCKED_SECONDS)
        finally:
            os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)

        assert again.returncode == 0, again.stderr
        assert again.stdout.splitlines()[0] == "warm"

    def test_a_process_left_holding_the_descriptor_would_keep_it(
        self, tmp_path: pathlib.Path
    ) -> None:
        # The case above with the descriptor left open: what closes_lock is for.
        project = _recipe(tmp_path, "lock one\n")
        pid_file = tmp_path / "orphan.pid"
        orphan = f"sh -c 'sleep 60 >/dev/null 2>&1 & echo $! > {pid_file}'"
        try:
            assert _run(_script(tmp_path, project, after=orphan)).returncode == 0

            again = _run(_script(tmp_path, project, after=":"), seconds=BLOCKED_SECONDS)
        finally:
            os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)

        assert again.returncode == 124

    def test_a_project_without_a_lock_fails_the_build_naming_it(
        self, tmp_path: pathlib.Path
    ) -> None:
        project = _recipe(tmp_path, "lock one\n")
        (project / "poetry.lock").unlink()

        failed = _run(_script(tmp_path, project, after=":"))

        # The key program's own exit status, which set -e ends the script with.
        assert failed.returncode == 1
        assert failed.stderr.splitlines()[-1] == (
            f"FileNotFoundError: [Errno 2] No such file or directory: '{project}/poetry.lock'"
        )
        assert failed.stdout == ""
        assert not (tmp_path / "generation" / VENVS_DIRECTORY / "embed-api").exists()

    def test_a_project_declaring_python_314_selects_python314_from_path(
        self, tmp_path: pathlib.Path
    ) -> None:
        python3 = _require_executable("python3")
        bin_dir = tmp_path / "py314-bin"
        bin_dir.mkdir()
        called = tmp_path / "py314-calls.log"
        wrapper = bin_dir / "python3.14"
        wrapper.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$1\" >> '{called}'\nexec '{python3}' \"$@\"\n",
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
        pyproject = (
            '[tool.poetry]\nname = "embed-api"\n\n'
            '[tool.poetry.dependencies]\npython = ">=3.14,<3.15"\n'
        )
        project = _recipe(tmp_path, "lock 314\n", pyproject=pyproject)
        venv = _venvs(tmp_path) / _key(project)

        made = _run(
            _script(
                tmp_path,
                project,
                before=(f'PATH="{bin_dir}:$PATH"', "export PATH"),
                after=FILLED_LINE,
            )
        )

        assert made.returncode == 0, made.stderr
        assert made.stdout.splitlines() == ["cold", str(venv)]
        assert called.read_text(encoding="utf-8").splitlines() == ["-c", "-m"]
        assert (venv / FILLED_MARKER).exists()

    def test_a_project_declaring_python_314_fails_by_name_when_python314_is_absent(
        self, tmp_path: pathlib.Path
    ) -> None:
        python3 = _require_executable("python3")
        bin_dir = tmp_path / "no-py314-bin"
        bin_dir.mkdir()
        (bin_dir / "python3").symlink_to(python3)
        pyproject = (
            '[tool.poetry]\nname = "embed-api"\n\n'
            '[tool.poetry.dependencies]\npython = ">=3.14,<3.15"\n'
        )
        project = _recipe(tmp_path, "lock 314\n", pyproject=pyproject)

        failed = _run(
            _script(
                tmp_path,
                project,
                before=(f'PATH="{bin_dir}"', "export PATH"),
                after=":",
            )
        )

        assert failed.returncode == 1
        assert failed.stderr.splitlines()[-1] == "shared-venv: python3.14 not on PATH"
        assert not (tmp_path / "generation" / VENVS_DIRECTORY / "embed-api").exists()
