"""A shared virtualenv's lock is filled on its node before the lease (MCPs board task 1123a7e6).

On 2026-12-10 MCPs/doc-extract-api's first check of a cp314 lock on loki was
stopped at its 300 s budget in ``deps``, still fetching the cu128 torch and
nvidia-* wheels at the 3.5 MB/s loki reads from PyPI, and the run after it
spent 199 s fetching the rest (fleet job 63bf611a). The node runner now fills
the virtualenv for the job's lock before it takes the lease
(:mod:`fleet.core.venv_fill`).

The first cases run the fill's script for real, under ``/bin/sh`` with
util-linux's ``flock`` and this host's ``python3 -m venv``, against a stage
root under ``tmp_path``. ``poetry`` is a script that records how it was run
and marks the virtualenv it was given, found first on the PATH the script's
prologue builds from ``$HOME``. The last cases drive the hub's half against
a scripted git and ssh.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
from typing import Final

import pytest
from platform_core.error_codes_fleet import FleetErrorCode
from platform_core.errors import AppError
from platform_core.json_utils import JSONValue

from fleet.contracts.project import ProjectConfig, decode_project_config
from fleet.contracts.source import InstallStep, ProjectSource
from fleet.core import _test_hooks, dialect, venv_fill
from fleet.core.claim_window import CLAIM_LEASE_SECONDS
from fleet.core.shared_venv import FILLED_MARKER, VENVS_DIRECTORY, shared_venv_lines
from fleet.core.tool_caches import REMOVAL_GRACE_SECONDS
from tests.conftest import FakeRun, failed, ok

#: The project, as MCPs declares embed-api.
PATH: Final = "embed-api"

#: Its one deps step, as the registry declares it.
STEP: Final = InstallStep(
    phase="deps", argv=("poetry", "-C", PATH, "install", "--no-cache", "--with", "dev")
)

#: The job whose fill a case runs.
JOB: Final = "9f0c3a1e-5b7d-4e2a-8c61-0d4f2b9e7a13"

#: The two files, as a commit holds them.
PYPROJECT: Final = '[tool.poetry]\nname = "embed-api"\n'
LOCK: Final = '[[package]]\nname = "torch"\nversion = "2.10.0+cu128"\n'

#: The seconds the fill's own line ends with, which the clock decides.
SECONDS: Final[re.Pattern[str]] = re.compile(r" in \d+s\n\Z")


def _said(stdout: str) -> str:
    """What the fill printed, its seconds written as ``N``."""
    return SECONDS.sub(" in Ns", stdout)


def _fake_poetry(home: pathlib.Path) -> pathlib.Path:
    """A ``poetry`` the script's prologue finds first, recording each run.

    Args:
        home: The ``$HOME`` the script runs with.

    Returns:
        The file it records into: its arguments, its directory, and the
        variables a fill sets, one line each per run.
    """
    record = home / "poetry-runs"
    binary = home / ".local" / "bin" / "poetry"
    binary.parent.mkdir(parents=True)
    binary.write_text(
        "#!/bin/sh\n"
        "{\n"
        "  printf 'argv %s\\n' \"$*\"\n"
        "  printf 'cwd %s\\n' \"$(pwd)\"\n"
        "  printf 'venv %s\\n' \"$VIRTUAL_ENV\"\n"
        "  printf 'cache %s\\n' \"$POETRY_CACHE_DIR\"\n"
        "  printf 'in-project %s\\n' \"$POETRY_VIRTUALENVS_IN_PROJECT\"\n"
        f"}} >> '{record}'\n"
        'if [ -n "${FAKE_POETRY_FAILS:-}" ]; then echo "$FAKE_POETRY_FAILS"; exit 1; fi\n'
        ': > "$VIRTUAL_ENV/installed"\n',
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return record


def _staged(stage: pathlib.Path) -> pathlib.Path:
    """The fill's directory, holding the two files as the hub sends them.

    Args:
        stage: The node's stage root.

    Returns:
        The directory.
    """
    directory = pathlib.Path(venv_fill.fill_directory(str(stage), JOB))
    (directory / PATH).mkdir(parents=True)
    (directory / PATH / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (directory / PATH / "poetry.lock").write_text(LOCK, encoding="utf-8")
    return directory


def _fill(tmp_path: pathlib.Path, *, fails: str = "") -> subprocess.CompletedProcess[str]:
    """Stage the files and run one fill's script, as the node runs it.

    Args:
        tmp_path: The case's directory, the node's home and stage root.
        fails: What the fake ``poetry`` prints before it exits 1; empty for
            one that succeeds.

    Returns:
        The finished script.
    """
    stage = tmp_path / "stage"
    directory = _staged(stage)
    script = directory / "fill.sh"
    script.write_text(
        venv_fill.fill_script(
            directory=str(directory),
            path=PATH,
            steps=(STEP,),
            cache_root=str(stage / "cache"),
        ),
        encoding="utf-8",
    )
    return subprocess.run(
        ["env", f"HOME={tmp_path}", f"FAKE_POETRY_FAILS={fails}", "/bin/sh", str(script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _generation(tmp_path: pathlib.Path) -> pathlib.Path:
    """The cache generation the fill read, by the name ``current`` holds."""
    tools = tmp_path / "stage" / "cache" / "tools"
    return tools / (tools / "current").read_text(encoding="utf-8").strip()


def _venv(tmp_path: pathlib.Path) -> pathlib.Path:
    """The one virtualenv the fill made, beside its lock file."""
    made = [
        entry
        for entry in (_generation(tmp_path) / VENVS_DIRECTORY / PATH).iterdir()
        if entry.is_dir()
    ]
    assert len(made) == 1, made
    assert re.fullmatch(r"[0-9a-f]{16}", made[0].name) is not None
    return made[0]


class TestTheFillRunForReal:
    def test_a_new_lock_is_filled_with_the_lock_alone_and_marked(
        self, tmp_path: pathlib.Path
    ) -> None:
        record = _fake_poetry(tmp_path)

        filled = _fill(tmp_path)

        assert filled.returncode == 0, filled.stderr
        venv = _venv(tmp_path)
        assert _said(filled.stdout) == f"shared-venv: filled {venv} before the check, in Ns"
        assert (venv / FILLED_MARKER).exists()
        assert (venv / "installed").exists()
        assert record.read_text(encoding="utf-8").splitlines() == [
            "argv -C embed-api install --no-cache --with dev --no-root --no-directory",
            f"cwd {venv_fill.fill_directory(str(tmp_path / 'stage'), JOB)}",
            f"venv {venv}",
            f"cache {_generation(tmp_path) / 'pypoetry'}",
            "in-project true",
        ]
        # The script, the two files and the steps' output went with the directory.
        assert not pathlib.Path(venv_fill.fill_directory(str(tmp_path / "stage"), JOB)).exists()

    def test_a_lock_filled_before_is_left_as_it_is(self, tmp_path: pathlib.Path) -> None:
        record = _fake_poetry(tmp_path)
        assert _fill(tmp_path).returncode == 0
        runs = record.read_text(encoding="utf-8")

        again = _fill(tmp_path)

        assert again.returncode == 0, again.stderr
        assert _said(again.stdout) == f"shared-venv: warm {_venv(tmp_path)} before the check, in Ns"
        assert record.read_text(encoding="utf-8") == runs

    def test_the_check_reads_the_virtualenv_the_fill_made_warm(
        self, tmp_path: pathlib.Path
    ) -> None:
        _fake_poetry(tmp_path)
        filled = _fill(tmp_path)
        assert filled.returncode == 0, filled.stderr
        export = tmp_path / "export" / PATH
        export.mkdir(parents=True)
        (export / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
        (export / "poetry.lock").write_text(LOCK, encoding="utf-8")
        unit = tmp_path / "unit.sh"
        unit.write_text(
            "\n".join(
                (
                    "set -eu",
                    f"tool_cache='{_generation(tmp_path)}'",
                    *shared_venv_lines(recipe=str(export), path=PATH, log=str(tmp_path / "log")),
                    'printf \'%s %s\\n\' "$venv_state" "$VIRTUAL_ENV"',
                )
            )
            + "\n",
            encoding="utf-8",
        )

        read = subprocess.run(
            ["/bin/sh", str(unit)], capture_output=True, text=True, check=False, timeout=60
        )

        assert read.returncode == 0, read.stderr
        venv = _venv(tmp_path)
        assert read.stdout.splitlines() == [f"warm {venv}"]
        assert (venv / "installed").exists()

    def test_a_step_that_fails_names_itself_and_leaves_the_virtualenv_unmarked(
        self, tmp_path: pathlib.Path
    ) -> None:
        _fake_poetry(tmp_path)

        failing = _fill(tmp_path, fails="Because torch (2.10.0+cu128) has no wheel here")

        assert failing.returncode == 1
        assert failing.stdout == ""
        assert failing.stderr.splitlines() == [
            "shared-venv: poetry -C embed-api install --no-cache --with dev --no-root "
            "--no-directory 9>&- failed:",
            "Because torch (2.10.0+cu128) has no wheel here",
        ]
        venv = _venv(tmp_path)
        assert not (venv / FILLED_MARKER).exists()
        assert not pathlib.Path(venv_fill.fill_directory(str(tmp_path / "stage"), JOB)).exists()


def _plan(*, shared: bool, install: tuple[InstallStep, ...]) -> tuple[ProjectConfig, ProjectSource]:
    """embed-api's declaration and its source.

    Args:
        shared: Whether it declares ``shared_venv``.
        install: Its install steps.

    Returns:
        The two.
    """
    steps: list[JSONValue] = []
    for step in install:
        argv: list[JSONValue] = [*step["argv"]]
        steps.append({"phase": step["phase"], "argv": argv})
    plan = decode_project_config(
        {
            "worker_ram_gb": 2.4,
            "minimum_workers": 2,
            "expected_minutes": 8,
            "required_tags": [],
            "shared_venv": shared,
            "source": {
                "remote": "https://github.com/wagner-austin/MCPs.git",
                "path": PATH,
                "install": steps,
                "companions": [],
            },
        }
    )
    source = plan["source"]
    assert source is not None
    return plan, source


def _hub_fill(plan: ProjectConfig, source: ProjectSource) -> str | None:
    """The hub's fill of the job on a node called loki."""
    return venv_fill.fill(
        "loki",
        stage_root="/home/corvis/fleet/stage",
        job_id=JOB,
        plan=plan,
        source=source,
        mirror=pathlib.Path("/srv/mirrors/mcps"),
        sha="b77ca22672" + "0" * 30,
    )


class TestTheHubsHalf:
    def test_it_sends_the_two_files_at_the_commit_and_runs_the_fill_under_its_bound(
        self,
    ) -> None:
        sha = "b77ca22672" + "0" * 30
        runner = FakeRun(
            [
                ok(PYPROJECT),
                ok(""),
                ok(LOCK),
                ok(""),
                ok(""),
                ok(
                    "cache-generations: carried 545 of 545 wheels from generation 1 into 2; "
                    "0 unread since it began, 0 without a zip end\n"
                    "shared-venv: filled /v before the check, in 212s\n"
                ),
            ]
        )
        _test_hooks.run = runner

        answer = _hub_fill(*_plan(shared=True, install=(STEP,)))

        assert answer == (
            "cache-generations: carried 545 of 545 wheels from generation 1 into 2; "
            "0 unread since it began, 0 without a zip end; "
            "shared-venv: filled /v before the check, in 212s"
        )
        directory = venv_fill.fill_directory("/home/corvis/fleet/stage", JOB)
        assert runner.calls[0] == (
            "git",
            "-C",
            "/srv/mirrors/mcps",
            "cat-file",
            "blob",
            f"{sha}:{PATH}/pyproject.toml",
        )
        assert runner.calls[2][-1] == f"{sha}:{PATH}/poetry.lock"
        assert runner.calls[1][-1] == dialect.write_command(f"{directory}/{PATH}/pyproject.toml")
        assert runner.calls[3][-1] == dialect.write_command(f"{directory}/{PATH}/poetry.lock")
        assert runner.stdin[1] == PYPROJECT.encode()
        assert runner.stdin[3] == LOCK.encode()
        assert runner.calls[5][-2:] == ("/bin/sh", f"{directory}/fill.sh")
        assert runner.timeouts[5] == venv_fill.FILL_SECONDS
        assert runner.stdin[4] == (
            venv_fill.fill_script(
                directory=directory,
                path=PATH,
                steps=(STEP,),
                cache_root="/home/corvis/fleet/stage/cache",
            ).encode()
        )

    @pytest.mark.parametrize(
        ("shared", "install"),
        [(False, (STEP,)), (True, ()), (True, (InstallStep(phase="install", argv=("make", "x")),))],
    )
    def test_a_project_with_no_shared_lock_to_fill_is_not_sent(
        self, shared: bool, install: tuple[InstallStep, ...]
    ) -> None:
        runner = FakeRun([])
        _test_hooks.run = runner

        assert _hub_fill(*_plan(shared=shared, install=install)) is None
        assert runner.calls == []

    def test_a_file_the_mirror_cannot_give_refuses_the_job_before_the_node_is_asked(
        self,
    ) -> None:
        runner = FakeRun([failed(128, "fatal: path 'embed-api/pyproject.toml' does not exist")])
        _test_hooks.run = runner

        with pytest.raises(AppError) as refused:
            _hub_fill(*_plan(shared=True, install=(STEP,)))

        assert refused.value.code is FleetErrorCode.EXPORT_FAILED
        assert "does not exist" in refused.value.message
        assert len(runner.calls) == 1

    def test_its_bound_ends_before_the_claim_and_the_generation_it_fills(self) -> None:
        # Loki's 3.5 MB/s fetches 6.3 GB in the bound, more than the 5.7 GB
        # cu128 set; the claim's hour and the removal grace both outlast it.
        assert venv_fill.FILL_SECONDS * 3.5 / 1000 > 5.7
        assert venv_fill.FILL_SECONDS < CLAIM_LEASE_SECONDS
        assert venv_fill.FILL_SECONDS < REMOVAL_GRACE_SECONDS
