"""A project's Dockerfile stages are built on its node before the lease (MCPs board task 9c6ee77d).

On 2026-12-10 MCPs/pg-backup-sidecar's check on lenovold (fleet job 4525c66e)
spent about 120 s of each container suite building the Dockerfile's
``postgres-runtime`` apt layer and was stopped at its 300 s budget; the same
stage, cached, built there in 17 s. The node runner now builds the declared
stages into the node's BuildKit cache before it takes the job's lease
(:mod:`fleet.core.image_fill`).

The first cases run the fill's script for real under ``/bin/sh``, with a
``docker`` found first on the PATH the script's prologue builds from
``$HOME``, which records how it was run and what it was given. The last
cases drive the hub's half against a scripted git and ssh.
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

from fleet.contracts.docker_stage import DockerStage
from fleet.contracts.project import ProjectConfig, decode_project_config
from fleet.core import _test_hooks, dialect, image_fill, venv_fill
from fleet.core.claim_window import CLAIM_LEASE_SECONDS
from tests.conftest import FakeRun, failed, ok

#: pg-backup-sidecar's stage, as the registry declares it.
RUNTIME: Final = DockerStage(dockerfile="pg-backup-sidecar/Dockerfile", target="postgres-runtime")

#: A second stage of the same Dockerfile.
BUILDER: Final = DockerStage(dockerfile="pg-backup-sidecar/Dockerfile", target="builder")

#: The job whose fill a case runs.
JOB: Final = "4525c66e-ea4f-421b-a00b-35d7f59b3d2b"

#: The Dockerfile, as a commit holds it.
DOCKERFILE: Final = "FROM node:24-bookworm-slim AS postgres-runtime\nRUN apt-get update\n"

#: The seconds the fill's own line ends with, which the clock decides.
SECONDS: Final[re.Pattern[str]] = re.compile(r" in \d+s\n\Z")


def _said(stdout: str) -> str:
    """What the fill printed, its seconds written as ``N``."""
    return SECONDS.sub(" in Ns", stdout)


def _fake_docker(home: pathlib.Path) -> pathlib.Path:
    """A ``docker`` the script's prologue finds first, recording each build.

    Args:
        home: The ``$HOME`` the script runs with.

    Returns:
        The file it records into: its arguments, the Dockerfile it was given
        and how many entries its build context held, one line each per run.
    """
    record = home / "docker-runs"
    binary = home / ".local" / "bin" / "docker"
    binary.parent.mkdir(parents=True)
    binary.write_text(
        "#!/bin/sh\n"
        "{\n"
        "  printf 'argv %s\\n' \"$*\"\n"
        '  printf \'dockerfile %s\\n\' "$(head -n 1 "$4")"\n'
        '  printf \'context %s\\n\' "$(ls -A "$9" | wc -l)"\n'
        f"}} >> '{record}'\n"
        'if [ "$6" = "${FAKE_DOCKER_FAILS_AT:-}" ]; then\n'
        "  echo '#6 ERROR: failed to solve: process \"/bin/sh -c apt-get update\" exit code 100'\n"
        "  exit 1\n"
        "fi\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return record


def _fill(
    tmp_path: pathlib.Path, stages: tuple[DockerStage, ...], *, fails_at: str = ""
) -> subprocess.CompletedProcess[str]:
    """Stage the Dockerfile and run one fill's script, as the node runs it.

    Args:
        tmp_path: The case's directory, the node's home and stage root.
        stages: The stages declared.
        fails_at: The target whose build the fake ``docker`` fails; empty
            for none.

    Returns:
        The finished script.
    """
    directory = pathlib.Path(image_fill.fill_directory(str(tmp_path / "stage"), JOB))
    (directory / "pg-backup-sidecar").mkdir(parents=True)
    (directory / RUNTIME["dockerfile"]).write_text(DOCKERFILE, encoding="utf-8")
    script = directory / "fill.sh"
    script.write_text(
        image_fill.fill_script(directory=str(directory), stages=stages), encoding="utf-8"
    )
    return subprocess.run(
        ["env", f"HOME={tmp_path}", f"FAKE_DOCKER_FAILS_AT={fails_at}", "/bin/sh", str(script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _build_argv(directory: pathlib.Path, target: str) -> str:
    """The arguments one stage's build is run with, after ``docker``."""
    return (
        f"build --progress=plain --file {directory}/pg-backup-sidecar/Dockerfile "
        f"--target {target} --output type=cacheonly {directory}/context"
    )


class TestTheFillRunForReal:
    def test_each_stage_is_built_cache_only_from_an_empty_context_and_named(
        self, tmp_path: pathlib.Path
    ) -> None:
        record = _fake_docker(tmp_path)
        directory = pathlib.Path(image_fill.fill_directory(str(tmp_path / "stage"), JOB))

        built = _fill(tmp_path, (RUNTIME, BUILDER))

        assert built.returncode == 0, built.stderr
        assert _said(built.stdout) == (
            "docker-stages: built pg-backup-sidecar/Dockerfile#postgres-runtime, "
            "pg-backup-sidecar/Dockerfile#builder before the check, in Ns"
        )
        assert record.read_text(encoding="utf-8").splitlines() == [
            f"argv {_build_argv(directory, 'postgres-runtime')}",
            "dockerfile FROM node:24-bookworm-slim AS postgres-runtime",
            "context 0",
            f"argv {_build_argv(directory, 'builder')}",
            "dockerfile FROM node:24-bookworm-slim AS postgres-runtime",
            "context 0",
        ]
        # The script, the Dockerfile and the builds' output went with the directory.
        assert not directory.exists()

    def test_a_build_that_fails_names_its_stage_and_stops_the_fill(
        self, tmp_path: pathlib.Path
    ) -> None:
        record = _fake_docker(tmp_path)

        failing = _fill(tmp_path, (RUNTIME, BUILDER), fails_at="postgres-runtime")

        assert failing.returncode == 1
        assert failing.stdout == ""
        assert failing.stderr.splitlines() == [
            "docker-stages: pg-backup-sidecar/Dockerfile#postgres-runtime failed:",
            '#6 ERROR: failed to solve: process "/bin/sh -c apt-get update" exit code 100',
        ]
        assert sum(line.startswith("argv ") for line in record.read_text().splitlines()) == 1
        assert not pathlib.Path(image_fill.fill_directory(str(tmp_path / "stage"), JOB)).exists()


def _plan(stages: tuple[DockerStage, ...]) -> ProjectConfig:
    """pg-backup-sidecar's declaration with the stages given."""
    declared: list[JSONValue] = [
        {"dockerfile": stage["dockerfile"], "target": stage["target"]} for stage in stages
    ]
    return decode_project_config(
        {
            "worker_ram_gb": 0.5,
            "minimum_workers": 2,
            "expected_minutes": 10,
            "required_tags": [],
            "docker_stages": declared,
            "source": None,
        }
    )


#: The job's commit.
SHA: Final = "62ee88612f" + "0" * 30


def _hub_fill(plan: ProjectConfig) -> str | None:
    """The hub's fill of the job on a node called lenovold."""
    return image_fill.fill(
        "lenovold",
        stage_root="/home/corvis/fleet/stage",
        job_id=JOB,
        plan=plan,
        mirror=pathlib.Path("/srv/mirrors/mcps"),
        sha=SHA,
    )


class TestTheHubsHalf:
    def test_it_sends_each_dockerfile_once_at_the_commit_and_runs_the_fill_under_its_bound(
        self,
    ) -> None:
        line = (
            "docker-stages: built pg-backup-sidecar/Dockerfile#postgres-runtime, "
            "pg-backup-sidecar/Dockerfile#builder before the check, in 118s"
        )
        runner = FakeRun([ok(DOCKERFILE), ok(""), ok(""), ok(f"{line}\n")])
        _test_hooks.run = runner

        answer = _hub_fill(_plan((RUNTIME, BUILDER)))

        assert answer == line
        directory = image_fill.fill_directory("/home/corvis/fleet/stage", JOB)
        assert runner.calls[0] == (
            *("git", "-C", "/srv/mirrors/mcps", "cat-file", "blob"),
            f"{SHA}:pg-backup-sidecar/Dockerfile",
        )
        assert runner.calls[1][-1] == dialect.write_command(
            f"{directory}/pg-backup-sidecar/Dockerfile"
        )
        assert runner.stdin[1] == DOCKERFILE.encode()
        assert runner.stdin[2] == (
            image_fill.fill_script(directory=directory, stages=(RUNTIME, BUILDER)).encode()
        )
        assert runner.calls[3][-2:] == ("/bin/sh", f"{directory}/fill.sh")
        assert runner.timeouts[3] == image_fill.FILL_SECONDS
        assert len(runner.calls) == 4

    def test_a_project_that_declares_no_stage_is_not_sent(self) -> None:
        runner = FakeRun([])
        _test_hooks.run = runner

        assert _hub_fill(_plan(())) is None
        assert runner.calls == []

    def test_a_dockerfile_the_mirror_cannot_give_refuses_the_job_before_the_node_is_asked(
        self,
    ) -> None:
        runner = FakeRun([failed(128, "fatal: path 'pg-backup-sidecar/Dockerfile' does not exist")])
        _test_hooks.run = runner

        with pytest.raises(AppError) as refused:
            _hub_fill(_plan((RUNTIME,)))

        assert refused.value.code is FleetErrorCode.EXPORT_FAILED
        assert "for the Dockerfile stages built before its check" in refused.value.message
        assert "does not exist" in refused.value.message
        assert len(runner.calls) == 1

    def test_its_bound_outlasts_the_cold_build_and_both_fills_end_inside_the_claim(
        self,
    ) -> None:
        # Lenovold's cold postgres-runtime build took about 120 s inside job 4525c66e.
        assert image_fill.FILL_SECONDS >= 5 * 120
        assert venv_fill.FILL_SECONDS + image_fill.FILL_SECONDS < CLAIM_LEASE_SECONDS
