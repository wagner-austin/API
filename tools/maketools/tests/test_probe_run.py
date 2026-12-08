"""Tests for :mod:`maketools.probe_run` and ``scripts/make/shell.mk`` probe wiring."""

from __future__ import annotations

from pathlib import Path

import pytest
from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools import cli, probe_run
from tests.conftest import World

REPO_ROOT = Path(__file__).resolve().parents[3]
SHELL_MK = REPO_ROOT / "scripts" / "make" / "shell.mk"


def test_require_test_filter_accepts_valid_and_refuses_invalid() -> None:
    raw, tokens = probe_run.require_test_filter(
        {"TESTS": "tests/test_a.py::test_one,tests/test_b.py"}
    )
    assert raw == "tests/test_a.py::test_one,tests/test_b.py"
    assert tokens == ("tests/test_a.py::test_one", "tests/test_b.py")

    for bad in (
        "",
        "../escape.py",
        "tests//bad.py",
        "tests/a.py;id",
        "a" * (probe_run.TEST_FILTER_MAX_CHARS + 1),
    ):
        with pytest.raises(AppError) as raised:
            probe_run.require_test_filter({"TESTS": bad})
        assert raised.value.code is MaketoolsErrorCode.USAGE


def test_run_probe_syncs_poetry_then_runs_targeted_pytest(world: World, tmp_path: Path) -> None:
    world.environment["TESTS"] = "tests/test_probe_run.py::test_one"
    world.inheriting_codes = [0, 0]

    code = probe_run.run_probe([], working_directory=tmp_path, environment=world.environment)

    assert code == 0
    assert [call["argv"] for call in world.inheriting_calls] == [
        ("poetry", "sync", "--no-cache", "--with", "dev"),
        ("poetry", "run", "pytest", "--no-cov", "-v", "tests/test_probe_run.py::test_one"),
    ]
    assert any("DIAGNOSTIC PASSED" in line for line in world.lines)
    assert all("=== ALL CHECKS PASSED ===" not in line for line in world.lines)


def test_run_probe_stops_on_first_failure_and_refuses_extra_args(
    world: World, tmp_path: Path
) -> None:
    world.environment["TESTS"] = "tests/test_a.py"
    world.inheriting_codes = [2]

    assert probe_run.run_probe([], working_directory=tmp_path, environment=world.environment) == 2
    assert len(world.inheriting_calls) == 1

    with pytest.raises(AppError) as raised:
        probe_run.run_probe(["extra"], working_directory=tmp_path, environment=world.environment)
    assert raised.value.code is MaketoolsErrorCode.USAGE


def test_cli_probe_and_shell_mk_wiring(world: World) -> None:
    world.environment["TESTS"] = "tests/test_cli.py"
    world.inheriting_codes = [0, 0]

    assert cli.main(["probe"]) == 0
    text = SHELL_MK.read_text(encoding="utf-8")
    assert "\nprobe:\n\t$(PYTHON) -u $(MAKETOOLS_RUN) probe\n" in text
    assert "\nprobe-fleet:\n" in text
    assert "$(PYTHON) -u $(MCPS_MAKETOOLS_RUN) probe-fleet\n" in text
