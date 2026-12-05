"""Tests for ``maketools.mypy_results``."""

from __future__ import annotations

from pathlib import Path

import pytest
from platform_core.errors import AppError

from maketools.check_reports import MypyRecord, MypySeverity, encode_mypy_record
from maketools.check_results import MYPY_REPORT_SUFFIX, RESULTS_ENVIRONMENT_KEY
from maketools.cli import dispatch
from maketools.commands import CommandResult
from maketools.mypy_results import JSON_OUTPUT, run_mypy_results
from tests.conftest import World


def _sample_records() -> str:
    err = MypyRecord(
        file="src/a.py",
        line=3,
        column=1,
        end_line=3,
        end_column=5,
        message="bad",
        hint="fix it",
        code="misc",
        severity=MypySeverity.ERROR,
    )
    note = MypyRecord(
        file="src/a.py",
        line=4,
        column=0,
        end_line=4,
        end_column=2,
        message="context",
        hint=None,
        code=None,
        severity=MypySeverity.NOTE,
    )
    return encode_mypy_record(err) + "\n" + encode_mypy_record(note) + "\n"


def test_usage_refused_without_prefix_or_command(world: World, tmp_path: Path) -> None:
    with pytest.raises(AppError, match="mypy-results --prefix=PREFIX"):
        run_mypy_results([], working_directory=tmp_path, environment={})
    with pytest.raises(AppError, match="mypy-results --prefix=PREFIX"):
        run_mypy_results(["--prefix=tools+fleet"], working_directory=tmp_path, environment={})


def test_writes_report_and_prints_findings_when_results_dir_set(
    world: World, tmp_path: Path
) -> None:
    results = tmp_path / ".check-results"
    results.mkdir()
    payload = _sample_records()
    world.answer = lambda argv: CommandResult(returncode=1, stdout=payload, stderr="warn\n")
    code = run_mypy_results(
        ["--prefix=tools+fleet", "poetry", "run", "mypy", "src"],
        working_directory=tmp_path,
        environment={RESULTS_ENVIRONMENT_KEY: str(results)},
    )
    assert code == 1
    assert world.answering_calls[0]["argv"] == ("poetry", "run", "mypy", "src", *JSON_OUTPUT)
    report = results / f"tools+fleet{MYPY_REPORT_SUFFIX}"
    assert report.read_text(encoding="utf-8") == payload
    assert world.errors == ["warn"]
    assert world.lines[0] == "src/a.py:3:2: error: bad  [misc]"
    assert world.lines[1] == "src/a.py:3: note: fix it"
    assert world.lines[2] == "src/a.py:4:1: note: context"
    assert "1 error(s) in 1 file(s), 2 record(s)" in world.lines[3]
    assert str(report) in world.lines[3]


def test_runs_without_writing_when_results_dir_absent(world: World, tmp_path: Path) -> None:
    world.answer = lambda argv: CommandResult(returncode=0, stdout="\n", stderr="")
    code = run_mypy_results(
        ["--prefix=tools+fleet", "poetry", "run", "mypy", "src"],
        working_directory=tmp_path,
        environment={},
    )
    assert code == 0
    assert world.errors == []
    assert "0 error(s) in 0 file(s), 0 record(s) (no results directory set)" in world.lines[0]


def test_prose_output_refuses_and_writes_no_report(world: World, tmp_path: Path) -> None:
    results = tmp_path / ".check-results"
    results.mkdir()
    world.answer = lambda argv: CommandResult(
        returncode=2, stdout="mypy: error: invalid option\n", stderr=""
    )
    with pytest.raises(AppError, match="opens no record, so no report was written"):
        run_mypy_results(
            ["--prefix=tools+fleet", "poetry", "run", "mypy", "src"],
            working_directory=tmp_path,
            environment={RESULTS_ENVIRONMENT_KEY: str(results)},
        )
    assert not (results / f"tools+fleet{MYPY_REPORT_SUFFIX}").exists()
    assert world.lines == ["mypy: error: invalid option"]


def test_command_mypy_results_dispatches_through_cli(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    world.answer = lambda argv: CommandResult(returncode=0, stdout="", stderr="")
    assert dispatch(["mypy-results", "--prefix=pkg", "poetry", "run", "mypy", "src"]) == 0
    assert world.answering_calls[0]["cwd"] == tmp_path
