"""Whole native elapsed time supersedes a shorter inner make verdict."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from platform_core.config import config_test_hooks

from fleet.core import names
from fleet.core.check_figures import BudgetOutcome, read_budget_reading
from fleet.core.dialect import PROLOGUE
from fleet.core.lane_budget import read_lane_budget, receipt_path, tail_line, timeout_path
from fleet.core.linux_unit_end import unit_end_script


def test_required_preparation_and_rehearsal_time_cannot_disappear() -> None:
    for microseconds in (1, 299_999_999, 300_000_000, 300_000_001, 323_000_000):
        tail = (
            "CHECK BUDGET: execution took 25s of 300s (old excluded rehearsal).\n"
            f"FLEET_LANE_BUDGET: {microseconds} 300\n"
        )
        result = read_budget_reading(tail)
        assert result == {
            "outcome": BudgetOutcome.EXCEEDED
            if microseconds > 300_000_000
            else BudgetOutcome.WITHIN,
            "seconds": (microseconds + 999_999) // 1_000_000,
            "bound": 300,
        }


@pytest.mark.parametrize("value", ["323000000 301", "junk", "-1 300", "1 300 extra"])
def test_a_malformed_or_different_budget_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="native lane budget"):
        read_lane_budget(f"FLEET_LANE_BUDGET: {value}\n")


def test_the_collector_reads_the_separate_file_or_explicit_absence(tmp_path: Path) -> None:
    assert read_lane_budget("no native record") is None
    for present in (False, True):
        if present:
            Path(receipt_path(str(tmp_path))).write_text("323000000 300\n", encoding="utf-8")
        run = subprocess.run(
            ["sh", "-eu", "-c", tail_line(str(tmp_path))],
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
        assert run.returncode == 0, run.stderr
        assert run.stdout == f"FLEET_LANE_BUDGET: {'323000000 300' if present else 'unavailable'}\n"
        # An earlier recipe marker never replaces the collector's frame.
        tail = "FLEET_LANE_BUDGET: 1 300\n" + run.stdout
        assert read_lane_budget(tail) == ((True, 323, 300) if present else None)
        if not present:
            assert read_budget_reading("CHECK BUDGET: inner took 25s of 300s\n" + tail) is None


@pytest.mark.parametrize("ending", ["timeout", "missing", "complete"])
def test_native_finalization_cannot_keep_a_premature_success(tmp_path: Path, ending: str) -> None:
    result = tmp_path / names.RESULT_NAME
    result.write_text("0\n", encoding="utf-8")
    if ending == "timeout":
        Path(timeout_path(str(tmp_path))).write_text("timeout\n", encoding="utf-8")
    elif ending == "complete":
        Path(receipt_path(str(tmp_path))).write_text("125000000 300\n", encoding="utf-8")
    script = unit_end_script(target=str(tmp_path), unit="fleet-test", prologue=PROLOGUE)
    run = subprocess.run(
        ["sh", "-eu", "-c", script],
        env={**config_test_hooks.get_environment(), "SERVICE_RESULT": "success"},
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert run.returncode == 0, run.stderr
    assert (
        result.read_text(encoding="utf-8")
        == {"timeout": "3\n", "missing": "125\n", "complete": "0\n"}[ending]
    )


@pytest.mark.parametrize("native_result", ["exit-code", "resources"])
@pytest.mark.parametrize("recipe_result", [0, 7])
def test_failed_native_stop_cannot_preserve_successful_recipe(
    tmp_path: Path, native_result: str, recipe_result: int
) -> None:
    result = tmp_path / names.RESULT_NAME
    result.write_text(f"{recipe_result}\n", encoding="utf-8")
    Path(receipt_path(str(tmp_path))).write_text("125000000 300\n", encoding="utf-8")
    script = unit_end_script(target=str(tmp_path), unit="fleet-test", prologue=PROLOGUE)
    run = subprocess.run(
        ["sh", "-eu", "-c", script],
        env={**config_test_hooks.get_environment(), "SERVICE_RESULT": native_result},
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert run.returncode == 0, run.stderr
    assert result.read_text(encoding="utf-8") == ("125\n" if recipe_result == 0 else "7\n")
    if recipe_result == 0:
        assert Path(names.log_path(str(tmp_path))).read_text(encoding="utf-8") == (
            f"FLEET_LANE_FINALIZATION_FAILED: native unit result {native_result}\n"
        )
