"""Tests for ``maketools.check_results`` and ``scripts/make/shell.mk`` report variables."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from platform_core.errors import AppError

from maketools.check_results import (
    MYPY_REPORT_SUFFIX,
    PYTEST_REPORT_SUFFIX,
    RESULTS_DIRECTORY_NAME,
    RESULTS_ENVIRONMENT_KEY,
    open_results,
    optional_results_directory,
    pytest_report_arguments,
    report_path,
    report_prefix,
    reported_directory,
    results_assignment,
    results_directory,
)
from maketools.cli import repository_root
from tests.conftest import World


def test_results_directory_and_assignment(tmp_path: Path) -> None:
    results = results_directory(tmp_path)
    assert results == tmp_path / RESULTS_DIRECTORY_NAME
    assert results_assignment(results) == f"{RESULTS_ENVIRONMENT_KEY}={results}"


def test_open_results_creates_fresh_and_replaces_existing(tmp_path: Path) -> None:
    results = results_directory(tmp_path)
    open_results(results)
    assert results.is_dir()
    stale = results / "stale.txt"
    stale.write_text("old", encoding="utf-8")
    open_results(results)
    assert results.is_dir()
    assert not stale.exists()


def test_open_results_uses_remove_tree_hook_when_existing(world: World, tmp_path: Path) -> None:
    results = results_directory(tmp_path)
    results.mkdir()
    open_results(results)
    assert world.removed_trees == [results]


def test_optional_results_directory_handles_missing_valid_and_blank() -> None:
    assert optional_results_directory({}) is None
    assert optional_results_directory({RESULTS_ENVIRONMENT_KEY: "/tmp/out"}) == Path("/tmp/out")
    with pytest.raises(AppError, match=r"MAKETOOLS_CHECK_RESULTS_UNSET|empty value"):
        optional_results_directory({RESULTS_ENVIRONMENT_KEY: "   "})


def test_report_prefix_path_and_directory_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    package = root / "tools" / "fleet"
    package.mkdir(parents=True)
    assert report_prefix(root, root) == ""
    prefix = report_prefix(package, root)
    assert prefix == "tools+fleet"
    report = report_path(package / RESULTS_DIRECTORY_NAME, prefix, PYTEST_REPORT_SUFFIX)
    assert report.name == "tools+fleet.pytest.junit.xml"
    assert reported_directory(report.name, PYTEST_REPORT_SUFFIX) == "tools/fleet"
    assert reported_directory(MYPY_REPORT_SUFFIX, MYPY_REPORT_SUFFIX) == ""


def test_pytest_report_arguments_name_xunit1_and_junitxml(tmp_path: Path) -> None:
    results = tmp_path / RESULTS_DIRECTORY_NAME
    assert pytest_report_arguments(results, "tools+fleet") == [
        "-o",
        "junit_family=xunit1",
        f"--junitxml={results / 'tools+fleet.pytest.junit.xml'}",
    ]


def test_shell_mk_computes_prefix_and_mypy_results_in_real_make(tmp_path: Path) -> None:
    repo = repository_root()
    shell_mk = repo / "scripts" / "make" / "shell.mk"
    (tmp_path / "Makefile").write_text(
        f"include {shell_mk}\n"
        ".PHONY: show\n"
        "show:\n"
        "\t@echo PREFIX=$(CHECK_RESULTS_PREFIX)\n"
        "\t@echo MYPY=$(MYPY_RESULTS)\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        ("make", "-s", "show"),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = completed.stdout.splitlines()
    assert lines[0].startswith("PREFIX=")
    assert "mypy-results --prefix=" in lines[1]
