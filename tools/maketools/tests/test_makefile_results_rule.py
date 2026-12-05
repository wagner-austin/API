"""Tests for ``maketools.makefile_results_rule``."""

from __future__ import annotations

from pathlib import Path

from maketools.cli import repository_root
from maketools.makefile_results_rule import RULE_NAME, check_results_rule, lint_results


def test_unwrapped_mypy_is_refused_and_wrapped_mypy_passes(tmp_path: Path) -> None:
    bad = (
        "include ../../scripts/make/shell.mk\n"
        "lint:\n"
        "\tpoetry run ruff check .\n"
        "\tpoetry run mypy src tests scripts\n"
        "\t$(MAKETOOLS) venv-exec mypy tests scripts\n"
    )
    violations = check_results_rule(tmp_path / "Makefile", bad)
    assert [v["line_number"] for v in violations] == [4, 5]
    assert all(v["rule"] == RULE_NAME for v in violations)

    good = (
        "include ../../scripts/make/shell.mk\n"
        "lint:\n"
        "\t$(MYPY_RESULTS) poetry run mypy src tests scripts\n"
        "\t$(MYPY_RESULTS) $(MAKETOOLS) venv-exec mypy tests scripts\n"
    )
    assert check_results_rule(tmp_path / "Makefile", good) == []


def test_every_tracked_makefile_in_repo_passes_results_rule() -> None:
    assert lint_results(repository_root()) == []
