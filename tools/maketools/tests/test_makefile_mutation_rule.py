"""Read-only verification rule and real unformatted-commit refusal (MCPs board task 9bfcb432).

Unit tests verify that ``lint-makefiles`` refuses ``ruff check --fix`` and
mutating ``ruff format`` on any target reachable from ``check``,
``_check-unbudgeted``, ``lint``, or ``test``, while allowing read-only
``ruff check .`` and ``ruff format --check --diff .`` as well as a standalone
``format`` target.

Real-process tests drive real ``make check`` through ``check-budget`` and real
``ruff`` on a committed fixture repository to prove unformatted and
ruff-fixable commits fail naming each offending file without rewriting the tree.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from maketools import _test_hooks
from maketools.cli import repository_root
from maketools.makefile_grammar import Violation
from maketools.makefile_mutation_rule import (
    check_mutation_rule,
    lint_mutations,
    parse_targets,
    reachable_verification_targets,
)
from tests.conftest import World

#: The old mutating API lint recipe that masked formatting drift on fleet nodes.
MUTATING = """include ../../scripts/make/shell.mk

.PHONY: lint test check _check-unbudgeted format

# Leading comment
VAR := value

lint:
\t
\t# comment inside recipe
\t@echo "ruff format ."
\tpoetry run ruff check . --fix
\tpoetry run ruff format .

test:
\t$(PYTHON) ../../tools/maketools/scripts/run.py test

_check-unbudgeted: lint | test

check:
\t$(PYTHON) ../../tools/maketools/scripts/run.py check-budget
\t@echo "=== ALL CHECKS PASSED ==="

format:
\tpoetry run ruff check . --fix
\tpoetry run ruff format .
"""

#: The read-only verification recipe replacing it.
VERIFYING = MUTATING.replace(
    "\tpoetry run ruff check . --fix\n\tpoetry run ruff format .\n\ntest:",
    "\tpoetry run ruff check .\n\tpoetry run ruff format --check --diff .\n\ntest:",
)


def test_mutating_ruff_commands_on_verification_paths_fire(tmp_path: Path) -> None:
    path = tmp_path / "Makefile"
    assert check_mutation_rule(path, MUTATING) == [
        Violation(
            path=path,
            line_number=12,
            rule="lint: verification target must not run ruff check --fix (use ruff check .)",
            text="poetry run ruff check . --fix",
        ),
        Violation(
            path=path,
            line_number=13,
            rule=(
                "lint: verification target must not run ruff format "
                "(use ruff format --check --diff .)"
            ),
            text="poetry run ruff format .",
        ),
    ]


def test_verifying_recipes_and_standalone_format_target_pass(tmp_path: Path) -> None:
    assert check_mutation_rule(tmp_path / "Makefile", VERIFYING) == []


def test_transitive_and_multi_target_verification_rules_are_checked_once(tmp_path: Path) -> None:
    text = """\torphan command before any target

.PHONY: lint helper other

lint check: helper helper
\tpoetry run ruff check --fix-only .

helper: external_dep
\tpoetry run ruff format --diff .

other:
\tpoetry run ruff format .
"""
    graph = parse_targets(text)
    assert reachable_verification_targets(graph) == ["check", "lint", "helper"]
    violations = check_mutation_rule(tmp_path / "Makefile", text)
    assert [(v["line_number"], v["text"]) for v in violations] == [
        (6, "poetry run ruff check --fix-only ."),
        (9, "poetry run ruff format --diff ."),
    ]


@pytest.mark.parametrize(
    "recipe",
    [
        "poetry run ruff check .",
        "poetry run ruff format --check .",
        "poetry run ruff format --check --diff .",
    ],
)
def test_readonly_ruff_forms_pass(tmp_path: Path, recipe: str) -> None:
    assert check_mutation_rule(tmp_path / "Makefile", f"lint:\n\t{recipe}\n") == []


def test_every_tracked_makefile_runs_readonly_verification() -> None:
    assert lint_mutations(repository_root()) == []


def test_lint_mutations_reports_each_offending_makefile(world: World) -> None:
    root = repository_root()
    bad = root / "tools" / "maketools" / "runs" / "mutation-rule" / "Makefile"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(MUTATING, encoding="utf-8")
    world.tracked = [bad.relative_to(root)]
    try:
        violations = lint_mutations(root)
    finally:
        bad.unlink()
    assert [v["line_number"] for v in violations] == [12, 13]


def _run_fixture_check(fixture_root: Path, source: str) -> subprocess.CompletedProcess[str]:
    """Commit ``bad.py`` in a temporary git repo and run real ``make check``."""
    repo_root = repository_root()
    ruff_bin = Path(sys.executable).parent / "ruff"
    assert ruff_bin.is_file(), f"expected ruff alongside {sys.executable}"
    (fixture_root / "bad.py").write_text(source, encoding="utf-8")
    budget_cmd = (
        "import sys; from pathlib import Path; "
        "from maketools.budget_run import run_check_budget; "
        'sys.exit(run_check_budget(Path.cwd(), "unformatted-fixture"))'
    )
    (fixture_root / "Makefile").write_text(
        ".PHONY: lint check _check-unbudgeted\n\n"
        "lint:\n"
        f"\t{ruff_bin} check .\n"
        f"\t{ruff_bin} format --check --diff .\n\n"
        "_check-unbudgeted: lint\n\n"
        "check:\n"
        f"\t{sys.executable} -c '{budget_cmd}'\n"
        '\t@echo "=== ALL CHECKS PASSED ==="\n',
        encoding="utf-8",
    )
    if not (fixture_root / ".git").exists():
        subprocess.run(["git", "init", "-q"], cwd=fixture_root, check=True, timeout=15)
        subprocess.run(
            ["git", "config", "user.email", "fixture@example.invalid"],
            cwd=fixture_root,
            check=True,
            timeout=15,
        )
        subprocess.run(
            ["git", "config", "user.name", "Fixture"],
            cwd=fixture_root,
            check=True,
            timeout=15,
        )
    subprocess.run(["git", "add", "bad.py", "Makefile"], cwd=fixture_root, check=True, timeout=15)
    subprocess.run(
        ["git", "commit", "-q", "--allow-empty", "-m", "fixture"],
        cwd=fixture_root,
        check=True,
        timeout=15,
    )
    env = _test_hooks.environ()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root / "tools/maketools/src"), str(repo_root / "libs/platform_core/src")]
    )
    return subprocess.run(
        ["make", "--no-print-directory", "check"],
        cwd=fixture_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_real_check_fails_unformatted_and_fixable_commits_without_mutating_the_tree(
    tmp_path: Path,
) -> None:
    unformatted = "x=1+2\n"
    failed_format = _run_fixture_check(tmp_path, unformatted)
    assert failed_format.returncode != 0
    combined_format = failed_format.stdout + failed_format.stderr
    assert "bad.py" in combined_format
    assert (tmp_path / "bad.py").read_text(encoding="utf-8") == unformatted

    unused_import = "import os\n\nx = 1\n"
    failed_lint = _run_fixture_check(tmp_path, unused_import)
    assert failed_lint.returncode != 0
    combined_lint = failed_lint.stdout + failed_lint.stderr
    assert "bad.py" in combined_lint
    assert "F401" in combined_lint
    assert (tmp_path / "bad.py").read_text(encoding="utf-8") == unused_import

    clean = "x = 1 + 2\n"
    passed = _run_fixture_check(tmp_path, clean)
    assert passed.returncode == 0, passed.stdout + passed.stderr
    assert passed.stdout.splitlines()[-1] == "=== ALL CHECKS PASSED ==="
