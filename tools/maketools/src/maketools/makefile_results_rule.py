"""The rule that every Makefile running mypy runs it behind ``$(MYPY_RESULTS)`` (MCPs board task dc4da9cc).

Without ``$(MYPY_RESULTS)``, a package's lint runs mypy without writing
``<prefix>.mypy.json`` into ``.check-results``, leaving mypy failures out of
``failures.json`` and ``fleet_dispatch_failed_cases``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

from maketools.check_results import MYPY_VARIABLE
from maketools.makefile_grammar import Violation, command_lines, tracked_makefiles

#: Matches a recipe command invoking mypy as a standalone command word.
MYPY_INVOCATION: Final[re.Pattern[str]] = re.compile(r"(?:^|\s)mypy(?:\s|$)")

#: The prefix required on every mypy recipe line.
REQUIRED_PREFIX: Final[str] = f"$({MYPY_VARIABLE}) "

#: The rule name reported by ``lint-makefiles``.
RULE_NAME: Final[str] = f"mypy recipe must run behind $({MYPY_VARIABLE})"


def check_results_rule(path: Path, text: str) -> list[Violation]:
    """Check that every mypy recipe line in one Makefile uses ``$(MYPY_RESULTS)``.

    Args:
        path: The Makefile.
        text: Its contents.

    Returns:
        One violation per unwrapped mypy command line.
    """
    found: list[Violation] = []
    for line_number, body in command_lines(text):
        if MYPY_INVOCATION.search(body) is None:
            continue
        if not body.startswith(REQUIRED_PREFIX):
            found.append(Violation(path=path, line_number=line_number, rule=RULE_NAME, text=body))
    return found


def lint_results(repo_root: Path) -> list[Violation]:
    """Apply :func:`check_results_rule` to every tracked Makefile.

    Args:
        repo_root: Repository root.

    Returns:
        Every violation across tracked Makefiles.
    """
    found: list[Violation] = []
    for makefile in tracked_makefiles(repo_root):
        found.extend(check_results_rule(makefile, makefile.read_text(encoding="utf-8")))
    return found


__all__ = ["MYPY_INVOCATION", "REQUIRED_PREFIX", "RULE_NAME", "check_results_rule", "lint_results"]
