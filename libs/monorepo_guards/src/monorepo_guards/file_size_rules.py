"""Guard rule: no monolithic files.

The coding standard sets a 400-600 line ceiling on Python source and script
files, and up to 1,000 lines for test files under ``tests/`` (operator
streamlining ruling 2026-12-04, MCPs board task f5827a80).

There is no allowlist and no baseline. A file over its ceiling is a violation,
full stop -- backlogs get split, not recorded.
"""

from __future__ import annotations

from pathlib import Path

from monorepo_guards import Violation
from monorepo_guards.util import read_lines

LINE_CEILING = 600
TEST_LINE_CEILING = 1000
SOFT_TARGET = 400


def _ceiling_for(path: Path) -> int:
    """Select the line ceiling for a scanned Python file.

    Args:
        path: File path being scanned.

    Returns:
        :data:`TEST_LINE_CEILING` for files under a ``tests`` directory,
        otherwise :data:`LINE_CEILING`.
    """
    return TEST_LINE_CEILING if "tests" in path.parts else LINE_CEILING


def _worst_first(violation: Violation) -> tuple[int, str]:
    """Order violations longest file first, then by path.

    Args:
        violation: A file-size violation whose line_no carries the count.

    Returns:
        Sort key placing the longest file first.
    """
    return (-violation.line_no, str(violation.file))


class FileSizeRule:
    """Rule enforcing the 600-line src/scripts ceiling and 1000-line tests/ ceiling."""

    name = "file-size"

    def run(self, files: list[Path]) -> list[Violation]:
        """Report every file over its ceiling, longest first.

        Args:
            files: Python files selected by the guard configuration.

        Returns:
            One violation per over-ceiling file. ``line_no`` is the
            file's line count so the report reads as a measurement.
        """
        violations: list[Violation] = []
        for path in files:
            ceiling = _ceiling_for(path)
            lines = len(read_lines(path))
            if lines > ceiling:
                violations.append(
                    Violation(
                        file=path,
                        line_no=lines,
                        kind="file-over-ceiling",
                        line=(
                            f"{lines} lines, over the {ceiling}-line ceiling "
                            f"(target {SOFT_TARGET}-{ceiling}); "
                            "split it into cohesive modules by role"
                        ),
                    )
                )
        return sorted(violations, key=_worst_first)


__all__ = [
    "LINE_CEILING",
    "SOFT_TARGET",
    "TEST_LINE_CEILING",
    "FileSizeRule",
]
