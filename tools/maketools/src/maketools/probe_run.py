"""``probe``: run a fast diagnostic targeted pytest probe on a fleet node.

Board task fbda6232. Invoked by ``make probe TESTS=<filter>`` from
``scripts/make/shell.mk``. Syncs the package's Poetry dev environment, runs
``poetry run pytest --no-cov -v <tokens...>`` with no coverage and no lint,
and never prints ``=== ALL CHECKS PASSED ===``.

Standard library only so ``scripts/run.py`` runs it under the system Python.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools import _test_hooks

#: Environment variable carrying the comma-separated pytest target filter.
TESTS_VARIABLE: Final[str] = "TESTS"

#: Maximum character length of ``TESTS`` (MCPs mig 1126 CHECK twin).
TEST_FILTER_MAX_CHARS: Final[int] = 512

#: Safe targeted test filter grammar (MCPs mig 1126 CHECK twin).
TEST_FILTER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\A[A-Za-z0-9][A-Za-z0-9._/-]*(::[A-Za-z0-9_][A-Za-z0-9._-]*)*"
    r"(,[A-Za-z0-9][A-Za-z0-9._/-]*(::[A-Za-z0-9_][A-Za-z0-9._-]*)*){0,15}\Z"
)

#: Per-step wall-clock bound for a diagnostic probe step (10 minutes).
PROBE_TIMEOUT_SECONDS: Final[int] = 600


def require_test_filter(environment: Mapping[str, str]) -> tuple[str, tuple[str, ...]]:
    """Read and validate ``TESTS`` from ``environment``.

    Args:
        environment: Process environment.

    Returns:
        ``(raw, tokens)`` where ``tokens`` are the comma-separated pytest node ids.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` when ``TESTS`` is absent or malformed.
    """
    raw = environment.get(TESTS_VARIABLE, "").strip()
    if (
        not raw
        or len(raw) > TEST_FILTER_MAX_CHARS
        or TEST_FILTER_PATTERN.fullmatch(raw) is None
        or ".." in raw
        or "//" in raw
    ):
        raise AppError(
            MaketoolsErrorCode.USAGE,
            f"{TESTS_VARIABLE}={raw!r} must be 1..16 comma-separated test paths or pytest "
            "node ids with no '..' or '//'",
        )
    return raw, tuple(raw.split(","))


def run_probe(
    arguments: Sequence[str], *, working_directory: Path, environment: Mapping[str, str]
) -> int:
    """Sync Poetry dev dependencies and run only the targeted pytest nodes.

    Args:
        arguments: Must be empty; target filter arrives in ``TESTS``.
        working_directory: Package directory ``make probe`` runs in.
        environment: Process environment carrying ``TESTS=<filter>``.

    Returns:
        0 when every step passes, else the first failing step's exit code.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` on unexpected arguments or invalid ``TESTS``.
    """
    if arguments:
        raise AppError(
            MaketoolsErrorCode.USAGE,
            f"probe takes no arguments, got {list(arguments)}; pass {TESTS_VARIABLE}=<filter>",
        )
    raw, tokens = require_test_filter(environment)
    steps: tuple[tuple[str, ...], ...] = (
        ("poetry", "sync", "--no-cache", "--with", "dev"),
        ("poetry", "run", "pytest", "--no-cov", "-v", *tokens),
    )
    _test_hooks.write_line(
        f"probe: diagnostic run for {TESTS_VARIABLE}={raw} (no coverage, no lint)"
    )
    for argv in steps:
        code = _test_hooks.run_inheriting(
            argv,
            cwd=working_directory,
            env=environment,
            new_session=False,
            timeout_seconds=PROBE_TIMEOUT_SECONDS,
        )
        if code != 0:
            return code
    _test_hooks.write_line(
        f"probe: DIAGNOSTIC PASSED ({TESTS_VARIABLE}={raw}; not a closure check)"
    )
    return 0


__all__ = [
    "PROBE_TIMEOUT_SECONDS",
    "TESTS_VARIABLE",
    "TEST_FILTER_MAX_CHARS",
    "TEST_FILTER_PATTERN",
    "require_test_filter",
    "run_probe",
]
