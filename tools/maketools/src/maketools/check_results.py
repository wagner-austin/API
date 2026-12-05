"""Where an API check's runners write their structured results (MCPs board task dc4da9cc).

Matches MCPs ``packages/maketools/src/maketools/check_results.py`` and API
``tools/fleet/src/fleet/core/check_results.py`` so every API ``make check``
writes pytest JUnit XML, mypy JSON records, ``failures.json`` and
``totals.json`` into ``<package>/.check-results``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final

from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools import _test_hooks

#: The directory a check's results are written to, inside its package.
RESULTS_DIRECTORY_NAME: Final[str] = ".check-results"

#: The variable that names it to the check's children.
RESULTS_ENVIRONMENT_KEY: Final[str] = "CHECK_RESULTS_DIRECTORY"

#: What closes each report's name, after the directory make ran in.
PYTEST_REPORT_SUFFIX: Final[str] = ".pytest.junit.xml"
MYPY_REPORT_SUFFIX: Final[str] = ".mypy.json"

#: The make variable a lint line runs mypy behind, defined once in shell.mk.
MYPY_VARIABLE: Final[str] = "MYPY_RESULTS"

#: The maketools command a lint line runs mypy behind.
MYPY_COMMAND: Final[str] = "mypy-results"

#: Summary files written beside the raw reports for tools/fleet's tail read.
FAILURES_FILE_NAME: Final[str] = "failures.json"
TOTALS_FILE_NAME: Final[str] = "totals.json"

#: What stands for ``/`` in a report's name.
PREFIX_SEPARATOR: Final[str] = "+"

#: The option ``mypy-results`` takes before mypy's command.
PREFIX_OPTION: Final[str] = "--prefix="


def results_directory(working_directory: Path) -> Path:
    """The results directory of the package make is running in.

    Args:
        working_directory: The package's directory.

    Returns:
        ``<working_directory>/.check-results``.
    """
    return working_directory / RESULTS_DIRECTORY_NAME


def open_results(path: Path) -> None:
    """Make a check's results directory empty and present.

    Args:
        path: The directory, from :func:`results_directory`.

    Raises:
        OSError: When a leftover cannot be removed or the directory cannot
            be created.
    """
    if path.exists():
        _test_hooks.remove_tree(path)
    path.mkdir(parents=True, exist_ok=True)


def results_assignment(path: Path) -> str:
    """The make argument naming the check's results directory.

    Args:
        path: The directory, from :func:`results_directory`.

    Returns:
        ``CHECK_RESULTS_DIRECTORY=<path>``.
    """
    return f"{RESULTS_ENVIRONMENT_KEY}={path}"


def optional_results_directory(environment: Mapping[str, str]) -> Path | None:
    """The results directory named in ``environment``, or None when absent.

    A missing key means a standalone ``make lint`` or ``make test`` outside
    ``make check``; a present-but-blank value is refused explicitly so an
    empty assignment never silently drops reports.

    Args:
        environment: The runner's environment.

    Returns:
        The configured results directory, or None when unset.

    Raises:
        AppError: ``MAKETOOLS_CHECK_RESULTS_UNSET`` when the key is present
            with an empty or whitespace-only value.
    """
    if RESULTS_ENVIRONMENT_KEY not in environment:
        return None
    named = environment[RESULTS_ENVIRONMENT_KEY].strip()
    if not named:
        raise AppError(
            MaketoolsErrorCode.CHECK_RESULTS_UNSET,
            f"{RESULTS_ENVIRONMENT_KEY} is set to an empty value; "
            "make check names a non-empty .check-results directory",
        )
    return Path(named)


def report_prefix(package_directory: Path, repo_root: Path) -> str:
    """The report prefix for a package relative to ``repo_root``.

    Args:
        package_directory: Directory where the runner runs.
        repo_root: Repository root.

    Returns:
        Empty string at ``repo_root``, else the relative POSIX path with
        ``/`` replaced by :data:`PREFIX_SEPARATOR`.
    """
    resolved_package = package_directory.resolve()
    resolved_root = repo_root.resolve()
    if resolved_package == resolved_root:
        return ""
    return resolved_package.relative_to(resolved_root).as_posix().replace("/", PREFIX_SEPARATOR)


def report_path(results: Path, prefix: str, suffix: str) -> Path:
    """Where a runner writes its report.

    Args:
        results: The check's results directory.
        prefix: Report prefix for the directory where the runner ran.
        suffix: Report suffix (:data:`PYTEST_REPORT_SUFFIX` or
            :data:`MYPY_REPORT_SUFFIX`).

    Returns:
        ``<results>/<prefix><suffix>``.
    """
    return results / f"{prefix}{suffix}"


def reported_directory(name: str, suffix: str) -> str:
    """The directory a report's runner ran in, read back off its name.

    Args:
        name: The report's file name, closing with ``suffix``.
        suffix: The report's suffix.

    Returns:
        The directory relative to the repository root, ``""`` for the root.
    """
    return name.removesuffix(suffix).replace(PREFIX_SEPARATOR, "/")


def pytest_report_arguments(results: Path, prefix: str) -> list[str]:
    """The pytest flags that write xunit1 JUnit XML into ``results``.

    Args:
        results: The check's results directory.
        prefix: Report prefix for the package directory.

    Returns:
        ``["-o", "junit_family=xunit1", "--junitxml=<path>"]``.
    """
    target = report_path(results, prefix, PYTEST_REPORT_SUFFIX)
    return ["-o", "junit_family=xunit1", f"--junitxml={target}"]


__all__ = [
    "FAILURES_FILE_NAME",
    "MYPY_COMMAND",
    "MYPY_REPORT_SUFFIX",
    "MYPY_VARIABLE",
    "PREFIX_OPTION",
    "PREFIX_SEPARATOR",
    "PYTEST_REPORT_SUFFIX",
    "RESULTS_DIRECTORY_NAME",
    "RESULTS_ENVIRONMENT_KEY",
    "TOTALS_FILE_NAME",
    "open_results",
    "optional_results_directory",
    "pytest_report_arguments",
    "report_path",
    "report_prefix",
    "reported_directory",
    "results_assignment",
    "results_directory",
]
