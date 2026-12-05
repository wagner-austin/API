"""``mypy-results``: keep mypy's JSON records and print each finding (MCPs board task dc4da9cc).

Runs mypy with ``--output json``, validates every line as a mypy JSON record,
writes the report into ``CHECK_RESULTS_DIRECTORY`` when set (during ``make
check``), prints each finding in mypy's human-readable format, and returns
mypy's exit code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools import _test_hooks
from maketools.check_reports import FAILING, decode_mypy_report, mypy_finding, prose_lines
from maketools.check_results import (
    MYPY_REPORT_SUFFIX,
    PREFIX_OPTION,
    optional_results_directory,
    report_path,
)
from maketools.workspace import FANOUT_WALL_SECONDS

#: Appended to the mypy invocation so every finding is emitted as JSON.
JSON_OUTPUT: Final[tuple[str, str]] = ("--output", "json")

#: Usage string raised on malformed CLI arguments.
USAGE: Final[str] = (
    f"mypy-results {PREFIX_OPTION}PREFIX COMMAND...: shell.mk's prefix for this directory, "
    "then the mypy command to run, e.g. poetry run mypy src tests scripts"
)


def run_mypy_results(
    arguments: Sequence[str], *, working_directory: Path, environment: Mapping[str, str]
) -> int:
    """Run mypy under ``--output json``, persist its report and print findings.

    Args:
        arguments: ``--prefix=<prefix>``, followed by the mypy command.
        working_directory: Directory where the lint recipe runs.
        environment: Process environment naming ``CHECK_RESULTS_DIRECTORY``
            during ``make check``.

    Returns:
        mypy's exit status.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` when ``--prefix=`` or the command is
            missing; ``MAKETOOLS_CHECK_RESULTS_UNSET`` when
            ``CHECK_RESULTS_DIRECTORY`` is blank; ``MAKETOOLS_MYPY_OUTPUT``
            when mypy emits prose instead of JSON records.
    """
    option = arguments[0] if arguments else ""
    command = tuple(arguments[1:])
    if not option.startswith(PREFIX_OPTION) or not command:
        raise AppError(MaketoolsErrorCode.USAGE, USAGE)
    prefix = option.removeprefix(PREFIX_OPTION)
    results = optional_results_directory(environment)
    ran = _test_hooks.run_answering(
        (*command, *JSON_OUTPUT),
        cwd=working_directory,
        env=environment,
        timeout_seconds=FANOUT_WALL_SECONDS,
    )
    if ran["stderr"]:
        _test_hooks.write_error(ran["stderr"].rstrip("\n"))
    prose = prose_lines(ran["stdout"])
    if prose:
        _test_hooks.write_line(ran["stdout"].rstrip("\n"))
        number, line = prose[0]
        raise AppError(
            MaketoolsErrorCode.MYPY_OUTPUT,
            f"mypy exited {ran['returncode']} and its line {number} opens no record, so no report "
            f"was written: {line}",
        )
    report_name = f"{prefix}{MYPY_REPORT_SUFFIX}"
    records = decode_mypy_report(ran["stdout"], report_name)
    kept_note = "no results directory set"
    if results is not None:
        report = report_path(results, prefix, MYPY_REPORT_SUFFIX)
        report.write_text(ran["stdout"], encoding="utf-8")
        kept_note = f"kept in {report}"
    for record in records:
        _test_hooks.write_line(mypy_finding(record))
        if record["hint"] is not None:
            _test_hooks.write_line(f"{record['file']}:{record['line']}: note: {record['hint']}")
    errors = [record for record in records if record["severity"] in FAILING]
    files = len({record["file"] for record in errors})
    _test_hooks.write_line(
        f"mypy-results: {len(errors)} error(s) in {files} file(s), "
        f"{len(records)} record(s) ({kept_note}); mypy exited {ran['returncode']}"
    )
    return ran["returncode"]


def command_mypy_results(arguments: Sequence[str]) -> int:
    """``mypy-results --prefix=PREFIX COMMAND...`` CLI entry point.

    Args:
        arguments: Prefix option followed by mypy's command line.

    Returns:
        mypy's exit status.
    """
    return run_mypy_results(
        arguments,
        working_directory=Path.cwd(),
        environment=_test_hooks.environ(),
    )


__all__ = ["JSON_OUTPUT", "USAGE", "command_mypy_results", "run_mypy_results"]
