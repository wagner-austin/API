"""Reading structured reports in ``.check-results`` and writing summaries (MCPs board task dc4da9cc).

Implements the same JUnit XML, mypy JSON, ``failures.json`` and ``totals.json``
contracts as MCPs ``packages/maketools/src/maketools/check_reports.py`` using
``TypedDict``/``NamedTuple`` and ``platform_core.json_utils``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Final, NamedTuple, TypedDict

from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError
from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    dump_json_str,
    load_json_str,
    narrow_json_to_dict,
    require_int,
    require_str,
)

from maketools.check_results import (
    FAILURES_FILE_NAME,
    MYPY_REPORT_SUFFIX,
    PYTEST_REPORT_SUFFIX,
    TOTALS_FILE_NAME,
    reported_directory,
)


class Outcome(StrEnum):
    """What one JUnit test case came to."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class Case(NamedTuple):
    """One case a JUnit XML report recorded.

    Attributes:
        file: Its test file, relative to the repository root (or runner dir).
        name: The case as its runner names it.
        outcome: What it came to.
        message: The first line of its failure message, or ``""``.
    """

    file: str
    name: str
    outcome: Outcome
    message: str


class MypySeverity(StrEnum):
    """A mypy JSON record's severity: an error fails the run, a note explains one."""

    ERROR = "error"
    NOTE = "note"


class MypyRecord(TypedDict):
    """One finding, as mypy's ``--output json`` writes it."""

    file: str
    line: int
    column: int
    end_line: int
    end_column: int
    message: str
    hint: str | None
    code: str | None
    severity: MypySeverity


class CheckReports(NamedTuple):
    """What a check's results directory held.

    Attributes:
        names: Every non-empty report's file name, sorted.
        cases: Every case of every JUnit report, in name order.
        mypy: Every record of every mypy report, in name order.
        unwritten: Every JUnit report left at 0 bytes, sorted.
    """

    names: tuple[str, ...]
    cases: tuple[Case, ...]
    mypy: tuple[MypyRecord, ...]
    unwritten: tuple[str, ...]


class ReportTotals(TypedDict):
    """A suite's totals as its JUnit reports count them."""

    passed: int
    failed: int
    skipped: int


#: How many characters of a failure message are retained.
MESSAGE_LIMIT: Final[int] = 160

#: The keys a mypy JSON record holds, every one and no other.
MYPY_KEYS: Final[frozenset[str]] = frozenset(MypyRecord.__annotations__)

#: The severities that fail a mypy run.
FAILING: Final[frozenset[MypySeverity]] = frozenset({MypySeverity.ERROR})

#: What every mypy JSON record line opens with.
RECORD_OPENING: Final[str] = "{"


def under(project: str, path: str) -> str:
    """Resolve ``path`` relative to ``project`` from the repository root.

    Args:
        project: Directory relative to the repository root, or ``""``.
        path: Path relative to ``project``.

    Returns:
        Repository-relative POSIX path.
    """
    return path if project == "" else f"{project}/{path}"


def failed_cases(cases: Sequence[Case]) -> tuple[Case, ...]:
    """The cases whose outcome is :attr:`Outcome.FAILED`, in order.

    Args:
        cases: Cases reported by JUnit.

    Returns:
        Failing cases.
    """
    return tuple(case for case in cases if case.outcome in {Outcome.FAILED})


def _first_line(text: str) -> str:
    """The first non-blank line of a failure message, capped at :data:`MESSAGE_LIMIT`.

    Args:
        text: Failure message text.

    Returns:
        Trimmed first line, or ``""``.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped != "":
            return stripped[:MESSAGE_LIMIT]
    return ""


def _case_name(element: ElementTree.Element, file_attribute: bool) -> str:
    """A case's name, including pytest's class prefix when present.

    Args:
        element: A ``testcase`` element.
        file_attribute: Whether the element carries ``file``.

    Returns:
        Case name (``TestK::test_m`` or ``test_m``).
    """
    name = element.get("name", "")
    if not file_attribute:
        return name
    module = PurePosixPath(element.get("file", ""))
    dotted = ".".join((*module.parent.parts, module.stem))
    classname = element.get("classname", "")
    if classname.startswith(f"{dotted}."):
        return f"{classname[len(dotted) + 1 :].replace('.', '::')}::{name}"
    return name


def _outcome(element: ElementTree.Element) -> tuple[Outcome, str]:
    """What a ``testcase`` element came to, and its failure's first line.

    Args:
        element: A ``testcase`` element.

    Returns:
        Outcome and first failure line.
    """
    for tag in ("failure", "error"):
        child = element.find(tag)
        if child is not None:
            message = _first_line(child.get("message", "")) or _first_line(child.text or "")
            return Outcome.FAILED, message
    if element.find("skipped") is not None:
        return Outcome.SKIPPED, ""
    return Outcome.PASSED, ""


def junit_reported(report: bytes) -> tuple[Case, ...]:
    """Read every case out of a JUnit XML report.

    Args:
        report: Raw XML bytes.

    Returns:
        Cases in report order.

    Raises:
        xml.etree.ElementTree.ParseError: When ``report`` is not valid XML.
    """
    root = ElementTree.fromstring(report)
    cases: list[Case] = []
    for element in root.iter("testcase"):
        file_attribute = element.get("file") is not None
        raw = element.get("file", "") if file_attribute else element.get("classname", "")
        outcome, message = _outcome(element)
        cases.append(
            Case(
                file=raw,
                name=_case_name(element, file_attribute),
                outcome=outcome,
                message=message,
            )
        )
    return tuple(cases)


def _require_nullable_str(obj: JSONObject, key: str, context: str) -> str | None:
    """Extract a required string-or-null field from a JSON object.

    Args:
        obj: Decoded JSON object.
        key: Field name.
        context: Location for error messages.

    Returns:
        The string or None.

    Raises:
        JSONTypeError: When the value is neither string nor None.
    """
    value = obj[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise JSONTypeError(f"{context}.{key} must be a string or null, got {type(value).__name__}")
    return value


def decode_mypy_record(value: JSONValue, context: str) -> MypyRecord:
    """Narrow one decoded JSON value to a :class:`MypyRecord`.

    Args:
        value: Decoded JSON value.
        context: Location for error messages.

    Returns:
        Validated record.

    Raises:
        JSONTypeError: When keys, types or severity do not match mypy's shape.
    """
    fields = narrow_json_to_dict(value)
    if frozenset(fields) != MYPY_KEYS:
        raise JSONTypeError(f"{context} keys {sorted(fields)} do not match {sorted(MYPY_KEYS)}")
    severity = require_str(fields, "severity")
    if severity not in {member.value for member in MypySeverity}:
        raise JSONTypeError(f"{context}.severity must be error or note, got {severity!r}")
    return MypyRecord(
        file=require_str(fields, "file"),
        line=require_int(fields, "line"),
        column=require_int(fields, "column"),
        end_line=require_int(fields, "end_line"),
        end_column=require_int(fields, "end_column"),
        message=require_str(fields, "message"),
        hint=_require_nullable_str(fields, "hint", context),
        code=_require_nullable_str(fields, "code", context),
        severity=MypySeverity(severity),
    )


def encode_mypy_record(record: MypyRecord) -> str:
    """Serialize one :class:`MypyRecord` as a single JSON line.

    Args:
        record: The record to encode.

    Returns:
        JSON line without trailing newline.
    """
    payload: dict[str, JSONValue] = {
        "file": record["file"],
        "line": record["line"],
        "column": record["column"],
        "end_line": record["end_line"],
        "end_column": record["end_column"],
        "message": record["message"],
        "hint": record["hint"],
        "code": record["code"],
        "severity": record["severity"].value,
    }
    return dump_json_str(payload, compact=False)


def prose_lines(text: str) -> tuple[tuple[int, str], ...]:
    """Every non-blank line of mypy output that opens no JSON object.

    Args:
        text: Standard output or report contents.

    Returns:
        ``(line_number, line)`` pairs, 1-based.
    """
    return tuple(
        (number, line)
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip() and not line.startswith(RECORD_OPENING)
    )


def decode_mypy_report(text: str, name: str) -> tuple[MypyRecord, ...]:
    """Decode every JSON record line in a mypy report.

    Args:
        text: Report contents.
        name: Report filename for diagnostics.

    Returns:
        Decoded records in order.

    Raises:
        AppError: ``MAKETOOLS_CHECK_REPORT`` when a line opens no JSON object.
        InvalidJsonError: When a line is malformed JSON.
        JSONTypeError: When a record has an unexpected shape.
    """
    prose = prose_lines(text)
    if prose:
        number, line = prose[0]
        raise AppError(
            MaketoolsErrorCode.CHECK_REPORT, f"{name} line {number} opens no mypy record: {line}"
        )
    return tuple(
        decode_mypy_record(load_json_str(line), f"{name} line {number}")
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    )


def mypy_finding(record: MypyRecord) -> str:
    """Format one mypy record in mypy's human-readable diagnostic format.

    Args:
        record: The record.

    Returns:
        ``<file>:<line>:<col>: <severity>: <message>  [<code>]``.
    """
    code = "" if record["code"] is None else f"  [{record['code']}]"
    return (
        f"{record['file']}:{record['line']}:{record['column'] + 1}: "
        f"{record['severity'].value}: {record['message']}{code}"
    )


def kept_cases(report: bytes, name: str, project: str) -> tuple[Case, ...]:
    """Read a kept JUnit report and resolve every case file under ``project``.

    Args:
        report: XML bytes.
        name: Report filename for error messages.
        project: Directory relative to repository root.

    Returns:
        Cases with repository-relative file paths.

    Raises:
        AppError: ``MAKETOOLS_CHECK_REPORT`` when a case names an absolute path.
    """
    cases: list[Case] = []
    for case in junit_reported(report):
        if case.file.startswith("/"):
            raise AppError(
                MaketoolsErrorCode.CHECK_REPORT,
                f"{name} names {case.file} by an absolute path, which only the node that "
                "wrote it can resolve",
            )
        cases.append(Case(under(project, case.file), case.name, case.outcome, case.message))
    return tuple(cases)


def read_reports(directory: Path) -> CheckReports:
    """Read every pytest JUnit and mypy JSON report in ``directory``.

    Args:
        directory: The ``.check-results`` directory.

    Returns:
        Parsed reports, with 0-byte JUnit files listed in ``unwritten``.
    """
    names: list[str] = []
    cases: list[Case] = []
    records: list[MypyRecord] = []
    unwritten: list[str] = []
    for path in sorted(directory.iterdir()):
        if path.name.endswith(PYTEST_REPORT_SUFFIX):
            report = path.read_bytes()
            if not report:
                unwritten.append(path.name)
                continue
            project = reported_directory(path.name, PYTEST_REPORT_SUFFIX)
            cases.extend(kept_cases(report, path.name, project))
        elif path.name.endswith(MYPY_REPORT_SUFFIX):
            project = reported_directory(path.name, MYPY_REPORT_SUFFIX)
            records.extend(
                MypyRecord(
                    file=under(project, record["file"]),
                    line=record["line"],
                    column=record["column"],
                    end_line=record["end_line"],
                    end_column=record["end_column"],
                    message=record["message"],
                    hint=record["hint"],
                    code=record["code"],
                    severity=record["severity"],
                )
                for record in decode_mypy_report(path.read_text(encoding="utf-8"), path.name)
            )
        else:
            continue
        names.append(path.name)
    return CheckReports(
        names=tuple(names), cases=tuple(cases), mypy=tuple(records), unwritten=tuple(unwritten)
    )


def report_failure_names(reports: CheckReports) -> frozenset[str]:
    """Every failure name across JUnit and mypy reports.

    Args:
        reports: Parsed reports.

    Returns:
        Set of ``<file>::<case>`` and ``<file>:<line> [<code>]`` strings.
    """
    names = {f"{case.file}::{case.name}" for case in failed_cases(reports.cases)}
    names.update(
        f"{record['file']}:{record['line']} [{record['code'] or ''}]"
        for record in reports.mypy
        if record["severity"] in FAILING
    )
    return frozenset(names)


def report_totals(reports: CheckReports) -> ReportTotals | None:
    """Count passed, failed and skipped cases across JUnit reports.

    Args:
        reports: Parsed reports.

    Returns:
        Totals object, or None when any JUnit report is unwritten or none ran.
    """
    if reports.unwritten or not any(name.endswith(PYTEST_REPORT_SUFFIX) for name in reports.names):
        return None
    return ReportTotals(
        passed=sum(1 for case in reports.cases if case.outcome in {Outcome.PASSED}),
        failed=len(failed_cases(reports.cases)),
        skipped=sum(1 for case in reports.cases if case.outcome in {Outcome.SKIPPED}),
    )


def write_summaries(directory: Path) -> None:
    """Write ``failures.json`` and ``totals.json`` beside the raw reports.

    Args:
        directory: The ``.check-results`` directory after runners exit.
    """
    reports = read_reports(directory)
    if reports.unwritten or not reports.names:
        return
    names = sorted(report_failure_names(reports))
    (directory / FAILURES_FILE_NAME).write_text(dump_json_str(names) + "\n", encoding="utf-8")
    totals = report_totals(reports)
    if totals is not None:
        (directory / TOTALS_FILE_NAME).write_text(dump_json_str(totals) + "\n", encoding="utf-8")


__all__ = [
    "FAILING",
    "MESSAGE_LIMIT",
    "MYPY_KEYS",
    "RECORD_OPENING",
    "Case",
    "CheckReports",
    "MypyRecord",
    "MypySeverity",
    "Outcome",
    "ReportTotals",
    "decode_mypy_record",
    "decode_mypy_report",
    "encode_mypy_record",
    "failed_cases",
    "junit_reported",
    "kept_cases",
    "mypy_finding",
    "prose_lines",
    "read_reports",
    "report_failure_names",
    "report_totals",
    "under",
    "write_summaries",
]
