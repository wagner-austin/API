"""Tests for ``maketools.check_reports`` JUnit XML, mypy JSON and summary writers."""

from __future__ import annotations

from pathlib import Path

import pytest
from platform_core.errors import AppError
from platform_core.json_utils import JSONTypeError, JSONValue, load_json_str

from maketools.check_reports import (
    Case,
    MypyRecord,
    MypySeverity,
    Outcome,
    decode_mypy_record,
    decode_mypy_report,
    encode_mypy_record,
    junit_reported,
    kept_cases,
    mypy_finding,
    prose_lines,
    read_reports,
    report_failure_names,
    report_totals,
    under,
    write_summaries,
)
from maketools.check_results import FAILURES_FILE_NAME, TOTALS_FILE_NAME

SAMPLE_JUNIT = (
    b'<?xml version="1.0" encoding="utf-8"?>'
    b'<testsuites><testsuite name="pytest" tests="5">'
    b'<testcase classname="tests.test_a" file="tests/test_a.py" name="test_pass"/>'
    b'<testcase classname="tests.test_a.TestBox" file="tests/test_a.py" name="test_fail">'
    b'<failure message="boom line 1&#10;line 2">body</failure></testcase>'
    b'<testcase classname="tests.test_a" file="tests/test_a.py" name="test_err">'
    b"<error>\n  error body line\n</error></testcase>"
    b'<testcase classname="tests.test_a" file="tests/test_a.py" name="test_skip">'
    b"<skipped/></testcase>"
    b'<testcase classname="tests/test_b.py" name="test_no_file">'
    b'<failure message="   ">   </failure></testcase>'
    b"</testsuite></testsuites>"
)


def _record(
    *, severity: MypySeverity = MypySeverity.ERROR, code: str | None = "arg-type"
) -> MypyRecord:
    return MypyRecord(
        file="src/mod.py",
        line=10,
        column=4,
        end_line=10,
        end_column=12,
        message="Incompatible type",
        hint="Check return type",
        code=code,
        severity=severity,
    )


def test_under_joins_or_keeps_root() -> None:
    assert under("", "tests/test_a.py") == "tests/test_a.py"
    assert under("tools/fleet", "tests/test_a.py") == "tools/fleet/tests/test_a.py"


def test_junit_reported_reads_all_outcomes_and_class_names() -> None:
    cases = junit_reported(SAMPLE_JUNIT)
    assert cases == (
        Case("tests/test_a.py", "test_pass", Outcome.PASSED, ""),
        Case("tests/test_a.py", "TestBox::test_fail", Outcome.FAILED, "boom line 1"),
        Case("tests/test_a.py", "test_err", Outcome.FAILED, "error body line"),
        Case("tests/test_a.py", "test_skip", Outcome.SKIPPED, ""),
        Case("tests/test_b.py", "test_no_file", Outcome.FAILED, ""),
    )


def test_kept_cases_refuses_absolute_paths() -> None:
    xml = b'<testsuite><testcase file="/abs/test_x.py" name="test_bad"/></testsuite>'
    with pytest.raises(AppError, match="absolute path"):
        kept_cases(xml, "tools+fleet.pytest.junit.xml", "tools/fleet")


def test_mypy_record_encode_decode_round_trip_and_formatting() -> None:
    rec = _record()
    encoded = encode_mypy_record(rec)
    assert decode_mypy_record(load_json_str(encoded), "r.mypy.json line 1") == rec
    assert mypy_finding(rec) == "src/mod.py:10:5: error: Incompatible type  [arg-type]"
    no_code = _record(severity=MypySeverity.NOTE, code=None)
    assert mypy_finding(no_code) == "src/mod.py:10:5: note: Incompatible type"


@pytest.mark.parametrize(
    ("bad", "pattern"),
    [
        ({"file": "a.py"}, "keys"),
        (
            {
                "file": "a.py",
                "line": 1,
                "column": 0,
                "end_line": 1,
                "end_column": 2,
                "message": "m",
                "hint": None,
                "code": None,
                "severity": "warn",
            },
            "severity must be error or note",
        ),
        (
            {
                "file": "a.py",
                "line": 1,
                "column": 0,
                "end_line": 1,
                "end_column": 2,
                "message": "m",
                "hint": 123,
                "code": None,
                "severity": "error",
            },
            "must be a string or null",
        ),
    ],
)
def test_decode_mypy_record_refuses_malformed_shapes(bad: JSONValue, pattern: str) -> None:
    with pytest.raises(JSONTypeError, match=pattern):
        decode_mypy_record(bad, "ctx")


def test_decode_mypy_report_handles_empty_valid_and_prose() -> None:
    assert decode_mypy_report("\n  \n", "a.mypy.json") == ()
    rec = _record()
    assert decode_mypy_report(encode_mypy_record(rec) + "\n", "a.mypy.json") == (rec,)
    assert prose_lines("Found 1 error\n") == ((1, "Found 1 error"),)
    with pytest.raises(AppError, match="opens no mypy record"):
        decode_mypy_report("Found 1 error\n", "a.mypy.json")


def test_read_reports_and_write_summaries_full_and_edge_cases(tmp_path: Path) -> None:
    (tmp_path / "tools+fleet.pytest.junit.xml").write_bytes(SAMPLE_JUNIT)
    rec_err = _record(severity=MypySeverity.ERROR, code="assignment")
    rec_note = _record(severity=MypySeverity.NOTE, code=None)
    (tmp_path / "tools+fleet.mypy.json").write_text(
        encode_mypy_record(rec_err) + "\n" + encode_mypy_record(rec_note) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "ignored.txt").write_text("x", encoding="utf-8")

    reports = read_reports(tmp_path)
    assert reports.names == ("tools+fleet.mypy.json", "tools+fleet.pytest.junit.xml")
    assert reports.unwritten == ()
    assert report_failure_names(reports) == frozenset(
        {
            "tools/fleet/tests/test_a.py::TestBox::test_fail",
            "tools/fleet/tests/test_a.py::test_err",
            "tools/fleet/tests/test_b.py::test_no_file",
            "tools/fleet/src/mod.py:10 [assignment]",
        }
    )
    assert report_totals(reports) == {"passed": 1, "failed": 3, "skipped": 1}

    write_summaries(tmp_path)
    assert load_json_str((tmp_path / FAILURES_FILE_NAME).read_text(encoding="utf-8")) == sorted(
        report_failure_names(reports)
    )
    assert load_json_str((tmp_path / TOTALS_FILE_NAME).read_text(encoding="utf-8")) == {
        "passed": 1,
        "failed": 3,
        "skipped": 1,
    }


def test_write_summaries_skips_empty_or_unwritten_and_handles_mypy_only(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    write_summaries(empty_dir)
    assert not (empty_dir / FAILURES_FILE_NAME).exists()

    unwritten_dir = tmp_path / "unwritten"
    unwritten_dir.mkdir()
    (unwritten_dir / "tools+fleet.pytest.junit.xml").write_bytes(b"")
    reports = read_reports(unwritten_dir)
    assert reports.unwritten == ("tools+fleet.pytest.junit.xml",)
    assert report_totals(reports) is None
    write_summaries(unwritten_dir)
    assert not (unwritten_dir / FAILURES_FILE_NAME).exists()

    mypy_only = tmp_path / "mypy-only"
    mypy_only.mkdir()
    (mypy_only / "tools+fleet.mypy.json").write_text("\n", encoding="utf-8")
    write_summaries(mypy_only)
    assert load_json_str((mypy_only / FAILURES_FILE_NAME).read_text(encoding="utf-8")) == []
    assert not (mypy_only / TOTALS_FILE_NAME).exists()
