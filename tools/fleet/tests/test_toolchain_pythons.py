"""Every Python a node must carry, judged by its name on PATH (MCPs board task 944039e6).

Since MCPs board task 944039e6 retired Python 3.11, every fleet node carries
Python 3.14 as ``python3`` alone. Real pre-retirement readings (sedona's
2026-12-08 dual-interpreter reading and diphtheria's 2026-09-23 3.11 reading)
are refused because ``python`` still answers 3.11; :data:`SEDONA_314_READY`
and :data:`UBUNTU_READY` are derived from them for Python 3.14 alone.
"""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.toolchain import (
    REQUIRED_PYTHON,
    REQUIRED_PYTHONS,
    RequiredPython,
    describe_gap,
    is_ready,
    python_is_right,
    wrong_pythons,
)
from fleet.core import toolchain
from tests._toolchain_fixtures import (
    DIPHTHERIA_2026_09_23,
    SEDONA_314_READY,
    SEDONA_2026_12_08,
    UBUNTU_READY,
    WRONG_PYTHON,
    node,
)

#: DERIVED from :data:`SEDONA_314_READY`: python answering 3.13.9.
STALE_313 = SEDONA_314_READY.replace("Python 3.14.10", "Python 3.13.9")

#: Each required interpreter's name, the id of its parametrized case.
PYTHON_NAMES = [required["name"] for required in REQUIRED_PYTHONS]

#: The reason every NODE_PYTHON_MISMATCH ends with.
RESOLVING = (
    "each project resolves its lockfile against the minor version it declares, so a build "
    "here would fail resolving rather than testing"
)


class TestWhatIsRequired:
    def test_python_3_14_alone_by_its_name_on_path(self) -> None:
        assert REQUIRED_PYTHON == "3.14"
        assert [(required["name"], required["minor"]) for required in REQUIRED_PYTHONS] == [
            ("python", "3.14"),
        ]


class TestWrongPythons:
    def test_sedona_after_retiring_3_11_passes(self) -> None:
        reports = toolchain.read_reports(SEDONA_314_READY)

        assert wrong_pythons(reports) == ()
        assert python_is_right(reports)
        assert is_ready(reports)

    def test_pre_retirement_3_11_readings_are_refused(self) -> None:
        for reading in (DIPHTHERIA_2026_09_23, SEDONA_2026_12_08):
            reports = toolchain.read_reports(reading)
            assert wrong_pythons(reports) == (RequiredPython(name="python", minor="3.14"),)
            assert not python_is_right(reports)
            assert not is_ready(reports)

    @pytest.mark.parametrize("required", REQUIRED_PYTHONS, ids=PYTHON_NAMES)
    def test_dropping_any_one_interpreter_names_exactly_it(self, required: RequiredPython) -> None:
        """DERIVED from :data:`SEDONA_314_READY`, the interpreter's line removed."""
        answer = "".join(
            line
            for line in SEDONA_314_READY.splitlines(keepends=True)
            if not line.startswith(f"{required['name']}=")
        )

        assert wrong_pythons(toolchain.read_reports(answer)) == (required,)

    @pytest.mark.parametrize("required", REQUIRED_PYTHONS, ids=PYTHON_NAMES)
    def test_an_interpreter_present_but_not_found_is_wrong(self, required: RequiredPython) -> None:
        """DERIVED from :data:`SEDONA_314_READY`: the line answering no."""
        answer = "".join(
            f"{required['name']}=no=\n" if line.startswith(f"{required['name']}=") else line
            for line in SEDONA_314_READY.splitlines(keepends=True)
        )

        assert wrong_pythons(toolchain.read_reports(answer)) == (required,)

    def test_a_minor_that_only_begins_with_the_digits_is_wrong(self) -> None:
        """DERIVED from :data:`SEDONA_314_READY`: 3.140 is not 3.14."""
        answer = SEDONA_314_READY.replace("Python 3.14.10", "Python 3.140.0")

        assert wrong_pythons(toolchain.read_reports(answer)) == (
            RequiredPython(name="python", minor="3.14"),
        )


class TestTheGap:
    def test_a_probe_with_no_python_line_reads_as_unknown(self) -> None:
        answer = "".join(
            line
            for line in UBUNTU_READY.splitlines(keepends=True)
            if not line.startswith("python=")
        )
        reports = toolchain.read_reports(answer)

        assert describe_gap("diphtheria", reports) == (
            "diphtheria: missing python 3.14 (found unknown)"
        )
        gap = toolchain.readiness_gap("diphtheria", node("diphtheria"), reports)
        stated = ("", "") if gap is None else (gap.code.value, gap.message)
        assert stated == (
            FleetErrorCode.NODE_PYTHON_MISMATCH.value,
            f"diphtheria (diphtheria) reports python 'unknown' where 3.14 is required; {RESOLVING}",
        )

    def test_a_node_without_python_is_told_to_install_it_by_hand(self) -> None:
        reports = toolchain.read_reports(
            UBUNTU_READY.replace("python=yes=Python 3.14.10\n", "python=no=\n")
        )

        assert describe_gap("diphtheria", reports) == (
            "diphtheria: missing python (install by hand)"
        )
        gap = toolchain.readiness_gap("diphtheria", node("diphtheria"), reports)
        stated = ("", "") if gap is None else (gap.code.value, gap.message.split(" -- ")[0])
        assert stated == (
            FleetErrorCode.NODE_TOOL_MISSING.value,
            "diphtheria (diphtheria) cannot run a build: python",
        )

    def test_a_stale_python_is_named_with_what_it_found(self) -> None:
        reports = toolchain.read_reports(STALE_313)

        assert describe_gap("sedona", reports) == (
            "sedona: missing python 3.14 (found Python 3.13.9)"
        )
        gap = toolchain.readiness_gap("sedona", node("sedona"), reports)
        stated = ("", "") if gap is None else (gap.code.value, gap.message)
        assert stated == (
            FleetErrorCode.NODE_PYTHON_MISMATCH.value,
            f"sedona (sedona) reports python 'Python 3.13.9' where 3.14 is required; {RESOLVING}",
        )

    def test_wrong_python_312_is_refused(self) -> None:
        reports = toolchain.read_reports(WRONG_PYTHON)

        assert describe_gap("colossus", reports) == (
            "colossus: missing python 3.14 (found Python 3.12.3)"
        )
        gap = toolchain.readiness_gap("colossus", node("colossus"), reports)
        stated = ("", "") if gap is None else (gap.code.value, gap.message)
        assert stated == (
            FleetErrorCode.NODE_PYTHON_MISMATCH.value,
            f"colossus (colossus) reports python 'Python 3.12.3' where 3.14 is required; "
            f"{RESOLVING}",
        )
