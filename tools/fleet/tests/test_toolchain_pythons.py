"""Every Python a node must carry, judged by its name on PATH (MCPs board task 8a223bb7).

A node carries python, the 3.11 every project resolved its lock against, and
python3.14, which each project moves to by its own pyproject, until MCPs
board task 944039e6 leaves 3.14 alone. The readings are real: sedona's after
its switch carried both, and diphtheria's of 2026-09-23 predates 3.14. A
wrong minor is DERIVED from them, each case saying so.
"""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.toolchain import (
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
    PYTHON314_LINE,
    SEDONA_2026_12_08,
    UBUNTU_READY,
    WRONG_PYTHON,
    node,
)

#: DERIVED from :data:`SEDONA_2026_12_08`: python3.14 answering 3.13.9, as a
#: link left pointing at the minor before it would.
STALE_314 = SEDONA_2026_12_08.replace("Python 3.14.10", "Python 3.13.9")

#: Each required interpreter's name, the id of its parametrized case.
PYTHON_NAMES = [required["name"] for required in REQUIRED_PYTHONS]

#: The reason every NODE_PYTHON_MISMATCH ends with.
RESOLVING = (
    "each project resolves its lockfile against the minor version it declares, so a build "
    "here would fail resolving rather than testing"
)


class TestWhatIsRequired:
    def test_python_3_11_and_python3_14_each_by_their_name_on_path(self) -> None:
        assert [(required["name"], required["minor"]) for required in REQUIRED_PYTHONS] == [
            ("python", "3.11"),
            ("python3.14", "3.14"),
        ]


class TestWrongPythons:
    def test_sedona_after_its_switch_carries_both(self) -> None:
        reports = toolchain.read_reports(SEDONA_2026_12_08)

        assert wrong_pythons(reports) == ()
        assert python_is_right(reports)
        assert is_ready(reports)

    def test_diphtheria_before_3_14_lacks_python3_14_alone(self) -> None:
        reports = toolchain.read_reports(DIPHTHERIA_2026_09_23)

        assert wrong_pythons(reports) == (RequiredPython(name="python3.14", minor="3.14"),)
        assert not python_is_right(reports)
        assert not is_ready(reports)

    @pytest.mark.parametrize("required", REQUIRED_PYTHONS, ids=PYTHON_NAMES)
    def test_dropping_any_one_interpreter_names_exactly_it(self, required: RequiredPython) -> None:
        """DERIVED from :data:`SEDONA_2026_12_08`, one interpreter's line removed."""
        answer = "".join(
            line
            for line in SEDONA_2026_12_08.splitlines(keepends=True)
            if not line.startswith(f"{required['name']}=")
        )

        assert wrong_pythons(toolchain.read_reports(answer)) == (required,)

    @pytest.mark.parametrize("required", REQUIRED_PYTHONS, ids=PYTHON_NAMES)
    def test_an_interpreter_present_but_not_found_is_wrong(self, required: RequiredPython) -> None:
        """DERIVED from :data:`SEDONA_2026_12_08`: the line answering no."""
        answer = "".join(
            f"{required['name']}=no=\n" if line.startswith(f"{required['name']}=") else line
            for line in SEDONA_2026_12_08.splitlines(keepends=True)
        )

        assert wrong_pythons(toolchain.read_reports(answer)) == (required,)

    def test_a_minor_that_only_begins_with_the_digits_is_wrong(self) -> None:
        """DERIVED from :data:`SEDONA_2026_12_08`: 3.140 is not 3.14."""
        answer = SEDONA_2026_12_08.replace("Python 3.14.10", "Python 3.140.0")

        assert wrong_pythons(toolchain.read_reports(answer)) == (
            RequiredPython(name="python3.14", minor="3.14"),
        )

    def test_both_wrong_are_named_in_the_contract_s_order(self) -> None:
        """DERIVED: :data:`WRONG_PYTHON`'s 3.12.3 with python3.14 at 3.13.9."""
        answer = WRONG_PYTHON.replace("Python 3.14.10", "Python 3.13.9")

        assert wrong_pythons(toolchain.read_reports(answer)) == REQUIRED_PYTHONS


class TestTheGap:
    def test_a_probe_that_never_asked_for_python3_14_reads_as_unknown(self) -> None:
        """diphtheria's 2026-09-23 probe predates the python3.14 line: the
        interpreter is unreported, not reported absent, so it is a mismatch
        found unknown, as an unreported python is."""
        reports = toolchain.read_reports(DIPHTHERIA_2026_09_23)

        assert describe_gap("diphtheria", reports) == (
            "diphtheria: missing python3.14 3.14 (found unknown)"
        )
        gap = toolchain.readiness_gap("diphtheria", node("diphtheria"), reports)
        stated = ("", "") if gap is None else (gap.code.value, gap.message)
        assert stated == (
            FleetErrorCode.NODE_PYTHON_MISMATCH.value,
            f"diphtheria (diphtheria) reports python3.14 'unknown' where 3.14 is required; "
            f"{RESOLVING}",
        )

    def test_a_node_without_python3_14_is_told_to_install_it_by_hand(self) -> None:
        """DERIVED from :data:`UBUNTU_READY`: today's probe answering no on
        the Ubuntu node. No manager installs it: a NixOS node's switch or an
        Ubuntu node's provision does (scripts/host/lib/fleet-node.sh)."""
        reports = toolchain.read_reports(UBUNTU_READY.replace(PYTHON314_LINE, "python3.14=no=\n"))

        assert describe_gap("diphtheria", reports) == (
            "diphtheria: missing python3.14 (install by hand)"
        )
        gap = toolchain.readiness_gap("diphtheria", node("diphtheria"), reports)
        stated = ("", "") if gap is None else (gap.code.value, gap.message.split(" -- ")[0])
        assert stated == (
            FleetErrorCode.NODE_TOOL_MISSING.value,
            "diphtheria (diphtheria) cannot run a build: python3.14",
        )

    def test_a_stale_python3_14_is_named_with_what_it_found(self) -> None:
        reports = toolchain.read_reports(STALE_314)

        assert describe_gap("sedona", reports) == (
            "sedona: missing python3.14 3.14 (found Python 3.13.9)"
        )
        gap = toolchain.readiness_gap("sedona", node("sedona"), reports)
        stated = ("", "") if gap is None else (gap.code.value, gap.message)
        assert stated == (
            FleetErrorCode.NODE_PYTHON_MISMATCH.value,
            f"sedona (sedona) reports python3.14 'Python 3.13.9' where 3.14 is required; "
            f"{RESOLVING}",
        )

    def test_two_wrong_interpreters_are_one_mismatch_naming_both(self) -> None:
        answer = WRONG_PYTHON.replace("Python 3.14.10", "Python 3.13.9")
        gap = toolchain.readiness_gap("colossus", node("colossus"), toolchain.read_reports(answer))

        stated = ("", "") if gap is None else (gap.code.value, gap.message)
        assert stated == (
            FleetErrorCode.NODE_PYTHON_MISMATCH.value,
            "colossus (colossus) reports python 'Python 3.12.3' where 3.11 is required, "
            f"python3.14 'Python 3.13.9' where 3.14 is required; {RESOLVING}",
        )
