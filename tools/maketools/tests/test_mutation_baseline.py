"""Tests for :mod:`maketools.mutation.baseline` (board tasks 3b386c0d and 37ab1578).

Through :mod:`tests._mutation_world`, whose clock reads the times a test
lists. The suite's report is pytest's xunit1 JUnit output (``testcase`` with
``classname``, ``name``, ``file``, ``line`` and ``time``). Every cost here is
a sum of binary fractions, so each expected value is exact.
"""

from __future__ import annotations

import itertools
import xml.etree.ElementTree as ElementTree

import pytest
from platform_core.json_utils import JSONValue

from maketools.mutation.baseline import (
    Proofs,
    Share,
    node_file,
    ordered,
    read_costs,
    shares,
)
from maketools.mutation.context import MutationErrorCode, MutationStepError, Ran
from maketools.mutation.timing import TrialTimings

from ._mutation_world import RUN_ENVIRONMENT, World, failed, ok

PYTEST = (
    "/pkg/.venv/bin/python -W error::SyntaxWarning -m pytest -x -q -p no:cacheprovider"
    " -p maketools.mutation.testing_exception"
)


def _case(file: str | None, seconds: str | None, name: str = "t") -> str:
    """One xunit1 ``testcase`` element, as pytest writes it.

    Args:
        file: Its ``file``, or None to leave it out.
        seconds: Its ``time``, or None to leave it out.
        name: Its ``name``.

    Returns:
        The element's text.
    """
    attributes = f'classname="tests.x" name="{name}" line="3"'
    attributes += "" if file is None else f' file="{file}"'
    attributes += "" if seconds is None else f' time="{seconds}"'
    return f"<testcase {attributes} />"


def _report(*cases: str) -> str:
    """A JUnit report holding the cases.

    Args:
        cases: Each ``testcase`` element.

    Returns:
        The report's text.
    """
    body = "".join(cases)
    return (
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" '
        f'errors="0" failures="0" skipped="0" tests="{len(cases)}">{body}</testsuite>'
        "</testsuites>"
    )


def test_a_node_ids_file_is_what_precedes_its_first_separator() -> None:
    assert node_file("tests/a.py::Case::test[x::y]") == "tests/a.py"
    assert node_file("tests/a.py") == "tests/a.py"


def test_a_mutants_tests_are_shared_out_file_by_file_by_path() -> None:
    assert shares(("tests/b.py::x", "tests/a.py::y", "tests/a.py::z")) == [
        Share(file="tests/a.py", tests=("tests/a.py::y", "tests/a.py::z")),
        Share(file="tests/b.py", tests=("tests/b.py::x",)),
    ]
    assert shares(()) == []


def test_each_files_cost_is_the_sum_of_its_cases_times() -> None:
    report = _report(
        _case("tests/a.py", "0.5"), _case("tests/b.py", "2.0"), _case("tests/a.py", "1.25")
    )
    assert read_costs(report) == {"tests/a.py": 1.75, "tests/b.py": 2.0}
    assert read_costs(_report()) == {}


@pytest.mark.parametrize(("file", "seconds"), [(None, "0.5"), ("tests/a.py", None), (None, None)])
def test_a_case_naming_no_file_or_no_time_is_refused_naming_both(
    file: str | None, seconds: str | None
) -> None:
    with pytest.raises(MutationStepError) as raised:
        read_costs(_report(_case("tests/a.py", "1.0"), _case(file, seconds, "t[1]")))
    assert raised.value.code is MutationErrorCode.BASELINE_UNREPORTED
    assert str(raised.value) == (
        f"MUTATION_BASELINE_UNREPORTED: the suite's JUnit case 't[1]' names file {file!r} "
        f"and time {seconds!r}; the xunit1 family names both"
    )


def test_a_report_that_is_not_xml_is_refused_by_the_parser() -> None:
    with pytest.raises(ElementTree.ParseError):
        read_costs("<testsuites>")


TESTS = ("tests/a.py::1", "tests/a.py::2", "tests/b.py::1", "tests/c.py::1")


def test_a_mutants_files_run_one_share_each_the_cheapest_first_then_by_path() -> None:
    suite = {"tests/a.py": 2.0, "tests/b.py": 0.5, "tests/c.py": 0.5, "tests/d.py": 0.25}
    assert ordered(TESTS, suite) == [
        ("tests/b.py::1",),
        ("tests/c.py::1",),
        ("tests/a.py::1", "tests/a.py::2"),
    ]


@pytest.mark.parametrize("costs", list(itertools.permutations([0.25, 1.0, 4.0])))
def test_whatever_the_costs_each_file_runs_whole_in_cost_order(
    costs: tuple[float, float, float],
) -> None:
    by_file = {"tests/a.py": costs[0], "tests/b.py": costs[1], "tests/c.py": costs[2]}
    runs = ordered(TESTS, by_file)
    assert sorted(node for run in runs for node in run) == sorted(TESTS)
    files = [{node_file(node) for node in run} for run in runs]
    assert all(len(run_files) == 1 for run_files in files)
    run_costs = [by_file[next(iter(run_files))] for run_files in files]
    assert run_costs == sorted(by_file.values())


def test_a_whole_suite_mutant_runs_the_whole_suite_once_whatever_the_report_holds() -> None:
    assert ordered((), {}) == [()]


def test_a_file_the_suites_report_never_ran_is_refused_naming_each() -> None:
    with pytest.raises(MutationStepError) as raised:
        ordered(TESTS, {"tests/a.py": 1.0})
    assert raised.value.code is MutationErrorCode.BASELINE_UNREPORTED
    assert str(raised.value) == (
        "MUTATION_BASELINE_UNREPORTED: the suite's report names no case in tests/b.py, "
        "tests/c.py, whose tests coverage says ran a mutant's line, so nothing orders its files"
    )


def _proofs(ending: Ran, times: list[float]) -> tuple[World, Proofs[JSONValue], TrialTimings]:
    """Proofs over a world whose every pytest ends as told.

    Args:
        ending: How each unmutated run ends.
        times: What the clock reads, one value per call.

    Returns:
        The world, the proofs and the timings they record into.
    """
    world = World(lambda argv: ending, times)
    context = world.context()
    timings = TrialTimings(context.hooks.now)
    return world, Proofs(context, timings), timings


def test_a_share_is_proved_once_by_its_own_pytest_and_keeps_its_wall_time() -> None:
    world, proofs, timings = _proofs(ok(), [10.0, 10.5, 12.75, 13.0])
    share = ("tests/a.py::1", "tests/a.py::2")
    assert not proofs.proved(share)
    proofs.prove(share)
    assert proofs.proved(share)
    assert proofs.seconds(share) == 2.25
    assert not proofs.proved(())
    assert world.calls == [
        (["sh", "-c", f"exec {PYTEST} -n 0 tests/a.py::1 tests/a.py::2"], RUN_ENVIRONMENT)
    ]
    assert proofs.timings is timings
    assert timings.lines()[:2] == [
        "mutation timing: baseline selected runs=1 seconds=3.000",
        "mutation timing: baseline whole-suite runs=0 seconds=0.000",
    ]
    assert world.times == []


def test_the_whole_suite_is_proved_under_the_packages_own_workers() -> None:
    world, proofs, timings = _proofs(ok(), [0.0, 0.0, 60.5, 60.5])
    proofs.prove(())
    assert proofs.seconds(()) == 60.5
    assert world.argvs() == [["sh", "-c", f"exec {PYTEST}"]]
    assert timings.lines()[4] == "mutation timing: slow baseline whole-suite seconds=60.500 tests=0"


def test_a_run_never_proved_has_no_time() -> None:
    _, proofs, _ = _proofs(ok(), [])
    with pytest.raises(KeyError):
        proofs.seconds(("tests/a.py::1",))


@pytest.mark.parametrize(
    ("share", "named"),
    [((), "the whole suite"), (("tests/a.py::1", "tests/b.py::1"), "tests/a.py::1 tests/b.py::1")],
)
def test_a_run_failing_unmutated_is_refused_by_name_and_keeps_its_cost(
    share: tuple[str, ...], named: str
) -> None:
    _, proofs, timings = _proofs(failed(2, "E boom"), [0.0, 0.0, 0.5])
    with pytest.raises(MutationStepError) as raised:
        proofs.prove(share)
    assert raised.value.code is MutationErrorCode.BASELINE_FAILED
    assert str(raised.value) == (
        f"MUTATION_BASELINE_FAILED: {named} failed unmutated, exited 2: E boom"
    )
    assert not proofs.proved(share)
    assert sum(" runs=1 seconds=0.500" in line for line in timings.lines()[:2]) == 1
