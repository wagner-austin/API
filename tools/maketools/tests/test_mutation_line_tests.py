"""Which tests a mutant runs, from the lines standing for its own (board task b9bf5690)."""

from __future__ import annotations

import pytest

from maketools.mutation.routing import line_tests
from maketools.mutation.sites import read_source_facts

SOURCE = "\n".join(
    [
        "class Box:",  # 1
        "    @property",  # 2
        "    def v(self) -> int:",  # 3
        "        return 1",  # 4
        "",
        "    def w(self) -> int:",  # 6
        "        return (2 +",  # 7
        "            3)",  # 8
        "",
    ]
)

RECORDED: dict[int, frozenset[str]] = {
    1: frozenset({"", "t.py::before|run"}),
    2: frozenset({"", "t.py::reimport|run"}),
    3: frozenset({""}),
    4: frozenset({"t.py::reader|run", "t.py::reader|setup"}),
    6: frozenset({""}),
    7: frozenset({"t.py::after|run"}),
}


def test_a_decorator_runs_the_tests_of_every_line_of_its_definition_and_no_other() -> None:
    facts = read_source_facts(SOURCE)
    assert line_tests(facts, 2, RECORDED) == ("t.py::reader", "t.py::reimport")


def test_a_definition_run_only_at_import_runs_the_whole_suite() -> None:
    facts = read_source_facts(SOURCE)
    recorded = {line: frozenset({""}) for line in (1, 2, 3, 6)}
    assert line_tests(facts, 2, recorded) == ()


def test_a_definition_coverage_never_recorded_runs_no_test() -> None:
    facts = read_source_facts(SOURCE)
    assert line_tests(facts, 2, {7: frozenset({"t.py::after|run"})}) is None


@pytest.mark.parametrize(
    ("line", "tests"),
    [(7, ("t.py::after",)), (8, ("t.py::after",)), (4, ("t.py::reader",)), (12, None)],
)
def test_any_other_line_runs_its_own_or_its_statements_tests(
    line: int, tests: tuple[str, ...] | None
) -> None:
    assert line_tests(read_source_facts(SOURCE), line, RECORDED) == tests


CONSTANTS = "\n".join(
    [
        "LIMIT = 3",  # 1
        "DOUBLE = LIMIT * 2",  # 2
        "NAMES = {",  # 3
        "    'a': 1,",  # 4
        "}",  # 5
        "LOW, HIGH = 1, 9",  # 6
        "UNREAD: int = 4",  # 7
        "BASE = 5",  # 8
        "",
        "",
        "def within(value: int) -> bool:",  # 11
        "    return (LOW <= value",  # 12
        "            <= HIGH)",  # 13
        "",
        "",
        "def doubled() -> int:",  # 16
        "    return DOUBLE",  # 17
        "",
        "",
        "def named(key: str) -> int:",  # 20
        "    return NAMES[key]",  # 21
        "",
        "",
        "def scaled(value: int = BASE) -> int:",  # 24
        "    return value",  # 25
        "",
        "",
        "LATE = 7",  # 28
        "",
        "",
        "def late() -> int:",  # 31
        "    return LATE",  # 32
        "",
    ]
)

CONSTANTS_RECORDED: dict[int, frozenset[str]] = {
    **dict.fromkeys((2, 3, 6, 7, 8, 11, 16, 20, 24, 28, 31), frozenset({""})),
    1: frozenset({"", "t.py::reimport|run"}),
    12: frozenset({"t.py::within|run"}),
    17: frozenset({"t.py::doubled|run", "t.py::doubled|setup"}),
    21: frozenset({"t.py::named|run"}),
    25: frozenset({"t.py::scaled|run"}),
    32: frozenset({"t.py::late|run"}),
}


@pytest.mark.parametrize(
    ("line", "tests"),
    [
        (1, ("t.py::doubled",)),
        (2, ("t.py::doubled",)),
        (4, ("t.py::named",)),
        (6, ("t.py::within",)),
        (28, ("t.py::late",)),
    ],
)
def test_a_module_constant_runs_the_tests_of_the_lines_that_read_it(
    line: int, tests: tuple[str, ...]
) -> None:
    facts = read_source_facts(CONSTANTS)
    assert line_tests(facts, line, CONSTANTS_RECORDED) == tests


@pytest.mark.parametrize("line", [7, 8])
def test_a_constant_no_line_reads_under_a_test_runs_the_whole_suite(line: int) -> None:
    facts = read_source_facts(CONSTANTS)
    assert line_tests(facts, line, CONSTANTS_RECORDED) == ()


def test_an_assignment_holds_its_own_lines_and_no_line_after_them() -> None:
    facts = read_source_facts(CONSTANTS)
    assert facts.readers[6] == frozenset({12, 13})
    assert not set(range(9, 26)) & set(facts.readers)
    assert line_tests(facts, 12, CONSTANTS_RECORDED) == ("t.py::within",)


def test_a_constant_of_a_module_coverage_never_recorded_runs_no_test() -> None:
    facts = read_source_facts(CONSTANTS)
    assert line_tests(facts, 1, {}) is None
