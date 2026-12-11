"""Which tests run a mutant, from the suite's per-test coverage (board tasks fec5851c, b9bf5690).

Those the suite's coverage contexts name for its line: the suite runs with
``--cov-context=test``, so its coverage data records which test ran every
line, and a mutant runs only those, the cheapest file's first (0.63 s a
mutant measured on sedona, where the whole suite takes 50 s). A decorator's
line runs only at import, but what it makes is used by the tests coverage
records on the definition it decorates, so its mutant runs those
(:func:`line_tests`, board task b9bf5690): coax-drone's 15 decorator mutants
each ran its 1320 s suite before (fleet job afb54e6a). A module constant's
line also runs only at import, and what a mutant of it changes is seen where
its module reads it, so its mutant runs the tests coverage recorded on those
lines (board task 37ab1578): coax-drone's change of fleet job 0152cbf3 sent
46 mutants of lines run only at import to its whole suite, whose unmutated
run alone took from 17:49 to 19:34. Any other line run only at import (a
default, a constant no line of its module reads under a test), or a
definition no test ran, was run by no test in particular, so its mutant runs
the whole suite, as StrykerJS runs every test for a static mutant. A line no
test runs is a surviving mutant without a run.
"""

from __future__ import annotations

from collections.abc import Mapping

from .context import JsonT, MutationErrorCode, StepContext, run_or_refuse
from .sites import SourceFacts, coverage_line


def read_contexts(
    context: StepContext[JsonT], files: list[str]
) -> dict[str, dict[int, frozenset[str]]]:
    """Which tests the suite ran each line of the changed files in.

    Args:
        context: The run.
        files: The changed files.

    Returns:
        Each file coverage measured, to each line it recorded, to the
        contexts it ran in: ``<test node id>|<phase>``, or empty for a line
        run outside any test.

    Raises:
        MutationStepError: ``MUTATION_COVERAGE_UNAVAILABLE`` when coverage
            has no data to report: the suite did not run with coverage here.
    """
    report = context.run_dir / "coverage.json"
    argv = [context.python, "-m", "coverage", "json", "--show-contexts"]
    argv += [f"--include={','.join(files)}", "-o", str(report)]
    run_or_refuse(context, argv, context.environment, MutationErrorCode.COVERAGE_UNAVAILABLE)
    codec = context.codec
    document = codec.mapping(codec.loads(context.hooks.read_text(report)), "coverage report")
    measured = codec.mapping(document["files"], "files")
    contexts: dict[str, dict[int, frozenset[str]]] = {}
    for path, entry in measured.items():
        lines = codec.mapping(codec.mapping(entry, path)["contexts"], f"{path} contexts")
        contexts[path] = {
            int(line): frozenset(
                codec.text(name, f"{path}:{line} context")
                for name in codec.sequence(names, f"{path}:{line}")
            )
            for line, names in lines.items()
        }
    return contexts


def node_id(context: str) -> str:
    """The pytest node id a coverage context names.

    A context is ``<test id>|<phase>``. Under pytest-xdist's ``loadgroup``
    distribution a test marked ``xdist_group(name=...)`` carries
    ``@<name>`` after its id, which pytest cannot select by: fleet job
    0ab3cfd3 (board task 52017b1e) refused its baseline with ``not found``
    for ``tests/test_fleet_proof_routing.py::...@fleet-lock``. The suffix
    is dropped only after the id's last parameter bracket and test name, so
    an ``@`` inside a parametrize id is kept.

    Args:
        context: One context name.

    Returns:
        The node id pytest selects the test by.
    """
    test = context.rsplit("|", 1)[0]
    head, at, group = test.rpartition("@")
    return head if at and not any(mark in group for mark in ("]", ":", "/")) else test


def selection(contexts: frozenset[str] | None) -> tuple[str, ...] | None:
    """The tests a mutant runs, from its line's coverage contexts.

    Args:
        contexts: The contexts coverage recorded for the line, or None when
            it recorded none.

    Returns:
        None when no test runs the line; the empty tuple for a line run
        only outside a test, which the whole suite runs; else the node ids
        of the tests that ran it (:func:`node_id`), sorted.
    """
    if contexts is None:
        return None
    return tuple(sorted({node_id(name) for name in contexts if name}))


def line_tests(
    facts: SourceFacts, line: int, recorded: Mapping[int, frozenset[str]]
) -> tuple[str, ...] | None:
    """The tests a mutant on one line runs, from the coverage of the lines standing for it.

    A decorator's line stands for every line of the definition it decorates
    (:attr:`~.sites.SourceFacts.definitions`, board task b9bf5690): the
    tests that ran any of them are those that use what the decorator made.
    A module-level assignment's line, once its module ran, stands for the
    lines of the module that read what it binds
    (:attr:`~.sites.SourceFacts.readers`, board task 37ab1578), each read
    under the line :func:`~.sites.coverage_line` names for it. Any other
    line stands for the line :func:`~.sites.coverage_line` names.

    Args:
        facts: The mutant's file's facts.
        line: The mutant's line.
        recorded: Each line coverage recorded in that file, to its contexts.

    Returns:
        As :func:`selection` gives for the contexts of those lines: None when
        coverage recorded none of them, the empty tuple when they ran only
        outside a test, else the tests that ran them.
    """
    span = facts.definitions.get(line)
    known = frozenset(recorded)
    if span is not None:
        first, last = span
        ran = [names for number, names in recorded.items() if first <= number <= last]
        return selection(frozenset[str]().union(*ran)) if ran else None
    own = selection(recorded.get(coverage_line(facts, line, known)))
    readers = facts.readers.get(line)
    if own is None or readers is None:
        return own
    read = {coverage_line(facts, reader, known) for reader in readers}
    return selection(frozenset[str]().union(*(recorded[number] for number in read & known)))


__all__ = ["line_tests", "node_id", "read_contexts", "selection"]
