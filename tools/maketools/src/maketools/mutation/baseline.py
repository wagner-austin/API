"""Each unmutated run a mutant's trial needs, made when first needed (tasks 3b386c0d, 37ab1578).

WHY NOT ONE PER SET (board task 3b386c0d). The step used to run each
distinct set of tests unmutated before its first mutant, and session-audit's
sets each held a real-board module whose fixture takes 12 to 17 s: fleet job
48638505 spent 378 s of its 900 s bound on 28 such baselines and 98 s on the
whole suite's, and ran 100 of its 335 mutants. Sets differ mostly in which
cheap tests they hold beside the same slow modules.

WHAT IS PROVED, PER FILE. A mutant runs its tests file by file, one pytest
process for each file's share of them (:func:`ordered`), so what must pass
unmutated is each share as it is run: a share of a module may lean on a test
it leaves out (session-audit's real-board modules share one board through a
module fixture), so each distinct share is run once, as it is, before any
mutant runs it. A whole-suite mutant's proof is the whole suite, once, under
the package's own workers.

WHEN (board task 37ab1578). A share is proved when a trial first reaches it,
not before the first trial. coax-drone's fleet job 0152cbf3 proved its whole
suite and then began eight rounds of every share before any mutant ran, a
module whose fixture builds the drawing (717 s) among them, and its 3600 s
bound passed with no trial run, though a cheaper file covered every line
those shares did. A mutant's files run cheapest first and the first that
fails kills it, so a slow file is proved and run only for a mutant every
cheaper file left alive, a share no trial reaches is never run, and once the
bound has passed none is (:mod:`.step`).

WHAT ORDERS A MUTANT'S FILES. The package's suite has just passed, writing
pytest's JUnit report in the xunit1 family
(:attr:`~.context.StepContext.suite_report`), whose every ``testcase`` names
its ``file`` and its ``time``: setup, call and teardown, pytest's default
``junit_duration_report``. A file's cost is the sum over all its cases, not
over a share's: a module fixture's setup is charged to whichever case first
ran it in each worker, which a share may leave out while still paying for it.

WHAT A RUN MAY TAKE. A share's proof is timed on the hooks' clock, its
process's start included, and a mutant's run of that share times out at
three times that plus 30 s (:func:`~.trials.mutant_timeout`).
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from collections.abc import Mapping
from typing import NamedTuple

from .context import JsonT, MutationErrorCode, MutationStepError, StepContext, tail
from .timing import Phase, Scope, TrialTimings
from .trials import pytest_script, run_environment


class Share(NamedTuple):
    """A file and the tests of it one mutant runs, in one pytest process.

    Attributes:
        file: The test file, as node ids spell it.
        tests: Its node ids the mutant runs, sorted.
    """

    file: str
    tests: tuple[str, ...]


def node_file(node: str) -> str:
    """The file a pytest node id names.

    Args:
        node: A node id, ``<file>::<test>``.

    Returns:
        The file, relative to the package as the node id spells it.
    """
    return node.partition("::")[0]


def shares(tests: tuple[str, ...]) -> list[Share]:
    """A mutant's tests, file by file.

    Args:
        tests: Node ids, sorted.

    Returns:
        Each file once, by path, with its tests in the order given.
    """
    by_file: dict[str, list[str]] = {}
    for node in tests:
        by_file.setdefault(node_file(node), []).append(node)
    return [Share(file=file, tests=tuple(by_file[file])) for file in sorted(by_file)]


def read_costs(report: str) -> dict[str, float]:
    """Each test file's summed case time, from an xunit1 JUnit report.

    Args:
        report: The report's text.

    Returns:
        Each file a case names to the sum of its cases' times.

    Raises:
        MutationStepError: ``MUTATION_BASELINE_UNREPORTED`` for a case that
            names no file or no time.
        xml.etree.ElementTree.ParseError: When the report is not XML; pytest
            wrote it, so a broken one orders nothing.
    """
    costs: dict[str, float] = {}
    for case in ElementTree.fromstring(report).iter("testcase"):
        file, seconds = case.get("file"), case.get("time")
        if file is None or seconds is None:
            raise MutationStepError(
                MutationErrorCode.BASELINE_UNREPORTED,
                f"the suite's JUnit case {case.get('name')!r} names file {file!r} and time "
                f"{seconds!r}; the xunit1 family names both",
            )
        costs[file] = costs.get(file, 0.0) + float(seconds)
    return costs


def ordered(tests: tuple[str, ...], suite: Mapping[str, float]) -> list[tuple[str, ...]]:
    """The runs a mutant's trial makes, in order: each file's share, the cheapest file's first.

    Args:
        tests: The node ids of the tests that ran its line, sorted, or empty
            for the whole suite.
        suite: Each test file's cost in the suite's report (:func:`read_costs`).

    Returns:
        Each share's node ids, by its file's cost and then by path; for the
        whole suite, one run of no node ids.

    Raises:
        MutationStepError: ``MUTATION_BASELINE_UNREPORTED`` for a file the
            suite's report names no case in.
    """
    if not tests:
        return [()]
    split = shares(tests)
    unreported = [share.file for share in split if share.file not in suite]
    if unreported:
        raise MutationStepError(
            MutationErrorCode.BASELINE_UNREPORTED,
            f"the suite's report names no case in {', '.join(unreported)}, whose tests coverage "
            "says ran a mutant's line, so nothing orders its files",
        )
    ranked = sorted((suite[share.file], share.file, share.tests) for share in split)
    return [nodes for _, _, nodes in ranked]


def _must_pass(context: StepContext[JsonT], tests: tuple[str, ...]) -> None:
    """Run one share, or the whole suite, unmutated; it must pass.

    Args:
        context: The run.
        tests: Its node ids, or empty for the whole suite.

    Raises:
        MutationStepError: ``MUTATION_BASELINE_FAILED`` when it fails
            unmutated, since every mutant it runs would then read as killed.
    """
    script = pytest_script(context, tests)
    ran = context.hooks.run(["sh", "-c", script], run_environment(context), context.package_dir)
    if ran.exit_code:
        named = " ".join(tests) or "the whole suite"
        raise MutationStepError(
            MutationErrorCode.BASELINE_FAILED, f"{named} failed unmutated, {tail(ran)}"
        )


class Proofs[JsonT]:
    """The unmutated runs one worker's trials have needed so far, and what each took.

    EACH WORKER PROVES ITS OWN (:mod:`.workers`, board task 134dcc2c). A
    worker's copy of the package holds ``HEAD``'s tracked files and none of
    the untracked ones the checkout may hold, so a share that passes in one
    copy is not thereby proved in another, and a share failing in a copy
    for a missing file would read every mutant it ran there as killed.
    coax-drone's fleet job 60c214cf spent 157 s on its 50 proofs and 3430 s
    on its 1078 trials, so a proof repeated in each copy that reaches it
    costs little beside the trials it guards.

    Attributes:
        timings: Where each proof's cost is recorded, and each trial's beside
            it, one record for every worker.
    """

    def __init__(self, context: StepContext[JsonT], timings: TrialTimings) -> None:
        """Start a worker that has proved nothing.

        Args:
            context: The worker, in its copy of the package.
            timings: Where each proof's cost is recorded.
        """
        self._context = context
        self.timings = timings
        self._seconds: dict[tuple[str, ...], float] = {}

    def proved(self, tests: tuple[str, ...]) -> bool:
        """Whether a share, or the whole suite, has passed unmutated.

        Args:
            tests: Its node ids, or empty for the whole suite.

        Returns:
            True once :meth:`prove` has run it.
        """
        return tests in self._seconds

    def prove(self, tests: tuple[str, ...]) -> None:
        """Run a share, or the whole suite, unmutated, and keep what it took.

        Args:
            tests: Its node ids, or empty for the whole suite.

        Raises:
            MutationStepError: ``MUTATION_BASELINE_FAILED`` when it fails.
        """
        scope = Scope.SELECTED if tests else Scope.WHOLE_SUITE
        clock = self._context.hooks.now
        with self.timings.measure(Phase.BASELINE, scope, f"tests={len(tests)}"):
            started = clock()
            _must_pass(self._context, tests)
            self._seconds[tests] = clock() - started

    def seconds(self, tests: tuple[str, ...]) -> float:
        """What a proved share, or the whole suite, took unmutated.

        Args:
            tests: Its node ids, or empty for the whole suite.

        Returns:
            Its wall time on the hooks' clock.

        Raises:
            KeyError: For one :meth:`prove` has not run; a trial proves each
                run before it makes it.
        """
        return self._seconds[tests]


__all__ = ["Proofs", "Share", "node_file", "ordered", "read_costs", "shares"]
