"""``check-budget``: one package's whole ``make check`` timed against five minutes.

The operator, 2026-10-04: "ideally make check should be like 5 min for
every repo" (MCPs board task 1b152218). Every package Makefile here spells
``check:`` as this command then the pass banner, with the check's old
prerequisites moved to ``_check-unbudgeted``, which this runs and times
whole: no lock serialises an API package's check, so there is no queue to
leave out of the count. The limit, the exit code and the words a reader
sees are :mod:`maketools.check_budget`, which is MCPs' rule lifted byte for
byte (:mod:`maketools.lift`), never a second copy of it.

A SPAN BOUNDED ON ITS OWN is not charged (:mod:`maketools.bounded_spans`):
each check names a fresh span file under the package's ``runs/`` in
``CORVIS_CHECK_SPANS``, the mutation step records its time there, and the
check subtracts it from the charge and holds it to its own bound.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, NamedTuple

from corvis_stdlib.check_budget import (
    BUDGET_SECONDS,
    OVER_BUDGET_EXIT_CODE,
    UNBUDGETED_TARGET,
    WHOLE_CHECK_SPLIT,
    verdict_lines,
)
from maketools import _test_hooks
from maketools.bounded_spans import (
    SPANS_ENVIRONMENT_KEY,
    bounded_exit_code,
    covered,
    read_spans,
    span_lines,
    spans_split,
)
from maketools.check_deadline import ArmTimerProtocol, CheckDeadline, cleanup_lines
from maketools.check_reports import write_summaries
from maketools.check_results import (
    RESULTS_ENVIRONMENT_KEY,
    open_results,
    results_assignment,
    results_directory,
)
from maketools.workspace import FANOUT_WALL_SECONDS
from process_stop.child_reaper import reaped_argv
from process_stop.process_tree_stop import TreeStop

#: The span file's name under the package's ``runs/``, before the check's token.
SPANS_PREFIX: Final[str] = ".check-spans-"


class DeadlineContext(NamedTuple):
    """Bind API's hooks to the shared runner's narrow effect contract."""

    now: Callable[[], datetime]
    arm_timer: ArmTimerProtocol
    become_subreaper: Callable[[], None]
    stop_descendants: Callable[[], TreeStop]


def run_check_budget(package_directory: Path, package: str) -> int:
    """Run and time the package's ``_check-unbudgeted``, then judge it.

    Args:
        package_directory: The package whose check runs, where make is.
        package: Its path from the repository root, as the verdict names it.

    Returns:
        The child make's exit code, or
        :data:`maketools.check_budget.OVER_BUDGET_EXIT_CODE` when it passed
        past the budget or a span passed its own bound.
    """
    resolved_package = package_directory.resolve()
    runs = resolved_package / "runs"
    runs.mkdir(exist_ok=True)
    results = results_directory(resolved_package)
    open_results(results)
    spans_file = runs / (SPANS_PREFIX + _test_hooks.token())
    environment = _test_hooks.environ()
    environment[SPANS_ENVIRONMENT_KEY] = str(spans_file)
    environment[RESULTS_ENVIRONMENT_KEY] = str(results)
    started = _test_hooks.now()
    deadline = CheckDeadline(
        BUDGET_SECONDS,
        package,
        seams=DeadlineContext(
            now=lambda: datetime.fromtimestamp(_test_hooks.now(), UTC),
            arm_timer=_test_hooks.arm_timer,
            become_subreaper=_test_hooks.become_subreaper,
            stop_descendants=_test_hooks.stop_descendants,
        ),
    )
    try:
        exit_code = _test_hooks.run_inheriting(
            reaped_argv(["make", UNBUDGETED_TARGET, results_assignment(results)]),
            cwd=package_directory,
            env=environment,
            new_session=False,
            timeout_seconds=FANOUT_WALL_SECONDS,
        )
        spans = read_spans(spans_file)
    finally:
        stop = deadline.settle()
        write_summaries(results)
        if spans_file.is_file():
            _test_hooks.remove_file(spans_file)
    whole = timedelta(seconds=_test_hooks.now() - started)
    charged = whole - covered(spans)
    for line in verdict_lines(package, charged, spans_split(WHOLE_CHECK_SPLIT, spans)):
        _test_hooks.write_line(line)
    for line in span_lines(package, spans):
        _test_hooks.write_line(line)
    for line in cleanup_lines(stop):
        _test_hooks.write_line(line)
    if stop.fired:
        return OVER_BUDGET_EXIT_CODE
    return bounded_exit_code(exit_code, charged, spans)


__all__ = ["run_check_budget"]
