"""A required check held to its budget while it runs (MCPs board task 02d73619).

WHY. ``check-budget`` and ``check-lock`` charged a check only once it had
returned: Centipede's check at d4b046b (fleet job 0f94e837) ran 464 s
against the 300 s budget and was called over it only after it ended, and a
check that hangs is never called anything. The operator's rule of
2026-12-02 is that the whole required check finishes within five minutes.

WHAT. A :class:`CheckDeadline` is armed as the check's work starts, with the
budget it has left, on the ``arm_timer`` seam: a timer thread, the one clock
a runner can read while its own thread waits on a child. When it fires it
prints the check's failure at once (:func:`deadline_line`), so the receipt
is written when the budget is spent, never after it; then the
``stop_descendants`` seam stops every process the runner started
(:mod:`process_stop.process_tree_stop`), so the waiting thread's child
returns, and :meth:`CheckDeadline.settle` says what the stop came to and how
long it took, which the runner prints after the budget's verdict
(:func:`cleanup_lines`) and fails as over budget.

A SUBREAPER REAPS NOTHING ITSELF. Arming makes the runner the child
subreaper, so an orphan of the check is adopted by the runner, which waits
only for its own child: one that ends stays the runner's zombie, in the
process table, as fleet job e1af615e's session-audit cases found. So a
held check's runner starts each command reaped
(:mod:`process_stop.child_reaper`), which reaps every orphan of its own tree
as it ends, as init would.

ONE BUDGET. The limit is :data:`maketools.check_budget.BUDGET_SECONDS`, the
figure the verdict is charged against, and the deadline is the moment the
check has spent it, never earlier: a check that ends within the budget is
never stopped, so it keeps its own outcome, pass or fail. The stop's own
seconds come after the receipt and are named in their own line. They are
also inside the check's charged wall time, which ends when the stop does.

SETTLED ONCE. :meth:`CheckDeadline.settle` cancels the timer, then waits for
a firing already under way, under one lock, and a firing that starts after
it does nothing: the runner goes on to run git for its journal, which a
late firing must never stop.

AN EXPLICITLY REQUESTED MUTATION RUN IS NOT HELD TO IT: its time is a span
bounded on its own (:mod:`maketools.check_spans`), so ``check-lock`` arms no
deadline for one.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Final, NamedTuple, Protocol

from corvis_stdlib.check_budget import BUDGET_SECONDS
from process_stop.process_tree_stop import STOP_GRACE_SECONDS, TreeStop


class DeadlineStop(NamedTuple):
    """What a check's deadline came to.

    Attributes:
        fired: Whether the budget was spent with the check still running.
        tree: What stopping the check's processes came to.
        cleanup: How long the stop took, from the receipt to its end.
    """

    fired: bool
    tree: TreeStop
    cleanup: timedelta


#: What :meth:`CheckDeadline.settle` answers when the deadline never fired.
UNSTOPPED: Final[DeadlineStop] = DeadlineStop(
    fired=False, tree=TreeStop(stopped=0, survivors=()), cleanup=timedelta(0)
)


def deadline_line(package: str) -> str:
    """The receipt printed the moment the budget is spent with the check still running.

    Args:
        package: The package, as the budget's verdict names it.

    Returns:
        The line.
    """
    return (
        f"CHECK STOPPED AT ITS BUDGET: {package} was still running when its {BUDGET_SECONDS}s "
        "budget was spent, so it fails and every process it started is being stopped."
    )


class TimerHandle(Protocol):
    """A timer armed by :class:`ArmTimerProtocol`, cancellable until it fires."""

    def cancel(self) -> None:
        """Stop the timer; its action never runs if it has not already."""


class ArmTimerProtocol(Protocol):
    """Run an action once, on another thread, after a delay.

    The one clock a holding process can read while its own thread waits on
    a child: a hung deploy writes nothing, so only a timer in the process
    that holds the lock notices it (MCPs board task 1acbf53e).
    """

    def __call__(self, seconds: float, action: Callable[[], None]) -> TimerHandle:
        """Arm the timer and return its handle."""


class DeadlineEffects(Protocol):
    """The caller's clock, timer and process effects, without its hook registry."""

    def now(self) -> datetime:
        """Read the instant used to measure cleanup."""

    def arm_timer(self, seconds: float, action: Callable[[], None]) -> TimerHandle:
        """Arm one action and return its cancellable handle."""

    def become_subreaper(self) -> None:
        """Adopt orphaned descendants before starting the check."""

    def stop_descendants(self) -> TreeStop:
        """Stop this runner's descendants using the canonical process authority."""


class CheckDeadline:
    """The check's budget, armed as a timer that fails the check and stops what it started.

    Attributes:
        package: The package, as the receipt names it.
        lock: Held by a firing for its whole stop, and by :meth:`settle`.
        settled: Whether :meth:`settle` has run; a firing after it does nothing.
        stop: What the firing came to; :data:`UNSTOPPED` until it fires.
        timer: The armed timer.
    """

    def __init__(self, seconds: float, package: str, *, seams: DeadlineEffects) -> None:
        """Make this process the subreaper, then arm the timer.

        Args:
            seconds: The budget the check has left; one already spent fires
                at once.
            package: The package, as the receipt names it.
            seams: The caller's explicit timer, clock and process effects.
        """
        self.seams = seams
        seams.become_subreaper()
        self.package = package
        self.lock = threading.Lock()
        self.settled = False
        self.stop = UNSTOPPED
        self.timer = seams.arm_timer(max(seconds, 0.0), self.fire)

    def fire(self) -> None:
        """Print the receipt, then stop every process the check started, unless it has settled."""
        with self.lock:
            if self.settled:
                return
            seams = self.seams
            sys.stdout.write(deadline_line(self.package) + "\n")
            sys.stdout.flush()
            began = seams.now()
            tree = seams.stop_descendants()
            self.stop = DeadlineStop(fired=True, tree=tree, cleanup=seams.now() - began)

    def settle(self) -> DeadlineStop:
        """Cancel the timer, wait out a firing under way, and say what it came to.

        Returns:
            What the firing came to, or :data:`UNSTOPPED`.
        """
        self.timer.cancel()
        with self.lock:
            self.settled = True
            return self.stop


def cleanup_lines(stop: DeadlineStop) -> list[str]:
    """The stop's own account, printed after the budget's verdict.

    Args:
        stop: What :meth:`CheckDeadline.settle` answered.

    Returns:
        No line when the deadline never fired; else what was stopped and
        how long it took, and any process that outlived SIGKILL by pid.
    """
    if not stop.fired:
        return []
    lines = [
        f"  cleanup: {stop.tree.stopped} process(es) sent TERM, and KILL to any still alive "
        f"{STOP_GRACE_SECONDS:g}s later; the stop took {stop.cleanup.total_seconds():.1f}s "
        "after the budget."
    ]
    if stop.tree.survivors:
        pids = ", ".join(str(pid) for pid in stop.tree.survivors)
        lines.append(
            f"  {len(stop.tree.survivors)} outlived KILL and are still alive: pid(s) {pids}."
        )
    return lines


__all__: Final[list[str]] = [
    "UNSTOPPED",
    "ArmTimerProtocol",
    "CheckDeadline",
    "DeadlineEffects",
    "DeadlineStop",
    "TimerHandle",
    "cleanup_lines",
    "deadline_line",
]
