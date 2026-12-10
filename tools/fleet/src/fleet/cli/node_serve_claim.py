"""The claiming half of a serve, which a queue that did not answer costs a poll.

Split out of :mod:`fleet.cli.node_serve`, which runs it between fire
boundaries, when the queue's silence became something it must ride
(MCPs board task 8993c306).

WHY. A serve lists the queued jobs every poll and runs the collect and fill
passes, and every one of those asks the queue. Deploys recreate mcp-fleet,
which then refuses every call for a minute or two: on 2026-10-05 a refused
listing at 07:24:56Z ended all 7 serves, and a refusal at 11:54:58Z, met
again by a settle, ended diphtheria's, so row bde22e57 closed 105 s after
its check. A call nothing answered now raises ``QUEUE_UNANSWERED``
(:mod:`fleet.core.queue_transport`), and here it marks the serve as
RECOVERING instead: each poll after that runs the collect pass and then
the fill pass, the two a fresh start runs, until the queue answers both,
so what a refusal used to cost, the next start, now comes within a poll of
the queue answering. That includes a claim whose start report went
unanswered (:meth:`fleet.cli.node_launch.Launcher.take_unreported`), which
the collect pass adopts (:func:`fleet.cli.node_collect.reconcile_claim`).
Every other failure still raises, unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final

from platform_core.errors import AppError
from platform_core.logging import get_logger
from platform_core.mcp_client import McpCredentials

from fleet.cli.node_ready import Ready
from fleet.contracts.dispatch import DispatchJob
from fleet.core import capacity_width, queue_listing
from fleet.core.queue_transport import unanswered

_log = get_logger(__name__)

#: How many unchanged polls with matching queued work pass before a serve
#: re-runs its fill pass (MCPs board task f753b495): one 5-second poll gives
#: a 5-second ceiling when a node hold, owner reservation or served-host
#: deploy clears without an arrival or a settle.
RECHECK_POLLS: Final[int] = 1


def _never_recheck() -> bool:
    """Default recheck predicate for callers that track no fill readiness.

    Returns:
        Always False.
    """
    return False


def queued_jobs_here(credentials: McpCredentials, *, alias: str) -> tuple[DispatchJob, ...] | None:
    """The queued jobs a serve watches for: those naming this node or no node.

    Tags are not filtered here: a job whose tags this runner lacks starts one
    fill pass, whose claim the queue answers with nothing, and its id is then
    seen; :func:`needs_recheck` keeps such a job from re-triggering probes.

    Args:
        credentials: The queue's endpoint and headers.
        alias: This node's workspace name.

    Returns:
        Their rows, or None when the queue did not answer the listing
        (``QUEUE_UNANSWERED``, logged).

    Raises:
        AppError: Any other failure of the queue listing.
    """
    try:
        listed = queue_listing.queued_for(credentials, project=None)
    except AppError as refusal:
        if not unanswered(refusal):
            raise
        _log.info("%s: the queue did not answer its listing: %s", alias, refusal.message)
        return None
    return tuple(job for job in listed if job["requested_node"] in (None, alias))


def queued_here(credentials: McpCredentials, *, alias: str) -> frozenset[str] | None:
    """The queued job ids a serve watches for: those naming this node or no node.

    Args:
        credentials: The queue's endpoint and headers.
        alias: This node's workspace name.

    Returns:
        Their job ids, or None when the queue did not answer the listing
        (``QUEUE_UNANSWERED``, logged).

    Raises:
        AppError: Any other failure of the queue listing.
    """
    jobs = queued_jobs_here(credentials, alias=alias)
    if jobs is None:
        return None
    return frozenset(job["job_id"] for job in jobs)


def needs_recheck(last_ready: Ready | None, queued_jobs: Sequence[DispatchJob]) -> bool:
    """Whether waiting jobs could become claimable without an arrival or settle.

    Returns True when the last fill pass stopped before asking the queue
    (``last_ready is None``: transient room, owner reservation, lease,
    served-host deploy or reachability gate), or when a queued job names a
    project and tags this ready node fits (meaning a queue-side hold or
    capacity reservation withheld it). Returns False when every queued job
    requires a project or tag this ready node lacks, such as a GPU job on a
    CPU-only node.

    Args:
        last_ready: The last fill pass's ready state, or None when the gate
            closed or a served job was given back.
        queued_jobs: The latest listing's jobs targeting this node or none.

    Returns:
        Whether periodic rechecks should re-run the fill pass while queued.
    """
    if last_ready is None:
        return True
    return bool(
        capacity_width.claimable(queued_jobs, fits=last_ready["fits"], tags=last_ready["tags"])
    )


class QueueWatch:
    """The serve's queued-job listing and last-fill readiness for recheck checks."""

    def __init__(self, credentials: McpCredentials, *, alias: str) -> None:
        """Bind the queue credentials and node alias.

        Args:
            credentials: The queue's endpoint and headers.
            alias: This node's workspace name.
        """
        self._credentials = credentials
        self._alias = alias
        self._last_ready: Ready | None = None
        self._last_jobs: tuple[DispatchJob, ...] = ()

    def record_ready(self, ready: Ready | None) -> None:
        """Record the readiness outcome of the latest claim attempt.

        Args:
            ready: The node's ready state, or None when a transient gate closed.
        """
        self._last_ready = ready

    def queued(self) -> frozenset[str] | None:
        """List queued jobs for this node and keep their rows for recheck checks.

        Returns:
            Their job ids, or None when the queue did not answer.
        """
        jobs = queued_jobs_here(self._credentials, alias=self._alias)
        if jobs is None:
            return None
        self._last_jobs = jobs
        return frozenset(job["job_id"] for job in jobs)

    def jobs(self) -> tuple[DispatchJob, ...]:
        """The latest listing's queued jobs for this node, which size its fill's grants.

        Returns:
            The rows :meth:`queued` last kept; none before its first answer.
        """
        return self._last_jobs

    def recheck_needed(self) -> bool:
        """Whether the latest listing has work that a periodic fill could claim.

        Returns:
            As :func:`needs_recheck`.
        """
        return needs_recheck(self._last_ready, self._last_jobs)


def answered(step: Callable[[], None], *, alias: str, what: str) -> bool:
    """Run one of a serve's passes, saying whether the queue answered it.

    Args:
        step: The pass.
        alias: This node's workspace name, for the log.
        what: The pass's name, for the log.

    Returns:
        False when the queue did not answer it (``QUEUE_UNANSWERED``),
        which is logged.

    Raises:
        AppError: Any other failure of the pass. Not caught.
    """
    try:
        step()
    except AppError as refusal:
        if not unanswered(refusal):
            raise
        _log.info(
            "%s: the queue did not answer its %s pass; it runs again at the next poll: %s",
            alias,
            what,
            refusal.message,
        )
        return False
    return True


class Claiming:
    """What a serve claims between its fire boundaries, and how it recovers.

    Attributes:
        fills: How many fill passes it has run, one the queue left
            unanswered included.
        recovering: Whether a listing or a pass went unanswered and the
            queue has not answered both passes since.
    """

    fills: int
    recovering: bool

    def __init__(
        self,
        *,
        alias: str,
        collect: Callable[[], None],
        fill: Callable[[], None],
        queued: Callable[[], frozenset[str] | None],
        start_unreported: Callable[[], bool],
        closed: Callable[[], int],
        recheck_needed: Callable[[], bool] = _never_recheck,
        recheck_polls: int = RECHECK_POLLS,
    ) -> None:
        """Bind the serve's passes and questions; nothing is run.

        Args:
            alias: This node's workspace name, for the log.
            collect: The collect pass.
            fill: The fill pass.
            queued: The queued job ids, or None when the queue did not answer.
            start_unreported: Whether a launch's start report went
                unanswered since the last ask.
            closed: How many runs the watch has settled.
            recheck_needed: Whether waiting jobs could become claimable
                without an arrival or settle (MCPs board task f753b495).
            recheck_polls: Consecutive unchanged polls with ``recheck_needed``
                true before running a fill pass.
        """
        self._alias = alias
        self._collect = collect
        self._fill = fill
        self._queued = queued
        self._start_unreported = start_unreported
        self._closed = closed
        self._recheck_needed = recheck_needed
        self._recheck_polls = recheck_polls
        self._seen: frozenset[str] = frozenset()
        self._settled = closed()
        self._unclaimed_polls = 0
        self.fills = 0
        self.recovering = False

    @property
    def settled(self) -> int:
        """How many settles the claiming loop had accounted for at its last fill.

        Returns:
            The settled count recorded when the last fill pass began.
        """
        return self._settled

    def _run_fill(self) -> None:
        """Run the fill pass, resetting the unclaimed-poll counter."""
        self._unclaimed_polls = 0
        self._settled = self._closed()
        self.recovering = not answered(self._fill, alias=self._alias, what="fill")
        self.fills += 1

    def passes(self, *, fill: bool) -> None:
        """Run the collect pass, then the fill pass if asked and the first was answered.

        Args:
            fill: Whether to run the fill pass after the collect pass.

        Raises:
            AppError: Any failure of a pass but ``QUEUE_UNANSWERED``.
        """
        self.recovering = not answered(self._collect, alias=self._alias, what="collect")
        if self.recovering or not fill:
            return
        self._run_fill()

    def poll(self) -> None:
        """Recover, or fill when queued jobs change, a run settles, or a recheck is due.

        A job counts as arrived when a listing shows it and the last one did
        not, the first listing's every job included, so a job that waited
        through the opening fill pass, untaken for its tags or the node's
        room, costs one more fill pass at the first poll and none after
        unless ``recheck_needed`` says a transient gate withheld it.
        A disappearance also fills: cancelling a GPU job that was waiting
        for capacity must release its hold without another arrival or settle.
        When queued work remains unchanged and ``recheck_needed`` is true,
        every ``recheck_polls`` polls runs a fill pass so a released node
        hold, lifted owner reservation or finished served deploy claims
        within seconds instead of waiting for the next fire boundary
        (MCPs board task f753b495).

        Raises:
            AppError: Any failure of the listing or a pass but ``QUEUE_UNANSWERED``.
        """
        if self._start_unreported():
            self.recovering = True
        if self.recovering:
            self.passes(fill=True)
            return
        queued = self._queued()
        if queued is None:
            self.recovering = True
            return
        changed = queued != self._seen
        self._seen = queued
        if changed or self._closed() != self._settled:
            self._run_fill()
            return
        if queued and self._recheck_needed():
            self._unclaimed_polls += 1
            if self._unclaimed_polls >= self._recheck_polls:
                self._run_fill()
            return
        self._unclaimed_polls = 0


__all__ = [
    "RECHECK_POLLS",
    "Claiming",
    "QueueWatch",
    "answered",
    "needs_recheck",
    "queued_here",
    "queued_jobs_here",
]
