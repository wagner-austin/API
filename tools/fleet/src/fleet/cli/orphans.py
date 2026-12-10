"""Give back each held job whose run is gone, before the claim (MCPs board task 05dd6588).

WHY. A fleet-agent tick runs the job it claims to its close, and the MCPs
hub runner binds every tick's unit to its own, so a restart of the runner
ends the run, by design (:mod:`fleet.core.tick_run`). Nothing gave the job
back. On diphtheria on 2026-10-21 the runner's ship restarted it at
01:09:58Z, 22 s into job e2f2a964's netboot arm: no arm file was written,
the row read running under a lease to 02:09:36Z, nothing reached the task's
thread, and every later tick of fleet-netboot-diphtheria logged an empty
lane. The hub runner's journal recorded 11 such ships between 2026-10-19
19:13 and 2026-10-20 18:10 local, about one every two hours, each ending
whatever every lane had in flight.

WHAT. The runner that knows its run is gone is the claimant: each tick
first lists the jobs the queue holds under its own label and asks this
machine's user manager about the unit each one's run id names. A unit that
reads stopped with no control group is a run that ended without closing its
job, so the job is reported lost, which requeues it the first time and fails
it the second (:mod:`fleet.core.queue_lost`); the claim that follows in the
same tick takes it back. A run still live is another tick of this label
working, and a running job whose run id names no unit (started before runs
were named by unit) or a unit on another machine cannot be proven gone from
here, so each is left to its lease.

A CLAIM WHOSE ANSWER WAS LOST IS GIVEN BACK TOO (MCPs board task f2913f6a).
A tick's claim call can outlive its 20 s queue deadline while fleet-mcp
stalls; the tick exits ``QUEUE_UNANSWERED`` and the server then commits the
claim, so the job sits ``claimed`` under this label with no run behind it.
Measured on lacrymal on 2026-12-10: job 644c81a7's claim of 10:06:41Z went
unanswered, every inspect tick from 10:06:48 to 10:11:46 left it to its
lease, and it ran only when the 300 s pre-start lease
(:data:`fleet.cli.hub_jobs.PRESTART_LEASE_SECONDS`) lapsed, while a second
ask for the same inspection was refused ``DISPATCH_INSPECT_PENDING``. A claim
clears the run id and only a start sets it, so a held job in status claimed
was never started. Each hub-runner row runs its lane one tick at a time
(:mod:`fleet.cli.tick`), and this pass runs before the tick's own claim, so
one claimed before the pass began is an earlier tick's, which has ended: it
launched nothing, and it is given back through the same lost report, as the
node lane gives back a claim that launched nothing
(:func:`fleet.cli.node_collect.reconcile_claim`). A claim taken at or after
the pass began is a running tick's, and is left to its lease.
"""

from __future__ import annotations

import datetime

from platform_core.errors import FleetErrorCode
from platform_core.json_utils import JSONObject
from platform_core.logging import get_logger
from platform_core.mcp_client import McpCredentials

from fleet.contracts.dispatch import DispatchJob, DispatchStatus, encode_job_line
from fleet.core import _test_hooks, queue_listing, queue_lost, tick_run

_log = get_logger(__name__)


def _instant(unix: int) -> str:
    """Render whole seconds since the epoch as a UTC instant.

    Args:
        unix: The seconds.

    Returns:
        The ISO-8601 instant.
    """
    return datetime.datetime.fromtimestamp(unix, tz=datetime.UTC).isoformat()


def unstarted_detail(job: DispatchJob, *, began_unix: int) -> str | None:
    """Say why a held job that was claimed and never started is an earlier tick's.

    Args:
        job: A job the queue holds under this runner's label in status claimed.
        began_unix: When this tick's pass began, before its own claim.

    Returns:
        The line giving it back, or None when a running tick claimed it.
    """
    claimed = job["claimed_unix"]
    if claimed is None or claimed >= began_unix:
        _log.info(
            "job %s is claimed under this label with no start, claimed at %s, not before "
            "this tick's pass began at %s, so it is a running tick's claim and is left to "
            "its lease",
            job["job_id"],
            "an unrecorded instant" if claimed is None else _instant(claimed),
            _instant(began_unix),
        )
        return None
    return (
        f"{FleetErrorCode.DISPATCH_NOT_LAUNCHED.value}: {job['job_id']} was claimed under this "
        f"label at {_instant(claimed)}, before this tick's pass began at {_instant(began_unix)}, "
        "and no start was reported; this lane runs one tick at a time, so the tick that "
        "claimed it ended without its claim's answer and launched nothing, and the job is "
        "given back"
    )


def lost_detail(job: DispatchJob, own: tick_run.TickRun, *, began_unix: int) -> str | None:
    """Say how a held job's run is known to be gone, if it is.

    Args:
        job: A job the queue holds under this runner's label.
        own: This tick's run, which names the machine it can ask about.
        began_unix: When this tick's pass began, before its own claim.

    Returns:
        The line naming the stopped run and its readings, or the claim an
        earlier tick lost, or None when the run is live or cannot be proven
        gone from here.

    Raises:
        AppError: When this machine's manager cannot be asked about the unit.
    """
    if job["status"] is DispatchStatus.CLAIMED:
        return unstarted_detail(job, began_unix=began_unix)
    held = tick_run.decode_run_id(job["run_id"])
    if held is None:
        _log.info(
            "job %s is %s under this label with run id %r, which names no unit, so it is "
            "left to its lease",
            job["job_id"],
            job["status"].value,
            job["run_id"],
        )
        return None
    if held["machine"] != own["machine"]:
        _log.info(
            "job %s runs as %s, on %s rather than this machine, %s, so it is left to its lease",
            job["job_id"],
            held["unit"],
            held["machine"],
            own["machine"],
        )
        return None
    state = tick_run.read_run_state(held["unit"])
    if state["live"]:
        _log.info(
            "job %s runs as %s, which reads %s: live", job["job_id"], held["unit"], state["shown"]
        )
        return None
    return (
        f"run {job['run_id']} is gone: systemctl --user show read {state['shown']}, so the "
        f"make {job['command'].value} it ran ended without closing the job"
    )


def orphan_pass(
    credentials: McpCredentials, identity: JSONObject, *, agent: str, own: tick_run.TickRun
) -> tuple[DispatchJob, ...]:
    """Report lost every job held under this label whose run is gone or never began.

    Args:
        credentials: The queue's endpoint and headers.
        identity: This runner's identity arguments.
        agent: This runner's label.
        own: This tick's run.

    Returns:
        Each job reported lost, as the queue left it: ``queued``, or
        ``failed`` when it had been requeued before.

    Raises:
        AppError: From the queue calls, or when this machine's manager
            cannot be asked about a unit.
    """
    # Read before the listing, so a claim the listing shows taken at or after
    # this instant is one a running tick holds, never an earlier tick's.
    began_unix = _test_hooks.now()
    reported: list[DispatchJob] = []
    for job in queue_listing.held_by(credentials, agent=agent):
        detail = lost_detail(job, own, began_unix=began_unix)
        if detail is None:
            continue
        answered = queue_lost.report_lost(credentials, job=job, detail=detail, identity=identity)
        _log.info("reported lost: %s; the queue left it %s", detail, encode_job_line(answered))
        reported.append(answered)
    return tuple(reported)


__all__ = ["lost_detail", "orphan_pass", "unstarted_detail"]
