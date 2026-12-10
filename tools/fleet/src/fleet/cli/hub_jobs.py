"""The jobs ``fleet-agent`` runs where it claims them, one function per kind.

Split out of :mod:`fleet.cli.agent` when the netboot lane (MCPs board task
83102d9d) gave it a third kind of job and took it past the file-size
ceiling: the agent parses its command line and claims, and each function
here runs one claimed job to its close.

EVERY KIND HAS THE SAME SHAPE. Each is local to the machine that claimed
it and closes in the tick that claimed it, so nothing crosses ticks:

* a REBUILD (``build-bases``, the control duty's) runs a bake in the MCPs
  checkout (:mod:`fleet.core.rebuild`);
* a SESSION VERB (restart, revive, the two kills, the compact and the exit,
  the sessions duty's) runs the active sealed session-verbs release's
  session-audit (:mod:`fleet.core.restart`);
* a NETBOOT ARM (the netboot duty's) runs the installed sealed netboot
  release's ``fleet-netboot arm`` (:mod:`fleet.core.netboot_arm`), and a
  NETBOOT RETIREMENT its ``fleet-netboot retire``
  (:mod:`fleet.core.netboot_retire`, MCPs board task 7b7570c5);
* an INSPECTION (the control duty's) runs the installed sealed fleet-audit
  release's ``fleet-inspect`` of one machine and catalog probe, and closes
  with the inspection it printed (:mod:`fleet.core.fleet_inspect`, MCPs
  board task 3e9c99af).

Each refuses before it starts what it cannot run, by a named code, with
nothing run; then reports the job started on this machine, runs it, and
closes it with what it said. A refusal is reported to the queue and does
not propagate: that is transport, not recovery, for the reason the agent's
module docstring gives.
"""

from __future__ import annotations

import pathlib

from platform_core.json_utils import JSONObject
from platform_core.logging import get_logger
from platform_core.mcp_client import McpCredentials

from fleet.cli import job_close
from fleet.contracts.dispatch import ClosingStatus, DispatchCommand, DispatchJob
from fleet.core import (
    fleet_inspect,
    netboot_arm,
    netboot_retire,
    queue,
    rebuild,
    restart,
    session_release,
)
from fleet.core.sealed_release import verify_release

_log = get_logger(__name__)

#: How long a claim survives without a report.
#:
#: An hour: a hub verb closes in the tick that claimed it, so the lease only
#: has to outlive the longest of them (an arm's first ISO fetch, bounded at
#: 1800 s, or a bake, bounded at 1800 s by its own deadline) and the hub
#: runner row's own 40-minute deadline ends anything past that.
CLAIM_LEASE_SECONDS = 3600

#: How long a claim survives before its start is reported.
#:
#: Five minutes, not :data:`CLAIM_LEASE_SECONDS` (MCPs board task 05dd6588):
#: between the claim and the start a tick only checks what it was started
#: with and the release it runs, local reads of seconds, and no run id yet
#: names the run. The next tick of the lane gives back a claim an earlier
#: tick left unstarted (:mod:`fleet.cli.orphans`, MCPs board task f2913f6a);
#: the short lease bounds the rest, a claim no tick of this lane follows,
#: to minutes rather than an hour. The start renews it to the full lease.
PRESTART_LEASE_SECONDS = 300


def _start(
    credentials: McpCredentials, job: DispatchJob, identity: JSONObject, *, node: str, run_id: str
) -> None:
    """Report a claimed job started on this machine.

    Args:
        credentials: The queue's endpoint and headers.
        job: The claimed job.
        identity: This runner's identity arguments.
        node: This machine's alias.
        run_id: What the job's run is called.
    """
    queue.report_start(
        credentials,
        job=job,
        node=node,
        run_id=run_id,
        workers=None,
        lease_seconds=CLAIM_LEASE_SECONDS,
        identity=identity,
    )
    _log.info("started %s on %s as %s", job["job_id"], node, run_id)


def rebuild_job(
    credentials: McpCredentials,
    job: DispatchJob,
    identity: JSONObject,
    *,
    mcps_root: pathlib.Path,
    node: str,
    run_id: str,
) -> DispatchJob:
    """Execute a claimed ``build-bases`` job on the hub, start to close.

    Synchronous, unlike a suite dispatch: the bake is a local make, minutes
    long, and closing it in the same tick leaves no cross-tick state to
    collect (module docstring of :mod:`fleet.core.rebuild`). A runner that
    dies mid-bake leaves the job ``running`` under a run whose unit is gone,
    which the next tick's claim pass requeues once, and the requeued job
    re-runs the idempotent make (:mod:`fleet.cli.orphans`).

    Args:
        credentials: The queue's endpoint and headers.
        job: The claimed ``build-bases`` job.
        identity: This runner's identity arguments.
        mcps_root: The MCPs checkout the bake runs in.
        node: This machine's alias, which the job is reported started on:
            the job names none, since holding the control duty is the
            placement (MCPs board task c39ee056).
        run_id: The tick's run, which the job is reported started as
            (:func:`fleet.core.tick_run.encode_run_id`).

    Returns:
        The job, whatever became of it.

    Raises:
        AppError: Only from the queue calls themselves.
    """
    refusal = rebuild.refusal_for(mcps_root, job["submitted_by"])
    if refusal is not None:
        return job_close.refuse(credentials, job, identity, detail=refusal)
    _start(credentials, job, identity, node=node, run_id=run_id)
    result = rebuild.run_build_bases(mcps_root, submitted_by=job["submitted_by"])
    return job_close.close(
        credentials,
        job,
        identity,
        status=ClosingStatus.PASSED if result["returncode"] == 0 else ClosingStatus.FAILED,
        exit_code=result["returncode"],
        detail=rebuild.describe_result(result),
        result=None,
    )


def session_job(
    credentials: McpCredentials,
    job: DispatchJob,
    identity: JSONObject,
    *,
    node: str,
    run_id: str,
) -> DispatchJob:
    """Execute a claimed session job (restart, revive, kill, compact or exit)
    on this machine, start to close.

    The same shape as :func:`rebuild_job` and for the same reasons: the
    work is local, well under a minute, and closing it in one tick leaves
    nothing to collect. The keystroke sequence and every rail around it
    belong to ``session_audit`` (``rollover``, ``revive``, ``kill`` and
    ``compact``); this runner composes one invocation per verb through
    :func:`fleet.core.restart.session_invocation` and reports what it said
    (module docstring of :mod:`fleet.core.restart`).

    Named for the job kind rather than one of its five verbs. It was
    ``restart_job``, which named one verb and claimed a state change this
    runner does not make: the change, and the check of each step before
    the next (the old process gone before a resume is typed, a new record
    on the installed build before a restart is reported), are the sealed
    ``session_audit`` release's, whose exit status this closes the job
    with (``state-change-verified``, board task cc7222ca).

    Args:
        credentials: The queue's endpoint and headers.
        job: The claimed session job.
        identity: This runner's identity arguments.
        node: This machine's alias, which the job is reported started on.
        run_id: The tick's run, which the job is reported started as.

    Returns:
        The job, whatever became of it.

    Raises:
        AppError: Only from the queue calls themselves.
    """
    refusal = (
        restart.refusal_for(job["session_target"])
        or restart.task_refusal(job["command"], job["task_id"])
        or restart.message_refusal(job["command"], job["message_id"])
    )
    if refusal is not None:
        return job_close.refuse(credentials, job, identity, detail=refusal)
    # Narrowed by the refusal above: a None target was refused there.
    target = job["session_target"] if job["session_target"] is not None else ""
    # The verb runs the active sealed session-verbs release, verified for
    # this job, and nothing else (MCPs board task c7c2527d); no release, or
    # one that fails its seal, refuses the job with nothing run.
    release = session_release.active_session_release()
    if isinstance(release, str):
        return job_close.refuse(credentials, job, identity, detail=release)
    invocation = restart.session_invocation(
        release,
        job["command"],
        target,
        job["submitted_by"],
        node,
        job["task_id"],
        message_id=job["message_id"],
    )
    # A revive types the submitter's label into its brief and a kill passes
    # it as an argument (MCPs migs 525 and 526), so the label is judged
    # before it can become an argv element, the same way the target is.
    if invocation["types_requester"]:
        requester_refusal = restart.requester_refusal(job["submitted_by"])
        if requester_refusal is not None:
            return job_close.refuse(credentials, job, identity, detail=requester_refusal)
    _start(credentials, job, identity, node=node, run_id=run_id)
    result = restart.run_session_job(invocation)
    return job_close.close(
        credentials,
        job,
        identity,
        status=ClosingStatus.PASSED if result["returncode"] == 0 else ClosingStatus.FAILED,
        exit_code=result["returncode"],
        detail=restart.describe_result(result, invocation),
        result=None,
    )


def netboot_job(
    credentials: McpCredentials,
    job: DispatchJob,
    identity: JSONObject,
    *,
    place: netboot_arm.NetbootPlace,
    node: str,
    run_id: str,
) -> DispatchJob:
    """Execute a claimed ``netboot-arm`` or ``netboot-retire`` job on this machine, start to close.

    The job names the machine to arm, or whose live arm to retire, as its
    requested node (MCPs migs 807 and 833), which is why the lane claims
    with no node filter: the runner is placed by holding the netboot duty,
    and the requested node is the target. A retirement also carries why, as
    its session reason. The installed netboot release's seal is checked and
    the writer client read before the job is reported started, so a release
    that fails its seal or an env file with no client refuses the job with
    nothing minted or revoked (:mod:`fleet.core.netboot_arm` and
    :mod:`fleet.core.netboot_retire` carry the rest).

    Args:
        credentials: The queue's endpoint and headers.
        job: The claimed ``netboot-arm`` or ``netboot-retire`` job.
        identity: This runner's identity arguments.
        place: Where arms run from and write to.
        node: This machine's alias, which the job is reported started on.
        run_id: The tick's run, which the job is reported started as.

    Returns:
        The job, whatever became of it.

    Raises:
        AppError: Only from the queue calls themselves.
    """
    machine = job["requested_node"]
    if machine is None:
        return job_close.refuse(
            credentials,
            job,
            identity,
            detail=(
                f"{netboot_arm.NO_MACHINE_CODE}: the job names no machine; dispatch_netboot_arm "
                "and dispatch_netboot_retire queue one naming a roster machine; nothing ran"
            ),
        )
    retiring = job["command"] is DispatchCommand.NETBOOT_RETIRE
    # The reason a retirement hands its command; an arm carries none (mig 833).
    retirement = job["session_reason"] if retiring else None
    if retiring and retirement is None:
        return job_close.refuse(
            credentials,
            job,
            identity,
            detail=(
                f"{netboot_retire.NO_REASON_CODE}: the retirement of {machine}'s arm carries no "
                "reason, which dispatch_netboot_retire requires; nothing ran"
            ),
        )
    ready = netboot_arm.ready(place)
    if isinstance(ready, str):
        return job_close.refuse(credentials, job, identity, detail=ready)
    _start(credentials, job, identity, node=node, run_id=run_id)
    release = ready["release"]
    if retirement is not None:
        result = netboot_arm.run_cli(
            netboot_retire.retire_argv(place, release, machine, retirement),
            ready["writer"],
            wifi=None,
            timeout_seconds=netboot_retire.RETIRE_TIMEOUT_SECONDS,
        )
        outcome = netboot_retire.retire_outcome(result, release, machine)
    else:
        result = netboot_arm.run_cli(
            netboot_arm.arm_argv(place, release, machine),
            ready["writer"],
            wifi=ready["wifi"],
            timeout_seconds=netboot_arm.ARM_TIMEOUT_SECONDS,
        )
        outcome = netboot_arm.arm_outcome(result, release, machine)
    return job_close.close(
        credentials,
        job,
        identity,
        status=outcome["status"],
        exit_code=outcome["exit_code"],
        detail=outcome["detail"],
        result=None,
    )


def inspect_job(
    credentials: McpCredentials,
    job: DispatchJob,
    identity: JSONObject,
    *,
    place: fleet_inspect.InspectPlace,
    node: str,
    run_id: str,
) -> DispatchJob:
    """Execute a claimed ``inspect`` job on this machine, start to close.

    The job names the machine to read as its requested node and the probe
    as its project (MCPs mig 987), which is why the lane claims with no node
    filter: the runner is placed by holding the control duty, and the
    requested node is the target. The installed fleet-audit release's seal
    is checked before the job is reported started, so a release that fails
    it refuses the job with nothing run (:mod:`fleet.core.fleet_inspect`
    carries the rest).

    Args:
        credentials: The queue's endpoint and headers.
        job: The claimed ``inspect`` job.
        identity: This runner's identity arguments.
        place: Where inspections run from.
        node: This machine's alias, which the job is reported started on.
        run_id: The tick's run, which the job is reported started as.

    Returns:
        The job, whatever became of it.

    Raises:
        AppError: Only from the queue calls themselves.
    """
    target = fleet_inspect.inspect_target(job)
    if isinstance(target, str):
        return job_close.refuse(credentials, job, identity, detail=target)
    release = verify_release(place["release"], fleet_inspect.KIND)
    if isinstance(release, str):
        return job_close.refuse(credentials, job, identity, detail=release)
    _start(credentials, job, identity, node=node, run_id=run_id)
    result = fleet_inspect.run_inspection(
        fleet_inspect.inspect_argv(place, release, target),
        timeout_seconds=fleet_inspect.INSPECT_TIMEOUT_SECONDS,
    )
    inspection = fleet_inspect.answered_inspection(result)
    if inspection is not None:
        closed = queue.report_inspected(
            credentials, job=job, inspection=inspection, identity=identity
        )
        _log.info("inspected %s: closed %s", job["job_id"], closed["status"])
        return closed
    outcome = fleet_inspect.inspect_outcome(result, release, target)
    return job_close.close(
        credentials,
        job,
        identity,
        status=outcome["status"],
        exit_code=outcome["exit_code"],
        detail=outcome["detail"],
        result=None,
    )


__all__ = [
    "CLAIM_LEASE_SECONDS",
    "PRESTART_LEASE_SECONDS",
    "inspect_job",
    "netboot_job",
    "rebuild_job",
    "session_job",
]
