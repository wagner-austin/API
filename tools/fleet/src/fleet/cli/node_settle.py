"""Settle one ended run: its verdict, its queue close, its ledger row, its directory.

Split out of :mod:`fleet.cli.node_collect`, which had reached the file
ceiling, when its order became the point (MCPs board task 8993c306).

THE QUEUE IS CLOSED BEFORE ANYTHING ON THIS MACHINE OR THE NODE CHANGES.
Until 2026-10-05 the settle retired the run's directory, finished its ledger
row and only then closed its queue job. A queue that did not answer that
close (a deploy recreating mcp-fleet, :mod:`fleet.core.queue_transport`) left
the job running on the queue with no live row behind it, which every later
collect pass leaves alone, so the waiting session waited out the claim's
hour-long lease; and a retire done before a refused call cannot be done
again, since the result it reads goes with the directory. Now every queue
call comes first: a refusal anywhere in them leaves the row live
and the directory where it was, so the next poll settles the run again from
the start, as if it had just ended. The verdict names the transcript where
the retire will keep it (:func:`fleet.core.names.retained_log_path`, the
path :func:`fleet.core.retire_owed.retire_or_raise` returns).

THE RUNNER POSTS NO VERDICT (MCPs board task 52017b1e). The queue's close
posts every job's outcome, the verdict line its detail, on the job's task
thread or in the fleet room, addressed to the submitter by the job's own
row. Until 2026-11-08 this settle posted a task-less job's verdict itself,
addressed to the submitter by label; from 03:50Z that day the board refused
a CI submitter's label it had never seen, before the close, and every
node's serving loop failed on it each tick until the roll was moved back.

After the close, the ledger row is finished (this machine's files) and the
directory retired (the node). A RETIRE THE NODE DID NOT ANSWER IS OWED, NOT
RAISED (MCPs board task 8776b828): the row and the queue job are already
closed, so no later settle would retry it, and raising ended the serve and
every run it held. The record beside the ledger has owed it since the
run's lease and each later collect pass sends it until the node answers
(:mod:`fleet.core.retire_owed`, MCPs board task 3d9eec0d); until
then the verdict names a transcript not yet moved. A retire the node
answered and failed still raises, so the serve's log says so.

THE TAIL IS READ FIRST, AS A READ THE NODE MAY MISS (MCPs board task
c1d48330). The settle read the transcript's tail with a raising read, and
on 2026-10-07 at 02:54:10Z lavender-wsl stopped answering ssh as row
1d5d0a1a's run ended: the collect pass's tail read raised NODE_UNREACHABLE,
the serve ended with it, and the row closed at the next start, 192 s after
its check. It is now read first, with :func:`read_tail`, a read the node
may miss, and a node that did not answer changes nothing and leaves the run
to be read again at the next poll, as the result read already did
(:func:`fleet.core.collect.attempt_poll_result`).
"""

from __future__ import annotations

from platform_core.error_codes_fleet import FleetErrorCode
from platform_core.errors import AppError
from platform_core.json_utils import JSONObject
from platform_core.mcp_client import McpCredentials

from fleet.cli import _config, job_close
from fleet.cli.node_collected import Collected, CollectOutcome
from fleet.contracts.dispatch import ClosingStatus, DispatchCommand, DispatchJob, encode_job_line
from fleet.contracts.ledger import LedgerEntry
from fleet.contracts.node import NodeConfig
from fleet.core import (
    cache_generations,
    check_result,
    collect,
    dialect,
    dispatch,
    linux_unit_end,
    names,
    queue_memory,
    remote,
    retire_owed,
    run_registry,
    verdict,
)
from fleet.core.check_results import retained_results_path
from fleet.core.probe_verdict import render_probe_verdict
from fleet.core.unit_memory import MemorySource, read_unit_memories
from fleet.core.unit_memory_journal import memory_read_script, separate_memory_response


def settle(
    loaded: _config.LoadedWorkspace,
    credentials: McpCredentials,
    job: DispatchJob,
    identity: JSONObject,
    *,
    row: LedgerEntry,
    node: NodeConfig,
    exit_code: int,
    ended_unix: int,
    detail: str,
    stopped: str | None,
) -> Collected:
    """Read a run's tail and judge it, close its queue job with the verdict
    (or give it back when its unit was ended for memory), then finish its
    row, retire its directory and remove the node's cache generations no run
    reads.

    Args:
        loaded: The workspace and its resolved record paths.
        credentials: The queue's endpoint and headers.
        job: The queue job this runner holds.
        identity: This runner's identity arguments.
        row: The run's live ledger row.
        node: The node it ran on.
        exit_code: The status to record.
        ended_unix: When the check ended: its result's time, or the stop's.
        detail: What the ledger and the feed say about it.
        stopped: Why the runner stopped the build, appended to the verdict
            line, or None when the build finished on its own. A unit-end
            line in the tail (:func:`fleet.core.verdict.read_unit_end`) is
            appended before it.

    Returns:
        :attr:`~fleet.cli.node_collected.CollectOutcome.SETTLED` with the
        job's line and what followed its close, the verdict having been
        logged by the close (:func:`fleet.cli.job_close.close`) as the queue
        job's detail; or
        :attr:`~fleet.cli.node_collected.CollectOutcome.UNREACHABLE`, with
        nothing anywhere changed, when the node did not answer the tail's read.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when the job carries no sha;
            ``QUEUE_UNANSWERED`` when the queue did not answer, with
            nothing on this machine or the node changed;
            ``DISPATCH_FAILED`` when the node answered the retire and it
            failed there, with the row and the job already closed; or a
            node or queue failure. Not caught. A node that did not
            answer the retire raises nothing: the retire is owed.
    """
    sha = require_sha(job)
    read = read_tail(node, run_id=row["run_id"])
    tail = read["output"]
    if tail is None:
        return Collected(
            outcome=CollectOutcome.UNREACHABLE,
            line=(
                f"{encode_job_line(job)}: did not answer the read of its transcript's tail: "
                f"{read['unreachable']}"
            ),
        )
    tail, memory = separate_memory_response(tail)
    if memory is None:
        return Collected(
            outcome=CollectOutcome.RUNNING,
            line=f"{encode_job_line(job)}: waiting for native unit stop hooks",
        )
    is_probe = job["command"] is DispatchCommand.PROBE
    if not is_probe:
        readings = read_unit_memories(memory, run_id=row["run_id"], source=MemorySource.CGROUP)
        queue_memory.report_memories(credentials, job=job, readings=readings, identity=identity)
    results_path = retained_results_path(node["stage_root"], row["run_id"])
    log_path = names.retained_log_path(node["stage_root"], row["run_id"])
    judged = verdict.judge(
        job_id=job["job_id"],
        project=row["project"],
        sha=sha,
        node=row["node"],
        exit_code=exit_code,
        tail=tail,
        ended_unix=ended_unix,
        log_path=log_path,
        results_path=results_path,
        run_id=row["run_id"],
        workers=row["workers"],
    )
    rendered = (
        render_probe_verdict(judged, test_filter=job["test_filter"] or "")
        if is_probe
        else verdict.render_verdict(judged)
    )
    # How the unit ended, when the build did not write its own status: an
    # oom-kill reads as one rather than as a failing suite (MCPs board task
    # c8585623, fleet.core.linux_unit_end).
    unit_end = verdict.read_unit_end(tail)
    ended = rendered if unit_end is None else f"{rendered} {unit_end}"
    line = ended if stopped is None else f"{ended} stopped: {stopped}"
    # The queue's close below posts every outcome, the verdict line its
    # detail: on the job's task thread, or in the fleet room for a job that
    # names none, addressed to the submitter by the job's own row (MCPs board
    # tasks 2fecad69 and 52017b1e). A runner posts no verdict of its own: on
    # 2026-11-08 one addressed by label stopped every node's serving loop at
    # a CI submitter the board had never seen.
    # A check yields memory to the stack, so a unit the kernel or
    # systemd-oomd ended for memory is given back to the queue, which
    # requeues it once (MCPs board task d111690a, fleet.cli.job_close).
    if unit_end is not None and linux_unit_end.killed_for_memory(unit_end):
        job_close.give_back(credentials, job, identity, detail=line)
    else:
        job_close.close(
            credentials,
            job,
            identity,
            status=ClosingStatus.PASSED if exit_code == 0 else ClosingStatus.FAILED,
            exit_code=exit_code,
            detail=line,
            # Diagnostic probes carry no typed check result so they never write
            # fleet_dispatch_results (board task fbda6232).
            result=(
                None
                if is_probe
                else check_result.encode_check_result(
                    tail=tail,
                    run_id=row["run_id"],
                    node=row["node"],
                    started_unix=row["started_unix"],
                    ended_unix=ended_unix,
                    results_path=results_path,
                    transcript_path=log_path,
                )
            ),
        )
    dispatch.finish(
        loaded.leases,
        loaded.ledger,
        loaded.feed,
        row=row,
        outcome=collect.outcome_for(exit_code),
        exit_code=exit_code,
        detail=detail,
    )
    # After the queue close, so the session waiting on this row is not kept
    # waiting on housekeeping (fleet.core.retire, MCPs board task 8993c306).
    # A node that did not answer owes the retire to a later collect pass,
    # which removes the unread generations after it (MCPs board task 8776b828).
    # A directory a process still uses is kept and owed the same way (MCPs
    # board task 1526ece1). The close logged the verdict; this line says what
    # followed it.
    match retire_owed.retire_or_owe(loaded.retires, node, alias=row["node"], run_id=row["run_id"]):
        case retire_owed.RetireOutcome.ENDED:
            cache_generations.remove_unused_on_node(node)
            after = "its row is finished and its directory retired"
        case retire_owed.RetireOutcome.IN_USE:
            after = "its row is finished and the retire is owed while a process uses its directory"
        case _:
            # Unanswered: a later collect pass sends it.
            after = f"its row is finished and the retire is owed until {row['node']} answers"
    return Collected(outcome=CollectOutcome.SETTLED, line=f"{encode_job_line(job)}: {after}")


def read_tail(node: NodeConfig, *, run_id: str) -> remote.Answered:
    """Read the tail of a run's transcript, the lines its verdict is judged from.

    Args:
        node: The node it ran on.
        run_id: The run.

    Returns:
        The last :data:`fleet.core.verdict.LOG_TAIL_LINES` lines and the
        run's registry line (:mod:`fleet.core.run_registry`), or why the
        node did not answer.

    Raises:
        AppError: ``DISPATCH_FAILED`` when the node answered and the read
            failed there.
    """
    target = names.dispatch_directory(node["stage_root"], run_id)
    return remote.read_script(
        node["host"],
        dialect.script_path(target, names.LOG_TAIL_STEM),
        run_registry.log_tail_script(target, verdict.LOG_TAIL_LINES)
        + memory_read_script(run_id=run_id, target=target),
    )


def require_sha(job: DispatchJob) -> str:
    """The commit a node-lane job names.

    Args:
        job: The claimed job.

    Returns:
        Its sha.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when the job carries none,
            which the queue's pin (MCPs mig 532) makes impossible for a
            node-lane row; a null here means the contract moved.
    """
    sha = job["sha"]
    if sha is None:
        raise AppError(
            code=FleetErrorCode.QUEUE_ANSWER_MALFORMED,
            message=f"node-lane job {job['job_id']} carries no sha; the queue's pin forbids it",
        )
    return sha


__all__ = ["read_tail", "require_sha", "settle"]
