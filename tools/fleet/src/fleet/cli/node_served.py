"""Which served projects a node's runner leaves out of its claim, and why (MCPs task 8cc767c5).

The gate's questions are :mod:`fleet.core.served_gate`'s; this module asks
them for one node's runner, at two doors.

BEFORE THE CLAIM (:func:`withheld`). For each served project the node fits,
it lists the queued jobs of that project, reads each job's commit as main
carries it in the hub's mirror, and asks the host whether it runs every one
of those commits and no fleet hold runs there. A project with no queued job
is left out too, since there is nothing to ask about and nothing to claim.

AFTER THE CLAIM (:func:`claimed_gap`). The queue hands out the job its own
order ranks first among the projects offered, and that order puts a live
turn's tip and the proof of main's head ahead of older jobs
(MCPs ``packages/db/src/fleet-dispatch/claim.ts``). So a job submitted
between the listing and the claim, at a commit the host has not deployed,
can be the one handed out. The runner asks again for the claimed job's own
commit before it stages anything, and gives the job back when the host does
not yet run it (:func:`give_back`), so the served-lane phase, which refuses
at once, is met only by a job its host runs.

A FAILED QUESTION IS ITS OWN REASON. A mirror that cannot fetch, a host
that does not answer, or an answer this module cannot read leaves the
project out (or gives the job back), naming the failure in the log and the
tick's record. It is never a gate that passes, so no served lane runs on a
reading that was never taken. The next tick asks again.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from platform_core.errors import AppError
from platform_core.json_utils import JSONObject
from platform_core.logging import get_logger
from platform_core.mcp_client import McpCredentials

from fleet.cli import _config
from fleet.contracts.dispatch import DispatchJob
from fleet.contracts.node import NodeConfig
from fleet.contracts.source import ProjectSource
from fleet.core import export, queue_listing, remote, served_gate
from fleet.core.queue_lost import report_lost

_log = get_logger(__name__)

#: Why a served project with nothing queued is left out.
NOTHING_QUEUED: Final = "no job of it is queued"

#: The code a served job given back after its claim carries in the queue's record.
UNREADY_CODE: Final = "SERVED_HOST_UNREADY"


def _host_gap(
    loaded: _config.LoadedWorkspace,
    *,
    alias: str,
    node: NodeConfig,
    source: ProjectSource,
    shas: Sequence[str],
) -> str | None:
    """Ask the host whether it runs every commit as main carries it and no hold runs there.

    Args:
        loaded: The workspace and its resolved record paths.
        alias: This node's workspace name, which MCPs declares as the remote's.
        node: Its declaration.
        source: The served project's source, MCPs.
        shas: The jobs' commits, at least one.

    Returns:
        None when the host may run them now, or when MCPs declares no remote
        for it (it deploys nothing to wait for); else the host's reason.

    Raises:
        AppError: From the mirror, the host or its answer.
        JSONTypeError: When MCPs' hosts declaration is not the shape MCPs writes.
    """
    branch = export.prepare_default_branch(loaded.mirrors, remote=source["remote"])
    checkout = served_gate.host_checkout(branch["mirror"], branch["head"], alias)
    if checkout is None:
        return None
    commits: set[str] = set()
    for sha in shas:
        mirror = export.prepare_mirror(loaded.mirrors, remote=source["remote"], sha=sha)
        commits.add(served_gate.main_commit(mirror, sha, branch["head"]))
    answer = remote.run_ssh(
        node["host"],
        served_gate.question_argv(checkout, sorted(commits)),
        timeout_seconds=served_gate.QUESTION_TIMEOUT_SECONDS,
    )
    return served_gate.read_answer(alias, answer)


def _asked(
    loaded: _config.LoadedWorkspace,
    *,
    alias: str,
    node: NodeConfig,
    source: ProjectSource,
    shas: Sequence[str],
) -> str | None:
    """:func:`_host_gap`, with a failed question as its own reason.

    Args:
        loaded: The workspace and its resolved record paths.
        alias: This node's workspace name.
        node: Its declaration.
        source: The served project's source.
        shas: The jobs' commits, at least one.

    Returns:
        As :func:`_host_gap`, or the failure's code and message when the
        question could not be answered.
    """
    try:
        return _host_gap(loaded, alias=alias, node=node, source=source, shas=shas)
    except AppError as failed:
        return (
            "asking whether its host runs its queued commits failed: "
            f"{failed.code}: {failed.message}"
        )


def withheld(
    loaded: _config.LoadedWorkspace,
    credentials: McpCredentials,
    *,
    alias: str,
    node: NodeConfig,
    fits: Sequence[str],
) -> Mapping[str, str]:
    """The served projects among a node's fits it leaves out this tick, each with why.

    Args:
        loaded: The workspace and its resolved record paths.
        credentials: The queue's endpoint and headers.
        alias: This node's workspace name.
        node: Its declaration.
        fits: The projects the node could launch now.

    Returns:
        Each served project of ``fits`` the node may not take now and why.

    Raises:
        AppError: From the queue listing.
    """
    registered = loaded.workspace["projects"]
    left_out: dict[str, str] = {}
    for name in served_gate.served_of(registered, fits):
        queued = queue_listing.queued_for(credentials, project=name)
        shas = sorted({job["sha"] for job in queued if job["sha"] is not None})
        source = export.require_source(name, registered[name]["source"])
        reason = (
            _asked(loaded, alias=alias, node=node, source=source, shas=shas)
            if shas
            else NOTHING_QUEUED
        )
        if reason is not None:
            left_out[name] = reason
    return left_out


def claimed_gap(
    loaded: _config.LoadedWorkspace, *, alias: str, node: NodeConfig, job: DispatchJob
) -> str | None:
    """Why the host may not yet run a job the queue handed this runner, or None when it may.

    Args:
        loaded: The workspace and its resolved record paths.
        alias: This node's workspace name.
        node: Its declaration.
        job: The claimed job.

    Returns:
        None for a job of a project this workspace does not register, which
        :func:`fleet.cli.node_prepare.admit` refuses to the queue after this,
        of a project that is not served, for a job carrying its project spec,
        which is never a served lane
        (:func:`fleet.core.spec_plans.spec_plan` refuses one), or with no
        commit, which ``require_sha`` refuses; else as :func:`_asked` for the
        job's own commit.
    """
    registered = loaded.workspace["projects"]
    sha = job["sha"]
    if job["project_spec"] is not None or job["project"] not in registered or sha is None:
        return None
    project = registered[job["project"]]
    if not served_gate.is_served(project):
        return None
    source = export.require_source(job["project"], project["source"])
    return _asked(loaded, alias=alias, node=node, source=source, shas=(sha,))


def give_back(
    credentials: McpCredentials, job: DispatchJob, identity: JSONObject, *, alias: str, gap: str
) -> DispatchJob:
    """Give back a served job whose host does not yet run its commit, before anything is staged.

    Args:
        credentials: The queue's endpoint and headers.
        job: The job the queue handed this runner.
        identity: This runner's identity arguments.
        alias: This node's workspace name.
        gap: What :func:`claimed_gap` said.

    Returns:
        The job as the queue left it: ``queued`` the first time it is given
        back, ``failed`` when it had been given back before.

    Raises:
        AppError: From the queue call.
    """
    answered = report_lost(
        credentials,
        job=job,
        detail=(
            f"{UNREADY_CODE}: {alias} was handed {job['job_id']} before it runs that commit: "
            f"{gap}; nothing was staged, so the job is given back until it does"
        ),
        identity=identity,
    )
    _log.info(
        "%s gave back %s, which the queue left %s: %s",
        alias,
        job["job_id"],
        answered["status"].value,
        gap,
    )
    return answered


__all__ = ["NOTHING_QUEUED", "UNREADY_CODE", "claimed_gap", "give_back", "withheld"]
