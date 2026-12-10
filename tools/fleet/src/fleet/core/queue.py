"""Talking to the corvis dispatch queue: claim, report, and read one job.

Its listings, own work among them, are :mod:`fleet.core.queue_listing`.

Every function here is one MCP call and one decode. The transport is
:func:`platform_core.mcp_client.call_mcp_tool`, shared with
``tools/board-watch`` -- the JSON-RPC envelope, the Server-Sent-Events framing
and the two required headers are properties of MCP-over-HTTP and were lifted
out of that package rather than copied into this one.

THE CREDENTIALS ARE READ FROM THE ENVIRONMENT AND NOT DISCOVERED. An earlier
prototype elsewhere in this monorepo shelled out to ``docker inspect`` and
``psql`` to find them, which made every poll depend on the container runtime
being present and on the caller having permission to inspect containers.
Requiring them in the environment moves that work to the operator's shell
once, where it is visible.

NOTHING HERE LOOPS. One call, one answer. The interval belongs to whatever
schedules :mod:`fleet.cli.agent`, where it is visible at the call site --
the same decision ``board-watch`` made, and for the same reason: a loop inside
a library is an interval nobody can see or change without editing code.
"""

from __future__ import annotations

from typing import Final

from platform_core.error_codes_fleet import FleetErrorCode
from platform_core.errors import AppError
from platform_core.json_utils import JSONObject, JSONValue
from platform_core.mcp_client import McpCredentials, call_mcp_tool
from platform_core.stack_endpoints import FLEET_SERVICE, declared_url

from fleet.contracts.dispatch import (
    ClosingStatus,
    DispatchJob,
    DispatchLane,
    TrailClaim,
    decode_claim,
    decode_reported,
    decode_trail_claims,
)
from fleet.contracts.tags import NodeTag, encode_tags
from fleet.contracts.width_offer import WidthOffer, encode_width_offers
from fleet.core import _test_hooks

#: Environment variable holding fleet-mcp's ``x-api-key`` value.
API_KEY_VARIABLE: Final = "FLEET_MCP_API_KEY"

#: Environment variable holding the tenant whose queue is being served.
TENANT_ID_VARIABLE: Final = "CORVIS_TENANT_ID"

#: Environment variable overriding the endpoint, for a non-default deployment.
URL_VARIABLE: Final = "FLEET_DISPATCH_URL"


def load_credentials() -> McpCredentials:
    """Read both secrets from the environment and the endpoint from the
    stack's declaration, unless the environment overrides it.

    The default endpoint is where the MCPs repository declares fleet-mcp
    (:mod:`platform_core.stack_endpoints`), read after both secrets so a
    shell missing one hears about that first. It was a literal
    ``http://127.0.0.1:8035/mcp`` until 2026-09-25, when fleet-mcp moved to
    diphtheria and the hub's landing for that port was retired (MCPs board
    tasks 91ca67f4 and 60df277e): every fleet-agent tick failed from that
    minute, the same break :mod:`board_watch.config` took for the taskboard
    the day before.

    Returns:
        The credentials.

    Raises:
        AppError: ``QUEUE_CREDENTIALS_MISSING``, naming which variable is
            unset and where its value comes from. One code rather than two
            because both are fixed in the same place -- the shell that
            schedules the agent -- unlike ``board-watch``'s pair, whose two
            values live in a container's environment and a database row.
            ``STACK_ENDPOINT_UNDECLARED`` when no override is set and the
            declaration names no fleet-mcp url.
        OSError: When no override is set and the declaration cannot be read.
    """
    api_key = _test_hooks.env(API_KEY_VARIABLE)
    if api_key is None:
        raise AppError(
            code=FleetErrorCode.QUEUE_CREDENTIALS_MISSING,
            message=(
                f"{API_KEY_VARIABLE} is unset; it is fleet-mcp's own "
                "MCP_INTERNAL_KEY, which the tick reads from the hpc-wake "
                "runs/credentials.env, and must be set before the agent runs"
            ),
        )
    tenant_id = _test_hooks.env(TENANT_ID_VARIABLE)
    if tenant_id is None:
        raise AppError(
            code=FleetErrorCode.QUEUE_CREDENTIALS_MISSING,
            message=(
                f"{TENANT_ID_VARIABLE} is unset; it is the tenants row whose "
                "queue this runner serves, and the queue has no default tenant"
            ),
        )
    url = _test_hooks.env(URL_VARIABLE)
    if url is None:
        url = declared_url(_test_hooks.read_text, FLEET_SERVICE)
    return McpCredentials(url=url, api_key=api_key, tenant_id=tenant_id)


def identity_arguments(agent: str, session_id: str, cwd: str) -> JSONObject:
    """Build the three identity fields every mutating dispatch tool requires.

    Args:
        agent: This runner's label.
        session_id: Its stable UUID.
        cwd: Its working directory.

    Returns:
        The arguments fragment.
    """
    return {"agent": agent, "sessionId": session_id, "cwd": cwd}


def claim_next(
    credentials: McpCredentials,
    *,
    lane: DispatchLane,
    tags: tuple[NodeTag, ...],
    node: str | None,
    projects: tuple[str, ...] | None,
    specs: tuple[str, ...],
    widths: tuple[WidthOffer, ...],
    lease_seconds: int,
    identity: JSONObject,
) -> DispatchJob | None:
    """Take the next claimable job in this runner's lane, if there is one.

    Args:
        credentials: Endpoint and headers.
        lane: Which jobs this runner drains (MCPs migs 532 and 795): ``hub``
            for the rebuild, ``sessions`` for the session verbs the sessions
            host runs, ``node`` for the make targets a fleet node runs on a
            checked-out commit. Lanes so a revive never queues behind a check.
        tags: The capabilities the claiming node carries; the queue hands
            back only a job whose required tags are all among them.
        node: Restrict to jobs for this node plus jobs that named none, or
            None to take anything.
        projects: Restrict to jobs of these projects, the ones the node can
            run right now (:func:`fleet.core.capacity.fitting_projects`), or
            None for a lane whose verbs are not sized by a node's capacity.
        specs: The digests of the queued project specs the node fits (MCPs
            board task 30ca8546): a job carrying a spec is matched only by
            its digest, never by ``projects``; empty, and not sent, when it
            fits none.
        widths: The workers this node would grant each project it fits
            (MCPs board task 1964fc15), with which the queue keeps a live
            publish turn's check off a node and width measured to miss the
            push gate's budget; empty, and not sent, for a runner whose
            verbs no capacity check sizes. GPU projects absent from
            ``projects`` may offer their drained width: this lets the
            canonical queue hold capacity without claiming unavailable work.
        lease_seconds: How long the claim survives without a report. Always
            set, never omitted: an unbounded claim means a runner that dies
            holds the job forever, and this runner is scheduled rather than
            supervised.
        identity: From :func:`identity_arguments`.

    Returns:
        The claimed job, or None when nothing in the lane matches.

    Raises:
        AppError: Any transport or contract failure from the underlying call.
    """
    arguments: JSONObject = {
        "lane": lane.value,
        "tags": encode_tags(tags),
        "leaseSeconds": lease_seconds,
        **identity,
    }
    if node is not None:
        arguments["node"] = node
    if projects is not None:
        arguments["projects"] = list(projects)
    if specs:
        arguments["specs"] = list(specs)
    if widths:
        arguments["widths"] = encode_width_offers(widths)
    return decode_claim(
        call_mcp_tool(_test_hooks.http_post, credentials, "dispatch_claim", arguments)
    )


def report_target(job: DispatchJob) -> JSONObject:
    """Name the job a report is about, and the claim it reports under.

    Every report verb but a model load's ``ended`` sends both, from the one
    answer the runner acts on (MCPs board task 8f130298): the generation
    beside the job id is what lets the queue refuse a report about an earlier
    claim's run, DISPATCH_CLAIM_STALE.

    Args:
        job: The job as the queue last answered it to this runner.

    Returns:
        The ``jobId`` and ``claimGeneration`` arguments.
    """
    return {"jobId": job["job_id"], "claimGeneration": job["claim_generation"]}


def report_start(
    credentials: McpCredentials,
    *,
    job: DispatchJob,
    node: str,
    run_id: str,
    workers: int | None,
    lease_seconds: int,
    identity: JSONObject,
) -> DispatchJob:
    """Record that the job is running, on which node and under which run id.

    Args:
        credentials: Endpoint and headers.
        job: The claimed job, as the claim answered it.
        node: The node this run committed to.
        run_id: The fleet ledger's run id, so the queue row and this
            machine's own records name the same run.
        workers: The test workers the capacity check granted the run, which
            the queue stores so its claim reads each node and width's
            measured runs (MCPs board task 1964fc15); None, and not sent,
            for a verb no capacity check sizes.
        lease_seconds: Renewed lease.
        identity: From :func:`identity_arguments`.

    Returns:
        The updated job.

    Raises:
        AppError: Any transport or contract failure from the underlying call.
    """
    arguments: JSONObject = {
        "action": "start",
        **report_target(job),
        "node": node,
        "runId": run_id,
        "leaseSeconds": lease_seconds,
        **identity,
    }
    if workers is not None:
        arguments["workers"] = workers
    return decode_reported(
        call_mcp_tool(_test_hooks.http_post, credentials, "dispatch_report", arguments)
    )


def report_progress(
    credentials: McpCredentials,
    *,
    job: DispatchJob,
    note: str,
    lease_seconds: int,
    identity: JSONObject,
) -> DispatchJob:
    """Renew a running job's lease with a progress note.

    The node lane's collect pass calls this on every job it holds that is
    still running (MCPs board task fd5cabfa): a suite that outlives the
    claim's lease would otherwise be handed to a second node while the first
    was still writing, and the lease is renewed by the runner that can see
    the run rather than sized in advance for the slowest node.

    Args:
        credentials: Endpoint and headers.
        job: The running job, as the queue last answered it.
        note: One line of progress for the trail.
        lease_seconds: Renewed lease.
        identity: From :func:`identity_arguments`.

    Returns:
        The updated job.

    Raises:
        AppError: Any transport or contract failure from the underlying call.
    """
    arguments: JSONObject = {
        "action": "progress",
        **report_target(job),
        "note": note,
        "leaseSeconds": lease_seconds,
        **identity,
    }
    return decode_reported(
        call_mcp_tool(_test_hooks.http_post, credentials, "dispatch_report", arguments)
    )


def report_close(
    credentials: McpCredentials,
    *,
    job: DispatchJob,
    status: ClosingStatus,
    exit_code: int | None,
    detail: str,
    result: JSONObject | None,
    identity: JSONObject,
) -> DispatchJob:
    """Report a job's result.

    ``exit_code`` must agree with ``status`` and the queue refuses the pair if
    it does not -- ``passed`` needs 0, ``failed`` needs non-zero, ``refused``
    needs none. That is not a rule this function softens: a runner that got it
    wrong should hear about it here rather than store a wrong answer. A
    check's typed ``result`` (:func:`fleet.core.check_result.encode_check_result`)
    is stored in the close's own transaction (MCPs board task 601eef87), so a
    result the queue refuses leaves the job running and the settle reports
    it again.

    Args:
        credentials: Endpoint and headers.
        job: The claimed job, as the queue last answered it.
        status: ``passed``, ``failed`` or ``refused``.
        exit_code: The command's exit code, or None when it never ran.
        detail: One line the submitter will read.
        result: A check's typed result, or None for a job that is no check
            or never ran.
        identity: From :func:`identity_arguments`.

    Returns:
        The closed job.

    Raises:
        AppError: Any transport or contract failure from the underlying call,
            including the queue refusing an inconsistent status/exit pair or
            the result.
    """
    arguments: JSONObject = {
        "action": "close",
        **report_target(job),
        "status": status.value,
        "detail": detail,
        **identity,
    }
    if exit_code is not None:
        arguments["exitCode"] = exit_code
    if result is not None:
        arguments["result"] = result
    return decode_reported(
        call_mcp_tool(_test_hooks.http_post, credentials, "dispatch_report", arguments)
    )


def report_inspected(
    credentials: McpCredentials,
    *,
    job: DispatchJob,
    inspection: JSONObject,
    identity: JSONObject,
) -> DispatchJob:
    """Close an inspect job with the inspection its probe answered.

    The queue closes the job and records the inspection in one transaction
    (MCPs mig 987, ``dispatch_report``'s ``inspected``): ``passed`` when the
    probe exited 0, ``failed`` otherwise, so this report names no status of
    its own. The inspection is the line fleet-mcp's inspect CLI printed, in
    the shape the tool's field validates; it is passed on unread, so this
    runner holds no second copy of that shape.

    Args:
        credentials: Endpoint and headers.
        job: The claimed inspect job, as the queue last answered it.
        inspection: The inspection object the CLI printed.
        identity: From :func:`identity_arguments`.

    Returns:
        The closed job.

    Raises:
        AppError: Any transport or contract failure from the underlying call,
            including the queue refusing an inspection out of its shape.
    """
    return decode_reported(
        call_mcp_tool(
            _test_hooks.http_post,
            credentials,
            "dispatch_report",
            {
                "action": "inspected",
                **report_target(job),
                "inspection": inspection,
                **identity,
            },
        )
    )


def get_job(credentials: McpCredentials, *, job_id: str) -> DispatchJob:
    """Read one job as the queue holds it now.

    Args:
        credentials: Endpoint and headers.
        job_id: The job to read.

    Returns:
        The job; its trail, which ``dispatch_get`` also answers, is not read.

    Raises:
        AppError: Any transport or contract failure from the underlying call.
    """
    arguments: JSONObject = {"jobId": job_id}
    return decode_reported(
        call_mcp_tool(_test_hooks.http_post, credentials, "dispatch_get", arguments)
    )


def trail_claims(credentials: McpCredentials, *, job_id: str) -> tuple[TrailClaim, ...]:
    """Read every claim ever taken on one job, from its trail.

    Args:
        credentials: Endpoint and headers.
        job_id: The job to read.

    Returns:
        Its claims, oldest first.

    Raises:
        AppError: Any transport or contract failure from the underlying call.
    """
    arguments: JSONObject = {"jobId": job_id}
    return decode_trail_claims(
        call_mcp_tool(_test_hooks.http_post, credentials, "dispatch_get", arguments)
    )


def observe_sessions(
    credentials: McpCredentials,
    *,
    machine: str,
    observations: list[JSONValue],
    native_observations: list[JSONValue],
    identity: JSONObject,
) -> str:
    """Record one node's session records in the board's session ledger.

    The one call in this module that goes to the TASKBOARD rather than the
    dispatch queue: ``task_session_observe`` lives beside the board's other
    ``task_*`` tools, so ``credentials`` here are the board's (see
    :func:`board_watch.config.load_credentials`), not the queue's.

    Args:
        credentials: The board's endpoint and headers.
        machine: The node's machine id in the harness's ``pidDomain``
            spelling, ``linux:serendipity``.
        observations: Every record read from the node, already in the tool's
            wire shape.
        identity: From :func:`identity_arguments`.

    Returns:
        The tool's rendered line, which names what the pass wrote.

    Raises:
        AppError: Any transport or contract failure from the underlying call.
    """
    arguments: JSONObject = {
        "machine": machine,
        "observations": observations,
        "nativeObservations": native_observations,
        **identity,
    }
    return call_mcp_tool(_test_hooks.http_post, credentials, "task_session_observe", arguments)


def observe_refusal(
    credentials: McpCredentials,
    *,
    machine: str,
    code: FleetErrorCode,
    detail: str,
    identity: JSONObject,
) -> str:
    """Record on the board that one node could not be observed, and why.

    The same ``task_session_observe`` call as :func:`observe_sessions`,
    carrying a ``refusal`` and no records (MCPs board task 56fee128). The
    board records the machine's refusal watermark and nothing else: no
    sighting, no state derivation and no pass watermark, so none of the
    machine's sessions reads as departed, and the ledger's coverage shows
    the machine as not observed with this code and reason until a newer
    pass.

    Args:
        credentials: The board's endpoint and headers.
        machine: The node's ledger machine key, ``linux:demure``.
        code: Why it was not observed, ``SESSION_RECORD_UNREADABLE``,
            ``SESSION_MACHINE_MISMATCH``, ``NODE_UNREACHABLE`` or
            ``DISPATCH_FAILED``.
        detail: The runner's own sentence for it.
        identity: From :func:`identity_arguments`.

    Returns:
        The tool's rendered line, which names the refusal and the pass that
        still stands.

    Raises:
        AppError: Any transport or contract failure from the underlying call.
    """
    refusal: JSONObject = {"code": code.value, "detail": detail}
    arguments: JSONObject = {
        "machine": machine,
        "observations": [],
        "refusal": refusal,
        **identity,
    }
    return call_mcp_tool(_test_hooks.http_post, credentials, "task_session_observe", arguments)


#: The room each runner registers in with its check-in: the board's reserved
#: room for standing services, where a board-level checkin lands by default,
#: since MCPs board task c4cb0276 retired the static room fleet, which the
#: board has refused with TASK_ROOM_UNKNOWN since 2026-12-08 (MCPs board
#: task 70155f6b). A job's outcome is the queue's close to post (MCPs board
#: task 52017b1e).
RUNNER_ROOM: Final = "events"

#: What a runner tells the ledger it is, on its registering check-in.
RUNNER_HARNESS: Final = "fleet-agent"

#: The flag that makes a runner's tick post its registering check-in and
#: claim nothing, on the hub runner and on every node runner alike.
ANNOUNCE_FLAG: Final = "--announce"


def announce(
    credentials: McpCredentials,
    *,
    machine: str,
    body: str,
    identity: JSONObject,
) -> str:
    """Register this runner on the board's session ledger with a check-in.

    A runner posts verdicts under its own label, and the board binds work
    only to a session it has ledgered (MCPs mig 530). The hub's sessions
    are registered by the session-ledger hook; a runner has no hook, so it
    registers itself once, at registration time, with the harness it is.

    Args:
        credentials: The board's endpoint and headers.
        machine: ``<platform>:<hostname>`` in the harness's spelling.
        body: What the check-in says.
        identity: From :func:`identity_arguments`, the runner's own.

    Returns:
        The tool's rendered answer.

    Raises:
        AppError: Any transport or contract failure from the underlying call.
    """
    arguments: JSONObject = {
        "kind": "checkin",
        "harness": RUNNER_HARNESS,
        "machine": machine,
        "room": RUNNER_ROOM,
        "body": body,
        **identity,
    }
    return call_mcp_tool(_test_hooks.http_post, credentials, "task_post", arguments)


__all__ = [
    "ANNOUNCE_FLAG",
    "API_KEY_VARIABLE",
    "RUNNER_HARNESS",
    "RUNNER_ROOM",
    "TENANT_ID_VARIABLE",
    "URL_VARIABLE",
    "announce",
    "claim_next",
    "get_job",
    "identity_arguments",
    "load_credentials",
    "observe_refusal",
    "observe_sessions",
    "report_close",
    "report_inspected",
    "report_progress",
    "report_start",
    "report_target",
    "trail_claims",
]
