"""CLI: one serve of a node's runner on the queue's node lane.

Usage:
    fleet-node-agent --config registry --node sedona
    fleet-node-agent --config registry --node sedona --announce

A run without ``--announce`` SERVES the node until it hands over before a
fire boundary (:mod:`fleet.cli.node_serve`, MCPs board task 8993c306),
reading ``refs/fleet/rolled`` from the git checkout its records directory
is in around every claim and at each boundary, and comparing it with the
commit its registry was extracted from: once a roll moves the ref it claims
nothing more and hands over (:mod:`fleet.cli.node_roll`).

ONE RUNNER PER ENABLED NODE, ALL OF THEM ON THE HUB (MCPs board task
fd5cabfa, A1 and A5). Until this command the queue had one runner, the hub's
``fleet-agent``, claiming the oldest job once per tick whatever it was, so
nine nodes behaved as one slow node and a revive waited behind a queue of
kills. Now each enabled node in ``registry/machines`` has a runner of its own
(a job of the MCPs hub runner, ``scripts/fleet/hub-jobs.json``, since MCPs
board task b27bd34a) running this command with
``--node`` set to it, claiming from the queue's NODE lane the jobs that name it or name
no node, and only those whose required tags the node carries
(:func:`fleet.contracts.tags.node_tags`, plus the tag of every tool its
toolchain probe found this tick, :mod:`fleet.cli.node_ready`). The hub's
``fleet-agent`` keeps the
HUB lane, so the two never hold each other's work. The runners live on the
hub rather than on the nodes because the hub holds the git credentials and
the ssh keys and the tailnet policy lets nothing else reach it.

THE NODE IS PROBED BEFORE ANYTHING IS CLAIMED. A tick asks its node what it
has free first, and a node that does not answer or has room for nothing
(:func:`fleet.core.capacity.room_for_any`) claims nothing, so the job stays
in the lane for a node that can run it; the first tick of these runners
(2026-09-21T10:00:02Z) had a sleeping node take the oldest job and refuse
it while a live one found the lane empty. It then asks the node's build
toolchain (:func:`fleet.core.toolchain.readiness_gap`, MCPs board task
bad56f65), and a node missing a tool or on the wrong Python claims nothing
either, naming the tool and the command that would install it there.

WHAT A CLAIMED JOB BECOMES. The job names a project and a commit. The runner
re-checks the job's tags against the registry's declaration for the project
and judges the project's fit on the probe already taken, and hands the rest
to a launch thread beside the next claim (:mod:`fleet.cli.node_launch`, MCPs
board task 8993c306): it fetches the commit from the project's declared
remote into a bare mirror (:mod:`fleet.core.export`) BEFORE any lease is
taken, so a sha the remote has never seen is refused with nothing held, then
takes the project's lease on this node, stages ``git archive`` of the commit
through the same verified transport every dispatch uses, sends the build
script with the project's install steps and the node's caches, launches it
detached, and reports the run started. The
serve's watch, or a later serve's collect pass, collects it
(:mod:`fleet.cli.node_watch`, :mod:`fleet.cli.node_collect`): reads the result,
reads the tail of the transcript, composes the verdict
(:mod:`fleet.core.verdict`) and closes the job on both sides with it, the
queue's close posting the outcome addressed to the submitter (MCPs board
tasks 2fecad69 and 52017b1e); or stops the build, when
it runs past its lease or its queue job was cancelled under it.

THE IDENTITY IS DERIVED, NOT CONFIGURED. The label is ``fleet-node-<alias>``
and the session id is the version-5 UUID of that label, so every tick of one
node's runner is the same session on the board's ledger and ``held_by`` sees
its own claims across ticks; a fresh UUID per tick would make every tick a
stranger to the last. ``--announce`` posts the check-in that registers that
session on the ledger (MCPs mig 530), once, from the registration script.

A NODE THAT SERVES MODELS DRAINS THE MODELS LANE TOO (MCPs board task
b9235198). When its machine file declares ``models``, every fill pass first
claims and runs the model jobs naming it, and every collect pass then stops
the models idle past their span (:mod:`fleet.cli.node_models`); a node that
declares none never asks the lane.

ONE RUNNER PER NODE. A Windows node that declared ``elevated`` had a second
runner, this command with ``--elevated`` (MCPs board task a98d7083); it left
with the fleet's last Windows node (board task e705f08c).

Exits 0 whenever the agent itself worked, refused jobs and failed suites
included, for the reason :mod:`fleet.cli.agent` gives: the status is whether
THE AGENT worked, and a loop that stopped on a red build would stop on the
one condition it exists to keep reporting.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Mapping, Sequence

from board_watch import config as board_config
from platform_core import cli_args
from platform_core.cli_boundary import run_cli
from platform_core.errors import AppError
from platform_core.json_utils import JSONObject
from platform_core.logging import LogFormat, LogLevel, get_logger, setup_logging
from platform_core.mcp_client import McpCredentials
from platform_core.report_line import emit_error_line, emit_line

from fleet.cli import (
    _config,
    node_live_run,
    node_memory,
    node_models,
    node_roll,
    node_serve,
    node_serve_claim,
    node_served,
    node_watch,
)
from fleet.cli.job_close import refuse
from fleet.cli.node_claim import ask_queue
from fleet.cli.node_collect import collect_pass
from fleet.cli.node_launch import Launcher
from fleet.cli.node_prepare import admit
from fleet.cli.node_ready import Ready, ready_state
from fleet.cli.node_roll import RollGuard
from fleet.cli.node_settle import require_sha
from fleet.contracts.dispatch import DispatchJob
from fleet.contracts.node import NodeConfig
from fleet.contracts.tags import node_tags
from fleet.contracts.workspace import require_node
from fleet.core import (
    _test_hooks,
    host_claims,
    names,
    queue,
    queue_specs,
    rolled,
    spec_plans,
    tick_report,
)
from fleet.core.spec_plans import SpecCandidate

_log = get_logger(__name__)

NODE_FLAG = "--node"
RECOVER_MEMORY_FLAG = "--recover-memory"

_FLAGS = (_config.CONFIG_FLAG, _config.RECORDS_FLAG, NODE_FLAG, RECOVER_MEMORY_FLAG)


def _ignore_ready(_ready: Ready | None) -> None:
    """Default readiness sink for direct claim_pass and fill_pass callers."""


def claim_pass(
    loaded: _config.LoadedWorkspace,
    credentials: McpCredentials,
    identity: JSONObject,
    *,
    alias: str,
    node: NodeConfig,
    launcher: Launcher,
    roll: RollGuard,
    queued: Sequence[DispatchJob],
    on_ready: Callable[[Ready | None], None] = _ignore_ready,
) -> str | None:
    """Take one job for this node and hand its launch off, or report why it could not.

    Args:
        loaded: The workspace and its resolved record paths.
        credentials: The queue's endpoint and headers.
        identity: This runner's identity arguments.
        alias: This node's workspace name.
        node: Its declaration.
        launcher: The serve's launches, whose grants and projects the gate
            charges to the node and which the claimed job's launch joins
            (:mod:`fleet.cli.node_launch`, MCPs board task 8993c306).
        roll: Whether ``refs/fleet/rolled`` still names the commit this
            serve runs, read just before the queue is asked and again
            just after it hands over a job (:mod:`fleet.cli.node_roll`).
        queued: The serve's latest listing of the queued jobs naming this
            node or none, less those already claimed, which narrows the
            grant while other checks wait (MCPs board task d8716b63).
        on_ready: Sink for this attempt's readiness outcome, used by a serve
            to decide whether unchanged queued jobs merit a periodic recheck
            (MCPs board task f753b495).

    THE NODE IS ASKED BEFORE THE QUEUE IS. A runner that claimed first and
    probed second took the oldest job off the lane and refused it while a
    live node beside it found nothing (:func:`fleet.core.capacity.room_for_any`
    carries the measurement), so a node that does not answer, or has room
    for nothing, claims nothing this tick and the job stays for one that
    can run it. The same holds for its TOOLCHAIN, asked before the room
    (:func:`fleet.core.toolchain.attempt_toolchain`, over the ssh account
    the build runs as): lavender claimed slime jobs d515d038 and 7235d4c4,
    staged a whole export and ran npm ci before dying at the Makefile's
    first python call (MCPs board task e62c8120), so a node missing a tool
    now logs the code, the tool and this node's install command and claims
    nothing. A TAGGED tool it lacks closes nothing: the runner claims
    without that tool's tag (:func:`fleet.cli.node_ready.ready_state`), so
    the queue keeps the jobs that need it for another node (MCPs board task
    939ec5c7).

    A HOST'S CLAIMS ARE TAKEN IN TURN (MCPs board task a85ef09e). The gate,
    the claim and the claimed job's host claim all run inside the host's
    claim turn (:func:`fleet.core.host_claims.claim_turn`), so two processes
    claiming for one host never both read the room one claim is about to
    take; on 2026-10-07 serendipity's ordinary and elevated runners did, and
    held three runs and 6 workers against its 4 cores. A host has one runner
    since the elevated one left (board task e705f08c), and the turn holds
    for any two of its processes all the same.

    Returns:
        The job id of the job claimed and handed to its launch; None when
        this node could take nothing, the ref had moved before the queue
        was asked, nothing in the lane matched it, the job it claimed was
        given back because the ref had moved by then, or the job was
        refused, here or by a launch that has already finished, which
        :func:`fill_pass` reads as the end of the pass.

    Raises:
        AppError: Only from the queue calls themselves, or a launch that has
            already finished raising one. A LOCAL refusal (an unknown
            project, tags that disagree, a project with no remote, a sha the
            remote lacks, too little capacity for the project, a held
            lease) is reported to the queue as ``refused`` with its code and
            message verbatim and does not propagate: transport, not
            recovery.
    """
    runner = names.node_runner_label(alias)
    # Read before the turn, so the host's other runner never waits on it.
    specs = spec_plans.spec_candidates(
        loaded.workspace, queue_specs.queued_specs(credentials), alias=alias
    )
    with host_claims.claim_turn(loaded.host_claims, alias=alias, runner=runner):
        return _claim_in_turn(
            loaded,
            credentials,
            identity,
            alias=alias,
            node=node,
            launcher=launcher,
            roll=roll,
            queued=queued,
            specs=specs,
            on_ready=on_ready,
        )


def _claim_in_turn(
    loaded: _config.LoadedWorkspace,
    credentials: McpCredentials,
    identity: JSONObject,
    *,
    alias: str,
    node: NodeConfig,
    launcher: Launcher,
    roll: RollGuard,
    queued: Sequence[DispatchJob],
    specs: Mapping[str, SpecCandidate],
    on_ready: Callable[[Ready | None], None],
) -> str | None:
    """The claim pass's gate and claim, run while this runner holds its host's turn.

    The gate charges every claim the host's runners have under way beside
    the ledger's live runs, and leaves out their projects
    (:func:`fleet.core.host_claims.live_claims`). It also leaves out each
    served project whose host does not yet run what its queued jobs check,
    and a served job claimed anyway is given back before anything is staged
    (:mod:`fleet.cli.node_served`, MCPs board task 8cc767c5).

    Args:
        loaded: The workspace and its resolved record paths.
        credentials: The queue's endpoint and headers.
        identity: This runner's identity arguments.
        alias: This node's workspace name.
        node: Its declaration.
        launcher: The serve's launches, which the claimed job's launch joins.
        roll: Whether the ref still names the serve's commit.
        queued: The unclaimed queued jobs naming this node or none.
        specs: The queued project specs it may fit, by digest (MCPs board
            task 30ca8546).
        on_ready: Sink for this attempt's readiness outcome.

    Returns:
        As :func:`claim_pass`.

    Raises:
        AppError: As :func:`claim_pass`.
    """
    claims = host_claims.live_claims(loaded.host_claims, alias=alias)
    gate = ready_state(
        loaded,
        alias=alias,
        node=node,
        launching=host_claims.host_load(claims),
        launching_plans=loaded.launching_plans(claims),
        specs=specs,
        withhold=functools.partial(
            node_served.withheld, loaded, credentials, alias=alias, node=node
        ),
        queued=queued,
    )
    ready = gate["ready"]
    on_ready(ready)
    if ready is None:
        tick_report.record_tick(credentials, gate["tick"], identity=identity)
        return None
    moved = roll.moved()
    if moved is not None:
        node_roll.skip_claim(credentials, identity, gate["tick"], alias=alias, moved=moved)
        return None
    probe_projects = tuple(
        key for key in ready["fits"] if ready["plans"][key]["probe_target"] is not None
    )
    job = ask_queue(
        credentials,
        identity,
        gate["tick"],
        ready,
        alias=alias,
        probe_projects=probe_projects,
    )
    if job is None:
        return None
    moved = roll.moved()
    if moved is not None:
        node_roll.give_back(credentials, job, identity, alias=alias, moved=moved)
        return None
    gap = node_served.claimed_gap(loaded, alias=alias, node=node, job=job)
    if gap is not None:
        on_ready(None)
        node_served.give_back(credentials, job, identity, alias=alias, gap=gap)
        return None
    sha = require_sha(job)
    try:
        admitted = admit(loaded, job, node=node, ready=ready)
    except AppError as refusal:
        refuse(credentials, job, identity, detail=f"{refusal.code}: {refusal.message}")
        return None
    if isinstance(admitted, str):
        refuse(credentials, job, identity, detail=admitted)
        return None
    launch = launcher.start(job, admitted=admitted, sha=sha)
    if launch.done() and launch.result() is None:
        return None
    return job["job_id"]


def fill_pass(
    loaded: _config.LoadedWorkspace,
    credentials: McpCredentials,
    identity: JSONObject,
    *,
    alias: str,
    node: NodeConfig,
    launcher: Launcher,
    roll: RollGuard,
    queued: Sequence[DispatchJob],
    on_ready: Callable[[Ready | None], None] = _ignore_ready,
) -> tuple[str, ...]:
    """Claim and launch until this node has no room or the lane nothing it fits.

    ONE CLAIM PER TICK CAPPED THE FLEET BY THE CLOCK, NOT BY MEMORY (MCPs
    board task 48842bfd): once a node's room counted every live run
    (:func:`fleet.core.capacity.assess`), a node could hold several, but a
    runner launched at most one job per three-minute tick. With 14 checks
    queued on 2026-10-03, each node took exactly one per tick, each finished
    within about a tick, and lavender-wsl ran one job at a time with 18.6 GB
    free. So after every claim the runner claims again, and every pass
    re-runs the whole gate: :func:`fleet.cli.node_ready.ready_state` re-reads
    the ledger, which already charges every run launched, adds what the
    launches still under way were granted (:mod:`fleet.cli.node_launch`),
    re-probes the node, and leaves out the projects a lease or a launch
    holds. The claim does not wait for its launch (MCPs board task 8993c306).

    A CLAIM THAT LAUNCHES NOTHING ENDS THE PASS, a refusal included, once
    the claim knows it: a refusal the claim reports, or one its launch has
    already reported. A node that stops answering while one job is being
    staged fails the next claim's probe, which closes the gate.

    Args:
        loaded: The workspace and its resolved record paths.
        credentials: The queue's endpoint and headers.
        identity: This runner's identity arguments.
        alias: This node's workspace name.
        node: Its declaration.
        launcher: The serve's launches, which hand each run to the serve's
            watch once its start is reported.
        roll: Whether the ref still names the serve's commit.
        queued: The serve's latest listing of the queued jobs naming this
            node or none; each claim is handed it less the jobs this pass
            has already claimed.
        on_ready: Sink for each claim attempt's readiness outcome.

    Returns:
        The job ids this pass claimed and handed to a launch, in order.

    Raises:
        AppError: From :func:`claim_pass`, or from a launch of an earlier
            pass that raised (:meth:`fleet.cli.node_launch.Launcher.raise_failed`).
    """
    launcher.raise_failed()
    launched: list[str] = []
    while (
        job_id := claim_pass(
            loaded,
            credentials,
            identity,
            alias=alias,
            node=node,
            launcher=launcher,
            roll=roll,
            queued=tuple(job for job in queued if job["job_id"] not in launched),
            on_ready=on_ready,
        )
    ) is not None:
        launched.append(job_id)
    _log.info("%s launched %d job(s) this pass", alias, len(launched))
    return tuple(launched)


def main(argv: Sequence[str] | None = None) -> int:
    """Serve one node: collect what finished, fill its room, watch what it
    runs, and claim what arrives, until the serve hands over
    (:mod:`fleet.cli.node_serve`).

    Args:
        argv: Command-line arguments excluding the program name.

    Returns:
        0 whenever the agent itself worked. See the module docstring.

    Raises:
        ValueError: When a flag is unknown, repeated, missing its value, or
            a required one is absent, or when a serve's ``--config`` is not
            a rolled extraction's registry
            (:func:`fleet.core.rolled.extraction_commit`): a serve compares
            the ref with the commit it runs, and a checkout's registry is
            no commit's.
        AppError: When the queue or the board cannot be reached or answered
            a shape this runner cannot read, when the node is not declared,
            or when this machine's records and the fleet disagree about a
            run.
    """
    tokens = list(argv) if argv is not None else list(sys.argv[1:])
    announce = queue.ANNOUNCE_FLAG in tokens
    remaining = [token for token in tokens if token != queue.ANNOUNCE_FLAG]
    parsed = cli_args.parse_single_flags(remaining, _FLAGS)
    loaded = _config.load_workspace(parsed)
    alias = cli_args.require_flag(parsed, NODE_FLAG)
    node = require_node(loaded.workspace, alias)
    tags = node_tags(node)
    agent, session_id = names.node_identity(alias)
    identity = queue.identity_arguments(agent, session_id, str(loaded.directory))
    recovery = parsed.get(RECOVER_MEMORY_FLAG)
    if recovery is not None:
        if announce:
            raise ValueError("--recover-memory cannot be combined with --announce")
        _log.info(
            "%s",
            node_memory.recover_memory(
                loaded, queue.load_credentials(), identity, alias=alias, job_id=recovery
            ),
        )
        return 0
    board = board_config.load_credentials()
    if announce:
        _log.info(
            "%s",
            queue.announce(
                board,
                machine=f"{sys.platform}:{_test_hooks.hostname()}",
                body=(
                    f"{agent} for {alias}: claims the queue's node lane for jobs "
                    f"naming {alias} or no node, carrying {', '.join(sorted(tags))}"
                ),
                identity=identity,
            ),
        )
        return 0
    runs = rolled.extraction_commit(loaded.registry)
    if runs is None:
        raise ValueError(
            f"{_config.CONFIG_FLAG} {loaded.registry} is not a rolled extraction's registry: a "
            f"serve claims only while {rolled.ROLLED_REF} names the commit it runs, so it is "
            "started by fleet.cli.rolled, never from a checkout"
        )
    credentials = queue.load_credentials()

    settle = functools.partial(node_watch.collect_ended, loaded, credentials, identity, agent=agent)
    watch = node_watch.RunWatch(loaded, alias=alias, node=node, settle=settle)
    launcher = Launcher(
        loaded,
        credentials,
        identity,
        alias=alias,
        node=node,
        agent=agent,
        registry_commit=runs,
        hold=watch.hold,
    )
    roll = RollGuard(runs=runs, rolled=lambda: rolled.rolled_state(loaded.directory))
    live_run_worker = node_live_run.LiveRunWorker(
        loaded, credentials, identity, alias=alias, node=node, roll=roll
    )

    queue_watch = node_serve_claim.QueueWatch(credentials, alias=alias)

    def collect() -> None:
        collect_pass(
            loaded,
            credentials,
            identity,
            agent=agent,
            alias=alias,
            holder=watch,
            launching=launcher.launching()["jobs"],
        )
        node_models.idle_pass(credentials, identity, alias=alias, node=node)

    def fill() -> None:
        live_run_worker.raise_failed()
        live_run_worker.poke()
        node_models.models_pass(credentials, identity, alias=alias, node=node)
        fill_pass(
            loaded,
            credentials,
            identity,
            alias=alias,
            node=node,
            launcher=launcher,
            roll=roll,
            queued=queue_watch.jobs(),
            on_ready=queue_watch.record_ready,
        )

    def launching() -> int:
        return launcher.launching()["load"]["runs"] + (1 if live_run_worker.busy() else 0)

    with launcher, live_run_worker:
        node_serve.serve(
            watch,
            alias=alias,
            started=_test_hooks.now(),
            serve_seconds=loaded.workspace["node_serve_seconds"],
            poll_seconds=loaded.workspace["node_poll_seconds"],
            steps=node_serve.ServeSteps(
                collect=collect,
                fill=fill,
                queued=queue_watch.queued,
                recheck_needed=queue_watch.recheck_needed,
                moved=roll.moved,
                latched=roll.latched,
                launching=launching,
                start_unreported=launcher.take_unreported,
            ),
        )
    return 0


def entrypoint() -> None:
    """Console-script entry point.

    Raises:
        SystemExit: Always, carrying :func:`main`'s exit code.
    """
    setup_logging(
        level=LogLevel.INFO,
        format_mode=LogFormat.TEXT,
        service_name="fleet-node-agent",
        instance_id=None,
        extra_fields=None,
    )
    raise SystemExit(run_cli(main, emit=emit_line, emit_error=emit_error_line))


# Without this, `python -m fleet.cli.node_agent` imports the module, runs
# nothing and exits 0, which reads as a tick that found nothing to do.
if __name__ == "__main__":
    entrypoint()


__all__ = [
    "NODE_FLAG",
    "RECOVER_MEMORY_FLAG",
    "claim_pass",
    "entrypoint",
    "fill_pass",
    "main",
]
