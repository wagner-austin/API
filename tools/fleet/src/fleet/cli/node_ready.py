"""Whether a node runner may claim this tick, and the tags it claims with.

Lifted out of :mod:`fleet.cli.node_agent`, which runs the tick, because the
gate grew a second product (MCPs board task 939ec5c7): besides the node's
measured state it returns the tags the runner claims with, read from the
toolchain probe this gate already pays for
(:func:`fleet.contracts.detection.detected_tags`). So installing ffmpeg, a
compiler or the test database on a node makes it eligible for the jobs that
need it on its next tick with no file edited, a node without one takes every
other job instead of claiming nothing, and how the declaration differs from
the answer is logged every tick (:func:`fleet.contracts.detection.tag_drift`).

THE TOOLCHAIN IS ASKED BEFORE THE ROOM. Which projects a runner could take
depends on its tags, and the room check sizes the smallest of them, so the
tags are read first; the cost is one probe on a tick that finds no room.

EVERY ANSWER CARRIES THE TICK (A4). Whichever gate closes, the runner
records what it found, its tags, its load, the projects it fits and the
verdict, as its row on the queue (:mod:`fleet.core.tick_report`), so the
line this module logs is also the line ``fleet_status`` shows beside the
node.

A SERVED PROJECT IS OFFERED ONLY ONCE ITS HOST RUNS WHAT IT WOULD CHECK (MCPs
board task 8cc767c5). The caller's ``withhold`` names each served project of
the fits that the node may not take now, and why
(:func:`fleet.cli.node_served.withheld`), and it is left out like a project
a lease holds, so a served lane never waits inside its budgeted unit for its
host's deploy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from platform_core.logging import get_logger
from typing_extensions import TypedDict

from fleet.cli import _config
from fleet.contracts.build_store import store_projects, tick_prepare
from fleet.contracts.detection import detected_tags, tag_drift
from fleet.contracts.dispatch import DispatchJob
from fleet.contracts.host_claim import LaunchingPlan
from fleet.contracts.node import LiveLoad, NodeConfig, NodeState
from fleet.contracts.project import ProjectConfig
from fleet.contracts.runner_tick import RunnerTick, TickLoad
from fleet.contracts.tags import NodeTag
from fleet.contracts.toolchain import ToolReport
from fleet.contracts.width_offer import WidthOffer
from fleet.contracts.workspace import FleetWorkspace
from fleet.core import capacity, capacity_width, probe, records, run_lease, toolchain
from fleet.core.spec_plans import SpecCandidate

_log = get_logger(__name__)


class Withhold(Protocol):
    """What the gate asks of the projects a node fits."""

    def __call__(self, *, fits: Sequence[str]) -> Mapping[str, str]:
        """Name each of ``fits`` the node leaves out now, with why.

        Args:
            fits: The projects the node fits and no lease holds.

        Returns:
            Each one left out, and why.
        """


class Ready(TypedDict):
    """A node that may claim this tick.

    Attributes:
        state: What it reported when probed this tick.
        tags: The tags its runner claims with: every one its toolchain
            probe found this tick.
        fits: The claim keys it could launch now
            (:func:`fleet.core.capacity.fitting_projects`): each registered
            project's name and each queued project spec's digest
            (:func:`fleet.contracts.dispatch.claim_key`, MCPs board task
            30ca8546), which its claim names so the queue offers it nothing
            it would refuse. Never empty: a node that fits none claims nothing.
        specs: The project of each spec digest among ``fits``, which the
            claim names as ``specs`` rather than ``projects``.
        plans: The plan of each of ``fits``, by its key.
        widths: Current grants for ``fits`` plus GPU offers feasible once
            live bookings drain. Only ``fits`` permits launch; the extra
            offers let the queue leave capacity free without claiming the
            waiting job (MCPs board task 846224e6). Narrowed while
            ``waiting`` is above 0 (:func:`fleet.core.capacity_width.narrowed`).
        waiting: How many other checks the node fits would still wait once
            its claim takes one (:func:`fleet.core.capacity_width.waiting`),
            which narrows both the offers and the claimed job's grant
            (MCPs board task d8716b63).
    """

    state: NodeState
    tags: frozenset[NodeTag]
    fits: tuple[str, ...]
    specs: Mapping[str, str]
    plans: Mapping[str, ProjectConfig]
    widths: tuple[WidthOffer, ...]
    waiting: int


class Gate(TypedDict):
    """What the gate decided, and the tick to record for it.

    Attributes:
        ready: The node's state, tags and fits when it may claim, else None.
        tick: What this tick found, with the verdict of the gate that closed,
            or for a ready node ``claiming`` set and a verdict the claim
            replaces once it has asked the queue.
    """

    ready: Ready | None
    tick: RunnerTick


def ready_state(
    loaded: _config.LoadedWorkspace,
    *,
    alias: str,
    node: NodeConfig,
    launching: LiveLoad,
    launching_plans: Sequence[LaunchingPlan],
    specs: Mapping[str, SpecCandidate],
    withhold: Withhold,
    queued: Sequence[DispatchJob],
) -> Gate:
    """Ask the node, in order, whether it may claim at all this tick.

    Args:
        loaded: The workspace and its resolved record paths.
        alias: This node's workspace name.
        node: Its declaration.
        launching: What this runner's launches under way were granted, which
            the room is charged with beside the ledger's live runs, since no
            ledger row names them yet (:mod:`fleet.cli.node_launch`).
        launching_plans: Their projects, whose leases they will take, and
            plans, whose declared resources are reserved before then.
        specs: The queued project specs this runner may fit, by digest
            (:func:`fleet.core.spec_plans.spec_candidates`), fitted beside
            the registered projects (MCPs board task 30ca8546).
        withhold: Names each project the node fits that it leaves out now,
            with why: a served project whose host does not yet run what its
            queued jobs check (:func:`fleet.cli.node_served.withheld`).
        queued: The queued jobs naming this node or none that are still
            unclaimed, which size the grants (``Ready.waiting``).

    Returns:
        The gate. ``ready`` carries the node's measured state and claim tags
        when it is enabled (a stale task for a retired node asks nothing),
        answered, has every required tool and has room; otherwise it is
        None, with the gate that closed and its reason logged and carried as
        the tick's verdict. A tagged tool the node lacks, and a declaration
        its probe contradicts, close no gate: each is logged and the runner
        claims with what the probe found.
    """
    if not node["enabled"]:
        verdict = f"is disabled in registry/machines/{alias}.json; claiming nothing"
        return closed(alias, None, verdict)
    recorded = records.live_load(loaded.ledger, node=alias, plan_of=loaded.run_plan)
    live = LiveLoad(
        runs=recorded["runs"] + launching["runs"],
        workers=recorded["workers"] + launching["workers"],
        cores=recorded["cores"] + launching["cores"],
        ram_gb=recorded["ram_gb"] + launching["ram_gb"],
    )
    # The probes' scripts are named for this runner's node, the writer
    # :func:`fleet.core.names.capacity_probe_stem` keeps apart from every
    # other caller's.
    probed = probe.attempt_probe(node, live=live, writer=alias)
    state = probed["state"]
    if state is None:
        return closed(alias, None, f"did not answer; claiming nothing: {probed['reason']}")
    load = tick_load(state, loaded.workspace, specs)
    answered = toolchain.attempt_toolchain(node, writer=alias)
    if not isinstance(answered, tuple):
        return closed(
            alias,
            load,
            "did not answer the toolchain probe; claiming nothing: "
            f"{answered['code']}: {answered['message']}",
        )
    gap = toolchain.readiness_gap(alias, node, answered)
    if gap is not None:
        return closed(alias, load, f"cannot build; claiming nothing: {gap.code}: {gap.message}")
    return _claimable(
        loaded,
        alias=alias,
        node=node,
        state=state,
        answered=answered,
        launching_plans=launching_plans,
        specs=specs,
        withhold=withhold,
        queued=queued,
    )


def tick_load(
    state: NodeState, workspace: FleetWorkspace, specs: Mapping[str, SpecCandidate]
) -> TickLoad:
    """Read the tick's load off a node's measured state.

    Args:
        state: What the node reported this tick.
        workspace: The registry, whose projects name the workspaces the
            node's build store holds builds of their own for.
        specs: The queued specs this runner may fit, whose projects name
            their sources' workspaces too: an MCPs service's row is in its
            manifest, not the registry (MCPs board task d01e98e2), and the
            claim's coverage reads which build each of its checks would seed.

    Returns:
        Its live runs and their workers, its free memory, the free space on
        its staging drive, its runners' action cache counts, its GPUs,
        whether it is running on its battery and what its build store holds.
    """
    sources = {name: project["source"] for name, project in workspace["projects"].items()}
    for spec in specs.values():
        sources[spec["project"]] = spec["plan"]["source"]
    named = store_projects(sources, workspace["prepare_store_remote"])
    return TickLoad(
        runs=state["live"]["runs"],
        workers=state["live"]["workers"],
        free_ram_gb=state["free_ram_gb"],
        free_disk_gb=state["free_disk_gb"],
        action_cache=state["action_cache"],
        gpus=state["gpus"],
        on_battery=state["on_battery"],
        prepare=tick_prepare(state["store"], named),
        host_environment=state["host_environment"],
    )


def closed(
    alias: str,
    load: TickLoad | None,
    verdict: str,
    *,
    tags: frozenset[NodeTag] = frozenset(),
) -> Gate:
    """Log why a node claims nothing this tick, and carry it as the tick.

    Args:
        alias: This node's workspace name.
        load: What the node holds, or None when it was not probed or did
            not answer.
        verdict: Why it claims nothing, without the node's name, which the
            log line prefixes and the tick carries as its own field.
        tags: The tags its probe detected, when the tick got that far.

    Returns:
        A gate with no ready node and the tick to record.
    """
    _log.info("%s %s", alias, verdict)
    return Gate(
        ready=None,
        tick=RunnerTick(
            node=alias,
            tags=tuple(sorted(tags)),
            fits=(),
            load=load,
            claiming=False,
            verdict=verdict,
        ),
    )


def _named(offers: tuple[WidthOffer, ...], project_of: Mapping[str, str]) -> tuple[WidthOffer, ...]:
    """Offers by project name, as ``dispatch_claim``'s ``widths`` takes them.

    Args:
        offers: Offers by claim key: a project's name or a spec's digest.
        project_of: Each key's project.

    Returns:
        One offer per project, a spec's under its project's name, the
        narrowest where one name has several, in name order.
    """
    workers: dict[str, int] = {}
    for offer in offers:
        name = project_of[offer["project"]]
        workers[name] = min(workers.get(name, offer["workers"]), offer["workers"])
    return tuple(WidthOffer(project=name, workers=workers[name]) for name in sorted(workers))


def _narrowed(
    alias: str,
    node: NodeConfig,
    candidates: Mapping[str, ProjectConfig],
    offers: tuple[WidthOffer, ...],
    *,
    others: int,
) -> tuple[WidthOffer, ...]:
    """A ready node's offers, narrowed while other checks it fits wait.

    Args:
        alias: This node's workspace name.
        node: Its declaration.
        candidates: Every plan it may fit, by claim key.
        offers: What :func:`fleet.core.capacity.assess` grants each, by key.
        others: How many other checks it fits would wait.

    Returns:
        Each offer at :func:`fleet.core.capacity_width.narrowed`'s width, the
        narrowing logged when it changed one.
    """
    narrowed = tuple(
        WidthOffer(
            project=offer["project"],
            workers=capacity_width.narrowed(
                node, candidates[offer["project"]], offer["workers"], others=others
            ),
        )
        for offer in offers
    )
    if narrowed != offers:
        _log.info(
            "%s offers at most %d worker(s) a project, or its minimum: %d other check(s) "
            "it fits wait in the queue",
            alias,
            capacity_width.NARROW_WORKERS,
            others,
        )
    return narrowed


def _claimable(
    loaded: _config.LoadedWorkspace,
    *,
    alias: str,
    node: NodeConfig,
    state: NodeState,
    answered: tuple[ToolReport, ...],
    launching_plans: Sequence[LaunchingPlan],
    specs: Mapping[str, SpecCandidate],
    withhold: Withhold,
    queued: Sequence[DispatchJob],
) -> Gate:
    """Read a ready node's claim tags and the projects it fits, or say why none.

    Every registered project is a candidate by its name and every queued
    spec by its digest (MCPs board task 30ca8546), each assessed, leased and
    narrowed by the same rules; only a registered project can be withheld,
    since only the registry declares a served lane.

    Args:
        loaded: The workspace and its resolved record paths.
        alias: This node's workspace name.
        node: Its declaration.
        state: What it reported when probed this tick.
        answered: What its toolchain probe answered, already judged ready.
        launching_plans: The projects and plans this runner's launches
            under way will lease.
        specs: The queued specs it may fit, by digest.
        withhold: Names each project left that the node leaves out now, with why.
        queued: The unclaimed queued jobs naming this node or none.

    Returns:
        The gate: the node's state, claim tags and fitting projects, less
        every one a lease on the node holds now
        (:func:`fleet.core.run_lease.held_on_node`) or a launch under way
        will, so a claim never takes a job its lease would refuse, and less
        every one ``withhold`` names; or no ready node when it has room for
        nothing, fits no project or fits only projects a lease holds or
        ``withhold`` names, with the reason logged and carried. The
        ready summary, a tagged tool it lacks and each difference from its
        declaration are logged first.
    """
    _log.info("%s toolchain ready: %s", alias, toolchain.ready_summary(answered))
    lacking = toolchain.tagged_gap(alias, answered)
    if lacking is not None:
        _log.info("%s", lacking)
    for drift in tag_drift(node, answered):
        _log.info("%s (%s) %s", alias, node["host"], drift)
    tags = detected_tags(answered)
    load = tick_load(state, loaded.workspace, specs)
    registered = loaded.workspace["projects"]
    candidates: dict[str, ProjectConfig] = {
        **registered,
        **{digest: spec["plan"] for digest, spec in specs.items()},
    }
    project_of: dict[str, str] = {
        **{name: name for name in registered},
        **{digest: spec["project"] for digest, spec in specs.items()},
    }
    full = capacity.room_for_any(node, state, tuple(candidates.values()), tags)
    if full is not None:
        return closed(alias, load, f"has room for nothing; claiming nothing: {full}", tags=tags)
    offers = capacity.fitting_projects(node, state, candidates, tags)
    roomy = tuple(offer["project"] for offer in offers)
    by_project = {
        offer["project"]: offer
        for offer in offers + capacity.draining_projects(node, state, candidates, tags, offers)
    }
    offers = tuple(by_project[name] for name in sorted(by_project))
    considered = tuple(offer["project"] for offer in offers)
    held = run_lease.held_on_node(
        loaded.leases,
        node=alias,
        names=considered,
        projects=candidates,
        project_of=project_of,
        node_local=loaded.workspace["node_local_resources"],
    )
    if held:
        _log.info(
            "%s leaves out what a lease on it holds now, which the queue keeps for another "
            "node or a later tick: %s",
            alias,
            ", ".join(held),
        )
    node_local = loaded.workspace["node_local_resources"]
    reserved = frozenset(
        resource
        for launching in launching_plans
        for resource in run_lease.held_names(launching["plan"], node=alias, node_local=node_local)
    )
    launching_projects = frozenset(launching["project"] for launching in launching_plans)
    launched_here = tuple(
        name
        for name in considered
        if project_of[name] in launching_projects
        or reserved.intersection(
            run_lease.held_names(candidates[name], node=alias, node_local=node_local)
        )
    )
    if launched_here:
        _log.info(
            "%s leaves out what it is launching now, whose lease is not yet taken: %s",
            alias,
            ", ".join(launched_here),
        )
    unleased = tuple(name for name in roomy if name not in held and name not in launched_here)
    withheld = withhold(fits=tuple(name for name in unleased if name in registered))
    for name in sorted(withheld):
        _log.info(
            "%s leaves out %s until its host runs what its queued jobs check: %s",
            alias,
            name,
            withheld[name],
        )
    fits = tuple(name for name in unleased if name not in withheld)
    if roomy and not unleased:
        return closed(
            alias,
            load,
            "has room, but every project it fits is held by a lease on it; claiming nothing",
            tags=tags,
        )
    if unleased and not fits:
        return closed(
            alias,
            load,
            "has room, but every project it fits is a served lane whose host does not yet "
            "run what its queued jobs check; claiming nothing",
            tags=tags,
        )
    if not fits:
        return closed(
            alias,
            load,
            "has room for one worker but not for any project's minimum; claiming nothing",
            tags=tags,
        )
    left_out = frozenset(held) | frozenset(launched_here) | frozenset(withheld)
    others = capacity_width.waiting(queued, fits=fits, tags=tags)
    widths = _narrowed(
        alias,
        node,
        candidates,
        tuple(offer for offer in offers if offer["project"] not in left_out),
        others=others,
    )
    fit_specs = {key: project_of[key] for key in fits if key in specs}
    return Gate(
        ready=Ready(
            state=state,
            tags=tags,
            fits=fits,
            specs=fit_specs,
            plans={key: candidates[key] for key in fits},
            widths=_named(widths, project_of),
            waiting=others,
        ),
        tick=RunnerTick(
            node=alias,
            tags=tuple(sorted(tags)),
            # The queue reads a tick's fits as project names, a spec's too.
            fits=tuple(sorted({project_of[key] for key in fits})),
            load=load,
            claiming=True,
            verdict=f"fits {len(fits)} project(s); asking the queue",
        ),
    )


__all__ = ["Gate", "Ready", "Withhold", "closed", "ready_state", "tick_load"]
