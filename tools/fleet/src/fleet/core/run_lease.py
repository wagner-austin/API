"""Taking a dispatch's lease, and giving it back when the dispatch never ran.

THE LEASE IS THE FIRST STEP OF A DISPATCH AND THE ONLY ONE THAT OUTLIVES A
FAILURE. :func:`fleet.core.dispatch.launch` stages, sends and starts the build
after the lease is held, and the ledger row that makes a run count against its
node is written only once the build has launched. So a dispatch that fails in
staging or launch leaves exactly one thing behind: its lease. Before this
module, nothing gave that lease back, so it stood for the project's whole
lease length (measured 2026-09-26, MCPs board task e12affc5): job 4d8b28a9 for
MCPs/packages/session-audit was refused on serendipity with ``NODE_UNREACHABLE``
while its payload was being sent, and the resubmission one minute later, job
7143a25e, was claimed by serendipity again and refused ``LEASE_HELD`` with
793 s of the dead run's lease remaining.

WHY :func:`take` AND :func:`abandon` ARE SEPARATE CALLS AND NOT A ``finally``.
Only a lease this dispatch acquired may be given back. A ``LEASE_HELD``
refusal out of :func:`take` means another dispatch holds the project, and
releasing the project's lease there would hand that run's environment to the
next claim. The caller that holds the :class:`~fleet.contracts.lease.Lease`
this module returned is the one place that knows it acquired it.

The feed gets the terminal ``refused`` event here too, so a subscriber that
read ``leased`` for the run reads its end rather than a run that never
reports again.

ON THE NODE, IT LEAVES WHAT IT STAGED. :func:`take` records the run's retire
owed beside the lease, so the next collect pass after :func:`abandon` gives
the lease back retires the run's directory and its staging directory as it
retires a settled run's (:mod:`fleet.core.retire_owed`, MCPs board task
3d9eec0d), and so does the first pass after the lease of a launch whose
runner ended has lapsed.
"""

from __future__ import annotations

import math
import pathlib
from collections.abc import Mapping

from fleet.contracts.feed import FeedEvent, FeedKind
from fleet.contracts.host_target import HostTarget
from fleet.contracts.lease import Lease
from fleet.contracts.project import ProjectConfig, lease_seconds
from fleet.contracts.resources import companion_names, scoped
from fleet.core import _test_hooks, leases, records, retire_owed

#: How much longer than its estimate a dispatch may hold its lease.
#:
#: Two rather than a tighter figure because the estimate comes from whichever
#: machine last ran the suite, and this fleet's nodes differ by more than a
#: factor of two in free memory -- so a run on the smallest node legitimately
#: takes far longer than one on the largest. A lease that expired underneath a
#: healthy run would hand its environment to a second dispatch, which is the
#: corruption the lease exists to prevent, reintroduced by its own timeout.
LEASE_SLACK = 2.0


def run_id_for(project: str, *, node: str, started_unix: int) -> str:
    """Name a dispatch.

    Derived rather than random, so the identifier a person reads names the
    thing it identifies. The project's slashes become hyphens because the id
    is used as a directory name on the node.

    THE NODE IS PART OF THE NAME because the run id is the ledger's identity
    for a dispatch (:func:`fleet.core.records.latest_rows` keeps one row per
    run id) and every node's runner ticks on the same wall-clock second. With
    project and second alone, lavender and serendipity both named their
    MCPs/mcp-shared runs ``MCPs-mcp-shared-1790638395`` on 2026-09-28 (MCPs
    board task 97c2adad): the two dispatches collapsed into one ledger row,
    serendipity's runner settled and retired lavender's run, and its own
    passing check was left on the queue as running. Project, node and second
    are enough: :func:`take` holds one lease per project per node, and a
    launched run cannot start and end inside one second.

    Args:
        project: Repo-relative project path.
        node: The workspace name of the node it is dispatched to.
        started_unix: When the dispatch began.

    Returns:
        The run id.
    """
    return f"{project.replace('/', '-')}-{node}-{started_unix}"


def check_window(plan: ProjectConfig) -> int:
    """How long a check of one project holds its lease.

    Args:
        plan: The project, whose expected duration sizes the window.

    Returns:
        :data:`LEASE_SLACK` times the estimate, in whole seconds
        (:func:`fleet.contracts.project.lease_seconds`).
    """
    return lease_seconds(plan, slack=LEASE_SLACK)


def host_target_window(host_target: HostTarget) -> int:
    """How long a run of a project's host target holds its lease.

    Sized from the target's own deadline, not the project's check estimate:
    osrs-lab's manual-desktop declares a ten-minute check while its update
    target runs recorder-release's whole check before installing (MCPs board
    task 57791f39). :data:`LEASE_SLACK` over the deadline covers the stage
    before make starts and the retire after it ends, so the lease outlives
    the run and no collect pass retires its tree under it.

    Args:
        host_target: The declared host target.

    Returns:
        :data:`LEASE_SLACK` times its deadline, in whole seconds.
    """
    return math.ceil(host_target["deadline_seconds"] * LEASE_SLACK)


def open_lease(
    *,
    node: str,
    project: str,
    run_id: str,
    agent: str,
    session_id: str,
    plan: ProjectConfig,
    window_seconds: int,
    node_local: tuple[str, ...],
    now_unix: int,
) -> Lease:
    """Build the claim a dispatch will hold for its run.

    Args:
        node: The node's workspace name.
        project: Repo-relative project path.
        run_id: The dispatch.
        agent: Board label of the dispatching session.
        session_id: That session's UUID.
        plan: The project, whose exclusive resources the lease holds.
        window_seconds: How long the lease is held: :func:`check_window` for
            a check, :func:`host_target_window` for a host target.
        node_local: The workspace's node-local resource names, which the
            lease holds as this node's copy
            (:func:`fleet.contracts.resources.scoped`).
        now_unix: Current time, whole seconds since the epoch.

    Returns:
        The lease, held for the window and carrying whatever exclusive
        resources the project declared. Read from the plan rather than
        passed separately, so a caller cannot dispatch a project while
        forgetting what it contends for.
    """
    return Lease(
        node=node,
        project=project,
        run_id=run_id,
        agent=agent,
        session_id=session_id,
        acquired_unix=now_unix,
        expires_unix=now_unix + window_seconds,
        resources=held_names(plan, node=node, node_local=node_local),
    )


def held_names(plan: ProjectConfig, *, node: str, node_local: tuple[str, ...]) -> tuple[str, ...]:
    """Name everything a dispatch of one project to one node holds while it runs.

    The resources it declares, each at its scope, then the companion
    directories it stages there (:func:`fleet.contracts.resources.companion_names`),
    so the lease and the runner's question before it claims ask about the same
    names.

    Args:
        plan: The project.
        node: The workspace name of the node it is dispatched to.
        node_local: The workspace's node-local resource names.

    Returns:
        The declared names, then one per companion; no companion names for a
        project with no source or no companions.
    """
    source = plan["source"]
    directories = () if source is None else tuple(c["directory"] for c in source["companions"])
    return scoped(plan["exclusive_resources"], node=node, node_local=node_local) + companion_names(
        directories, node=node
    )


def held_on_node(
    leases_path: pathlib.Path,
    *,
    node: str,
    names: tuple[str, ...],
    projects: Mapping[str, ProjectConfig],
    project_of: Mapping[str, str],
    node_local: tuple[str, ...],
) -> tuple[str, ...]:
    """The candidates among ``names`` that :func:`take` would refuse on one node now.

    A RUNNER ASKS THIS BEFORE IT CLAIMS (MCPs board task 939ec5c7). Once a
    node runs several jobs at once, the projects it fits by capacity include
    one already running on it, whose lease :func:`take` refuses
    ``LEASE_HELD``, every project declaring a node-local resource another
    run there holds (every testdb project, until each run got its own
    database, MCPs board task f50e40ea), and every project staging a
    companion while another run there stages the same one (both
    ``RESOURCE_HELD``). A claimed job refused for any of these is
    closed for good, so the runner leaves these out of the projects it hands
    the queue, and the job waits for another node or a later tick instead.

    The same two questions :func:`fleet.core.leases.acquire` asks, through
    the same functions, so this answer and the refusal cannot disagree.

    Args:
        leases_path: The lease file.
        node: The node's workspace name.
        names: The candidates to ask about, each a key of ``projects`` and of
            ``project_of``: a registered project's name or a queued spec's
            digest (MCPs board task 30ca8546).
        projects: Each candidate's plan, for its declared resources.
        project_of: Each candidate's project, whose lease its run takes, so a
            spec of a project running on the node is held as that project is.
        node_local: The workspace's node-local resource names.

    Returns:
        The held ones, in the order given; empty when none is.
    """
    now_unix = _test_hooks.now()
    return tuple(
        name
        for name in names
        if leases.find_holder(leases_path, node=node, project=project_of[name], now_unix=now_unix)
        is not None
        or leases.contended_by(
            leases_path,
            wanted=held_names(projects[name], node=node, node_local=node_local),
            now_unix=now_unix,
        )
        is not None
    )


def emit(
    feed_path: pathlib.Path,
    *,
    run_id: str,
    node: str,
    project: str,
    kind: FeedKind,
    detail: str,
    now_unix: int,
) -> None:
    """Append one event to the stream subscribers tail.

    It takes the three identifying strings rather than a
    :class:`~fleet.contracts.lease.Lease`, because a lease is not what an
    event is about: the terminal events are emitted when a run is CLOSED, at
    which point the caller may hold a ledger row and no lease at all. Naming
    the fields is what lets both callers use the one function.

    Args:
        feed_path: The feed file.
        run_id: The dispatch the event belongs to.
        node: Its node's workspace name.
        project: Repo-relative project path.
        kind: What happened. Typed as the enum rather than a string, so a
            kind that does not exist is a type error here rather than a
            decode failure in whoever reads the feed next.
        detail: Human-readable specifics.
        now_unix: Current time, whole seconds since the epoch.
    """
    records.append_feed(
        feed_path,
        FeedEvent(
            at_unix=now_unix,
            run_id=run_id,
            node=node,
            project=project,
            kind=kind,
            detail=detail,
        ),
    )


def take(
    loaded_leases: pathlib.Path,
    loaded_feed: pathlib.Path,
    loaded_retires: pathlib.Path,
    *,
    node_name: str,
    project: str,
    plan: ProjectConfig,
    window_seconds: int,
    workers: int,
    agent: str,
    session_id: str,
    node_local: tuple[str, ...],
) -> Lease:
    """Name the dispatch, acquire its lease, record its retire owed, and announce it on the feed.

    The retire is owed from the lease, before anything is staged, so a run
    that never settles is retired by a later collect pass rather than left
    on its node (:mod:`fleet.core.retire_owed`, MCPs board task 3d9eec0d).

    Args:
        loaded_leases: The lease file.
        loaded_feed: The feed file.
        loaded_retires: The retire record file.
        node_name: The node's workspace name.
        project: Repo-relative project path.
        plan: The project's declaration.
        window_seconds: How long the lease is held (:func:`open_lease`).
        workers: Workers granted, the check's or the host target's, for the
            feed line.
        agent: Board label of the dispatching session.
        session_id: That session's UUID.
        node_local: The workspace's node-local resource names.

    Returns:
        The lease now held, which names the run.

    Raises:
        AppError: With ``LEASE_HELD`` when another dispatch holds this
            project on this node, or one of its declared resources anywhere.
            Nothing was acquired then, so there is nothing to abandon.
    """
    now_unix = _test_hooks.now()
    lease = open_lease(
        node=node_name,
        project=project,
        run_id=run_id_for(project, node=node_name, started_unix=now_unix),
        agent=agent,
        session_id=session_id,
        plan=plan,
        window_seconds=window_seconds,
        node_local=node_local,
        now_unix=now_unix,
    )
    leases.acquire(loaded_leases, lease, now_unix=now_unix)
    retire_owed.owe(loaded_retires, alias=node_name, run_id=lease["run_id"])
    emit(
        loaded_feed,
        run_id=lease["run_id"],
        node=node_name,
        project=project,
        kind=FeedKind.LEASED,
        detail=f"{workers} worker(s)",
        now_unix=now_unix,
    )
    return lease


def abandon(
    loaded_leases: pathlib.Path,
    loaded_feed: pathlib.Path,
    *,
    lease: Lease,
    detail: str,
) -> str:
    """End a dispatch that took its lease and never launched.

    The feed line comes first and the lease goes last, the order
    :func:`fleet.core.dispatch.finish` uses and for its reason: a failure
    between the two leaves the lease held, which expires on its own, rather
    than a free environment with no record of why.

    There is no ledger row to close. The ledger records a run once its build
    has launched (:func:`fleet.core.dispatch.launch`), so a dispatch that
    failed before that never counted against its node.

    Args:
        loaded_leases: The lease file.
        loaded_feed: The feed file.
        lease: The lease :func:`take` returned for this dispatch.
        detail: The ``CODE: message`` of the failure that ended it.

    Returns:
        What became of the lease, as a sentence for a log line. It has lapsed
        only when staging outlasted the whole lease window.
    """
    now_unix = _test_hooks.now()
    emit(
        loaded_feed,
        run_id=lease["run_id"],
        node=lease["node"],
        project=lease["project"],
        kind=FeedKind.REFUSED,
        detail=detail,
        now_unix=now_unix,
    )
    return leases.release_if_held(loaded_leases, run_id=lease["run_id"], now_unix=now_unix)


__all__ = [
    "LEASE_SLACK",
    "abandon",
    "check_window",
    "emit",
    "held_names",
    "held_on_node",
    "host_target_window",
    "open_lease",
    "run_id_for",
    "take",
]
