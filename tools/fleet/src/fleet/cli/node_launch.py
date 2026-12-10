"""Launches beside the claiming: a serving runner's claimed jobs start on a pool.

WHY (MCPs board task 8993c306). A node runner's fill pass claimed a job and
then launched it before it claimed again, and a launch is the slow half:
the commit's fetch into the hub's mirror, the archive, the staging over ssh
and the registration take 17 to 35 s for a small project on lavender-wsl
and 90 to 155 s on loki. On 2026-10-05 lavender-wsl claimed another
session's tools/hpc3 job at 08:14:44Z and launched it until 08:15:45Z, and
tools/fleet-execution-linux row 4fb00b3c, submitted at 08:14:52.8Z to a
node with room for it, was claimed only at 08:15:57Z, 64.7 s after it was
submitted. Now the claim hands the launch to :class:`Launcher`, whose pool
(:data:`LAUNCH_WORKERS`, through :data:`fleet.core._test_hooks.executor`)
runs it while the fill pass claims again.

WHAT THE CLAIM STILL DECIDES. Everything the node's room depends on: the
gate (:func:`fleet.cli.node_ready.ready_state`), the claim, and the job's
registry line, tags and grant (:func:`fleet.cli.node_prepare.admit`). A
claimed job is charged to its HOST from that moment: :meth:`Launcher.start`
writes its grant as a host claim (:mod:`fleet.core.host_claims`), which
every runner of the host adds to what the ledger's live runs hold and whose
project every gate leaves out as it leaves out a project a lease holds, so
two launches never share one project's environment and a host is never
granted more than the probe and the owner's reservation allow, whichever of
its runners claimed. Until MCPs board task a85ef09e the charge lived in this
launcher's memory, which the host's other runner, another process, could not
read. The launch removes the claim once it has ended, by which time its run
is on the ledger, which charges it from there on. The launch keeps its order
and its refusals: the commit's fetch before the lease, the lease given back
when the launch fails after it, and every local refusal reported to the
queue verbatim, but one: a node the launch could not reach gives the job
back to the queue, since nothing ran (MCPs board task ee3d6cdc).
"""

from __future__ import annotations

import shutil
import threading
from collections.abc import Callable
from concurrent.futures import Future
from types import TracebackType
from typing import Final, TypedDict

from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject
from platform_core.logging import get_logger
from platform_core.mcp_client import McpCredentials

from fleet.cli import _config
from fleet.cli.job_close import refuse
from fleet.cli.node_prepare import Admitted, Prepared, prepare
from fleet.cli.node_start import report_started
from fleet.contracts.dispatch import DispatchCommand, DispatchJob
from fleet.contracts.feed import FeedKind
from fleet.contracts.host_claim import HostClaim
from fleet.contracts.ledger import LedgerEntry
from fleet.contracts.node import LiveLoad, NodeConfig
from fleet.contracts.project import MAKE_TARGET, run_ram_gb
from fleet.core import (
    _test_hooks,
    commit_stage,
    dispatch,
    export,
    host_claims,
    image_fill,
    recipe,
    run_lease,
    spec_records,
    venv_fill,
)
from fleet.core.claim_window import CLAIM_LEASE_SECONDS
from fleet.core.queue_lost import report_lost
from fleet.core.queue_transport import unanswered

_log = get_logger(__name__)

#: How many claimed jobs a runner launches at once: more than any node's
#: room holds runs, so a launch waits for a thread only past that.
LAUNCH_WORKERS: Final = 4


class Launching(TypedDict):
    """What this runner's own launches under way hold on its node.

    The gate charges the host's claims instead, every runner's
    (:mod:`fleet.core.host_claims`); these are what this runner must wait
    for and leave alone.

    Attributes:
        load: Their grants, counted as live runs are; a serve hands over
            only once its count is zero.
        jobs: Their queue jobs, which the collect pass leaves to them.
    """

    load: LiveLoad
    jobs: frozenset[str]


class Launched(TypedDict):
    """What a claimed job's launch did.

    Attributes:
        row: The running ledger row, or None when nothing was launched.
        unreachable: When nothing was, whether the node could not be reached
            (``NODE_UNREACHABLE``), which gives the job back to the queue
            (:meth:`Launcher._launch_row`); any other refusal refuses it.
        detail: When nothing was, the ``CODE: message`` line the queue and
            the feed read; empty for a launch.
    """

    row: LedgerEntry | None
    unreachable: bool
    detail: str


def _unlaunched(refusal: AppError[FleetErrorCode]) -> Launched:
    """What a launch's refusal tells the queue.

    Args:
        refusal: The error that ended the launch.

    Returns:
        No row, whether it was the node's transport, and the line naming it.
    """
    return Launched(
        row=None,
        unreachable=refusal.code is FleetErrorCode.NODE_UNREACHABLE,
        detail=f"{refusal.code}: {refusal.message}",
    )


class _InFlight(TypedDict):
    """One claimed job whose launch is under way.

    Attributes:
        project: Its project.
        workers: Its grant.
        cores: The cores those workers occupy.
        ram_gb: What those workers may hold.
    """

    project: str
    workers: int
    cores: int
    ram_gb: float


def launch_claimed(
    loaded: _config.LoadedWorkspace,
    job: DispatchJob,
    *,
    alias: str,
    node: NodeConfig,
    prepared: Prepared,
    stage_tree: dispatch.TreeStager,
    registry_commit: str,
    sha: str,
) -> Launched:
    """Take the project's lease on this node and launch the job under it.

    GUARDED LIKE ``prepare``, because a fault here is otherwise reported
    NOWHERE: there is no failed feed row on this path, so an AppError out of
    staging ended the tick and left the queue row in status claimed until its
    lease ran out, an hour later, with no reason recorded anywhere a waiting
    session could read. Measured 2026-09-24 (board task 1e57ebe5): two jobs
    sat exactly that way for 32 and 14 minutes.

    A FAILURE AFTER THE LEASE GIVES THE LEASE BACK before the refusal, or the
    resubmission the refusal invites bounces off it: MCPs board task
    e12affc5, where job 7143a25e was refused ``LEASE_HELD`` by the dead run
    of job 4d8b28a9 with 793 s of its lease left. A ``LEASE_HELD`` out of the
    lease itself gives nothing back, because that lease is another run's
    (:mod:`fleet.core.run_lease`). What it staged is owed a retire from the
    lease on, which the next collect pass sends once the lease is back
    (:mod:`fleet.core.retire_owed`, MCPs board task 3d9eec0d).

    A SHARED VIRTUALENV IS FILLED BEFORE THE LEASE (MCPs board task
    1123a7e6): the job's lock is installed on the node outside its check's
    budget and while its project's exclusive resources stay free
    (:mod:`fleet.core.venv_fill`), and so are the Dockerfile stages its
    suites build (:mod:`fleet.core.image_fill`, MCPs board task 9c6ee77d).
    A fill refused is refused as the lease is, and the feed's staged lines
    for the run name what each did.

    Args:
        loaded: The workspace and its resolved record paths.
        job: The claimed job.
        alias: This node's workspace name.
        node: Its declaration.
        prepared: What :func:`fleet.cli.node_prepare.prepare` resolved for the job.
        stage_tree: Stages the job's commit once the lease is held.
        registry_commit: The rolled commit ``loaded`` was extracted from.
        sha: The job's commit, in ``prepared``'s mirror.

    Returns:
        The running ledger row, or why nothing was launched.
    """
    try:
        filled = venv_fill.fill(
            node["host"],
            stage_root=node["stage_root"],
            job_id=job["job_id"],
            plan=prepared["plan"],
            source=prepared["source"],
            mirror=prepared["mirror"],
            sha=sha,
        )
        built = image_fill.fill(
            node["host"],
            stage_root=node["stage_root"],
            job_id=job["job_id"],
            plan=prepared["plan"],
            mirror=prepared["mirror"],
            sha=sha,
        )
        lease = run_lease.take(
            loaded.leases,
            loaded.feed,
            loaded.retires,
            node_name=alias,
            project=job["project"],
            plan=prepared["plan"],
            window_seconds=run_lease.check_window(prepared["plan"]),
            workers=prepared["workers"],
            agent=job["submitted_by"],
            session_id=job["session_id"],
            node_local=loaded.workspace["node_local_resources"],
        )
    except AppError as refusal:
        return _unlaunched(refusal)
    for said in (filled, built):
        if said is not None:
            run_lease.emit(
                loaded.feed,
                run_id=lease["run_id"],
                node=alias,
                project=job["project"],
                kind=FeedKind.STAGED,
                detail=said,
                now_unix=_test_hooks.now(),
            )
    is_probe = job["command"] is DispatchCommand.PROBE
    make_target = (
        prepared["plan"]["probe_target"]
        if is_probe and prepared["plan"]["probe_target"] is not None
        else MAKE_TARGET
    )
    test_filter = job["test_filter"] if is_probe else None
    # Kept before the running row is written, so no reader of the row misses its plan.
    run_spec = spec_records.run_holder(lease["run_id"])
    spec_records.keep(loaded.run_specs, run_spec, job["project_spec"])
    try:
        row = dispatch.launch(
            loaded.ledger,
            loaded.feed,
            lease=lease,
            node=node,
            workers=prepared["workers"],
            ram_gb=run_ram_gb(prepared["plan"], prepared["workers"]),
            stage_tree=stage_tree,
            companions=prepared["companions"],
            recipe=recipe.recipe_for(
                prepared["plan"],
                path=prepared["source"]["path"],
                install=prepared["source"]["install"],
                make_target=make_target,
                test_filter=test_filter,
                teardown=prepared["source"].get("teardown", ()),
            ),
            registry=prepared["registry"],
            registry_commit=registry_commit,
            scratch=loaded.archives,
        )
    except AppError as refusal:
        spec_records.drop(loaded.run_specs, run_spec)
        unlaunched = _unlaunched(refusal)
        given_back = run_lease.abandon(
            loaded.leases, loaded.feed, lease=lease, detail=unlaunched["detail"]
        )
        _log.info("%s never launched; %s", lease["run_id"], given_back)
        return unlaunched
    return Launched(row=row, unreachable=False, detail="")


class Launcher:
    """A serving runner's launches, each on a thread of the pool it opens.

    Used as ``with launcher`` around the serve: its exit waits for every
    launch under way and, when the serve itself raised nothing, raises the
    first launch that did.
    """

    def __init__(
        self,
        loaded: _config.LoadedWorkspace,
        credentials: McpCredentials,
        identity: JSONObject,
        *,
        alias: str,
        node: NodeConfig,
        agent: str,
        registry_commit: str,
        hold: Callable[[frozenset[str]], None],
    ) -> None:
        """Bind the launcher to its node and open its pool.

        Args:
            loaded: The workspace and its resolved record paths.
            credentials: The queue's endpoint and headers.
            identity: This runner's identity arguments.
            alias: This node's workspace name.
            node: Its declaration.
            agent: This runner's label.
            registry_commit: The rolled commit ``loaded`` was extracted
                from, which each launch records beside its run
                (:mod:`fleet.core.run_registry`).
            hold: Given each run once its start is reported, so the serve's
                watch (:mod:`fleet.cli.node_watch`) reads it.
        """
        self._loaded = loaded
        self._credentials = credentials
        self._identity = identity
        self._alias = alias
        self._node = node
        self._agent = agent
        self._registry_commit = registry_commit
        self._hold = hold
        self._executor = _test_hooks.executor(workers=LAUNCH_WORKERS, name=f"fleet-launch-{alias}")
        self._changed = threading.Lock()
        self._in_flight: dict[str, _InFlight] = {}
        self._failed: Future[str | None] | None = None
        self._unreported = False

    def launching(self) -> Launching:
        """What the launches under way hold on the node now.

        Returns:
            Their grants, projects and jobs.
        """
        with self._changed:
            flights = dict(self._in_flight)
        return Launching(
            load=LiveLoad(
                runs=len(flights),
                workers=sum(flight["workers"] for flight in flights.values()),
                cores=sum(flight["cores"] for flight in flights.values()),
                ram_gb=sum(flight["ram_gb"] for flight in flights.values()),
            ),
            jobs=frozenset(flights),
        )

    def start(self, job: DispatchJob, *, admitted: Admitted, sha: str) -> Future[str | None]:
        """Charge a claimed job to its host and hand its launch to the pool.

        Called inside the host's claim turn that claimed the job
        (:func:`fleet.core.host_claims.claim_turn`), so the host's other
        runner reads the claim before it next claims.

        Args:
            job: The claimed job.
            admitted: Its plan and grant.
            sha: Its commit.

        Returns:
            The launch: the run id once its start is reported, or None when
            it was refused.
        """
        flight = _InFlight(
            project=job["project"],
            workers=admitted["workers"],
            cores=admitted["workers"] * admitted["plan"]["worker_cores"],
            ram_gb=run_ram_gb(admitted["plan"], admitted["workers"]),
        )
        holder = spec_records.job_holder(job["job_id"])
        spec_records.keep(self._loaded.run_specs, holder, job["project_spec"])
        host_claims.record(
            self._loaded.host_claims,
            alias=self._alias,
            claim=HostClaim(
                job_id=job["job_id"],
                runner=self._agent,
                project=flight["project"],
                workers=flight["workers"],
                cores=flight["cores"],
                ram_gb=flight["ram_gb"],
                until_unix=_test_hooks.now() + CLAIM_LEASE_SECONDS,
            ),
        )
        with self._changed:
            self._in_flight[job["job_id"]] = flight
        launch = self._executor.submit(self._launch, job, admitted, sha)
        launch.add_done_callback(self._launched)
        return launch

    def take_unreported(self) -> bool:
        """Whether a launch's start report went unanswered since the last ask.

        Returns:
            True once for any number of them, then False until another; the
            serve then runs its collect pass, which adopts each such run
            (:func:`fleet.cli.node_serve.serve_loop`).
        """
        with self._changed:
            unreported = self._unreported
            self._unreported = False
        return unreported

    def raise_failed(self) -> None:
        """Raise the first launch that raised, if one has.

        Raises:
            AppError: That launch's error: a queue or node failure, not a
                refusal, which was reported to the queue.
        """
        with self._changed:
            failed = self._failed
        if failed is not None:
            failed.result()

    def __enter__(self) -> Launcher:
        """Open the span of the serve.

        Returns:
            This launcher.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Wait for every launch under way, then raise the first that raised,
        unless the serve is already raising its own error.

        Args:
            exc_type: The serve's exception type, or None.
            exc: Its exception, or None.
            traceback: Its traceback, or None.
        """
        self._executor.shutdown(wait=True)
        if exc_type is None:
            self.raise_failed()

    def _launched(self, launch: Future[str | None]) -> None:
        """Keep the first launch that raised.

        Args:
            launch: A launch that has finished.
        """
        if launch.exception() is None:
            return
        with self._changed:
            if self._failed is None:
                self._failed = launch

    def _launch(self, job: DispatchJob, admitted: Admitted, sha: str) -> str | None:
        """Fetch, lease, stage and launch one claimed job, and report it started.

        Args:
            job: The claimed job.
            admitted: Its plan and grant.
            sha: Its commit.

        Returns:
            The run id, or None when a local refusal was reported instead.
            A start report the queue did not answer leaves the job claimed
            with its run launched, which is what
            :func:`fleet.cli.node_collect.reconcile_claim` adopts, so it is
            logged and counted for :meth:`take_unreported` instead of
            raised, and the run is left to that adoption rather than held.

        Raises:
            AppError: From the queue's start report or refusal, but for an
                unanswered start report, or the stop of a job cancelled
                while it launched. Not caught: the serve raises it
                (:meth:`raise_failed`).
        """
        try:
            row = self._launch_row(job, admitted, sha)
            if row is None:
                return None
            try:
                report_started(
                    self._loaded,
                    self._credentials,
                    self._identity,
                    job=job,
                    row=row,
                    alias=self._alias,
                    node=self._node,
                    agent=self._agent,
                )
            except AppError as refusal:
                if not unanswered(refusal):
                    raise
                _log.info(
                    "%s: the queue did not answer the start report of %s; the next collect "
                    "pass adopts it: %s",
                    job["job_id"],
                    row["run_id"],
                    refusal.message,
                )
                with self._changed:
                    self._unreported = True
                return row["run_id"]
            self._hold(frozenset({row["run_id"]}))
            return row["run_id"]
        finally:
            host_claims.discharge(self._loaded.host_claims, alias=self._alias, job_id=job["job_id"])
            spec_records.drop(self._loaded.run_specs, spec_records.job_holder(job["job_id"]))
            with self._changed:
                del self._in_flight[job["job_id"]]

    def _launch_row(self, job: DispatchJob, admitted: Admitted, sha: str) -> LedgerEntry | None:
        """Prepare and launch one claimed job, refusing it on a local refusal.

        Args:
            job: The claimed job.
            admitted: Its plan and grant.
            sha: Its commit.

        Returns:
            The running ledger row, or None once the refusal is reported.

        Raises:
            AppError: From the queue's refusal call.
        """
        try:
            prepared = prepare(self._loaded, job, admitted=admitted, sha=sha)
        except AppError as refusal:
            refuse(
                self._credentials, job, self._identity, detail=f"{refusal.code}: {refusal.message}"
            )
            return None

        # Bundled into the attempt's own directory, beside its companions'
        # bundles, which goes however the launch ends, content and all (MCPs
        # board task 2e3e69cf).
        key = export.remote_mirror_key(prepared["source"]["remote"])
        stage_tree = dispatch.commit_stager(
            commit_stage.CommitExport(
                mirror=prepared["mirror"],
                key=key,
                sha=sha,
                scope=prepared["scope"],
                bundle=prepared["bundles"] / f"{key}-{sha}.bundle",
                base_branch=prepared["base_branch"],
            )
        )
        try:
            launched = launch_claimed(
                self._loaded,
                job,
                alias=self._alias,
                node=self._node,
                prepared=prepared,
                stage_tree=stage_tree,
                registry_commit=self._registry_commit,
                sha=sha,
            )
        finally:
            shutil.rmtree(prepared["bundles"])
        if launched["row"] is not None:
            return launched["row"]
        if launched["unreachable"]:
            # The node's transport failed before anything ran, which says
            # nothing about the job: it goes back to the queue once, and a
            # second loss fails it (MCPs reportDispatchRunLost; board task
            # ee3d6cdc, where 12 of loki's 585 jobs in a week were refused
            # on a tunnel stall and each one's submitter had to resubmit).
            answered = report_lost(
                self._credentials,
                job=job,
                detail=(
                    f"{launched['detail']}; nothing ran on {self._alias}, so the job is given back"
                ),
                identity=self._identity,
            )
            _log.info(
                "gave back %s, which the queue left %s: %s",
                job["job_id"],
                answered["status"].value,
                launched["detail"],
            )
            return None
        refuse(self._credentials, job, self._identity, detail=launched["detail"])
        return None


__all__ = [
    "LAUNCH_WORKERS",
    "Launcher",
    "Launching",
    "launch_claimed",
]
