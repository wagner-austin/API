"""Dedicated concurrency-1 FIFO live-run worker for loki's managed desktop.

Board task 7cd68d35 (paired with MCPs 061d417c). Runs on a single-worker thread
beside :mod:`fleet.cli.node_agent`'s serve loop on nodes whose machine file
declares ``live_run_desktop`` (``loki`` / ``osrs-manual-desktop-1``):

1. Does NOT block ``loki``'s regular ``node`` / ``probe`` CI check claims.
2. Drains the ``live-run`` lane strictly FIFO with concurrency 1, enforced both
   by Postgres (MCPs mig 1130) and by this single-worker loop.
3. Guarantees RuneLite JVM stop (0 Java processes verified) and profile restore
   before closing each job and immediately claiming the next queued live run
   with zero idle gaps.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future
from types import TracebackType
from typing import Final

from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject
from platform_core.logging import get_logger
from platform_core.mcp_client import McpCredentials

from fleet.cli import _config, job_close
from fleet.cli.node_roll import RollGuard
from fleet.contracts.dispatch import (
    ClosingStatus,
    DispatchJob,
    DispatchLane,
    encode_job_line,
)
from fleet.contracts.live_run import LiveRunDesktopConfig, LiveRunRequest
from fleet.contracts.node import NodeConfig
from fleet.core import _test_hooks, export, queue
from fleet.core.live_run_execute import LIVE_RUN_SSH_CUSHION_SECONDS, execute_live_run
from fleet.core.live_run_scripts import LIVE_RUN_BUILD_OVERHEAD_SECONDS
from fleet.core.queue_transport import unanswered

_log = get_logger(__name__)

#: Queue claim lease covering max bounded stand (1800s) + build + teardown + margin.
LIVE_RUN_LEASE_SECONDS: Final[int] = (
    1800 + LIVE_RUN_BUILD_OVERHEAD_SECONDS + LIVE_RUN_SSH_CUSHION_SECONDS + 180
)


def _require_live_run_payload(job: DispatchJob) -> tuple[LiveRunRequest, str]:
    """Validate that a claimed live-run job carries both request and commit sha.

    Args:
        job: Claimed job from the ``live-run`` lane.

    Returns:
        ``(live_run_request, sha)``.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when either field is absent.
    """
    request = job["live_run_request"]
    sha = job["sha"]
    if request is None or sha is None:
        raise AppError(
            FleetErrorCode.QUEUE_ANSWER_MALFORMED,
            f"the live-run lane handed out {encode_job_line(job)}, missing liveRunRequest or sha",
        )
    return request, sha


def run_one_live_run(
    loaded: _config.LoadedWorkspace,
    credentials: McpCredentials,
    identity: JSONObject,
    *,
    alias: str,
    node: NodeConfig,
    desktop: LiveRunDesktopConfig,
    job: DispatchJob,
) -> None:
    """Report start, execute one bounded live run with guaranteed teardown, and close.

    Args:
        loaded: Loaded workspace and record directories.
        credentials: Queue endpoint and auth headers.
        identity: Node runner identity dict.
        alias: Node alias (``loki``).
        node: Node configuration.
        desktop: Validated managed desktop configuration.
        job: Claimed ``live-run`` job.

    Raises:
        AppError: Only from queue reporting calls (not unanswered transport).
    """
    request, sha = _require_live_run_payload(job)
    project_plan = loaded.workspace["projects"].get(job["project"])
    if project_plan is None:
        job_close.close(
            credentials,
            job,
            identity,
            status=ClosingStatus.REFUSED,
            exit_code=None,
            detail=f"PROJECT_UNKNOWN: project {job['project']!r} is not declared in registry",
            result=None,
        )
        return
    try:
        source = export.require_source(job["project"], project_plan["source"])
    except AppError as refusal:
        job_close.close(
            credentials,
            job,
            identity,
            status=ClosingStatus.REFUSED,
            exit_code=None,
            detail=f"{refusal.code}: {refusal.message}",
            result=None,
        )
        return

    run_id = f"live-run-{alias}-{job['job_id'][:8]}"
    queue.report_start(
        credentials,
        job=job,
        node=alias,
        run_id=run_id,
        workers=None,
        lease_seconds=LIVE_RUN_LEASE_SECONDS,
        identity=identity,
    )
    outcome = execute_live_run(
        mirrors_root=loaded.mirrors,
        archives_root=loaded.archives,
        remote_url=source["remote"],
        node=node,
        desktop=desktop,
        job=job,
        request=request,
        sha=sha,
    )
    job_close.close(
        credentials,
        job,
        identity,
        status=outcome["status"],
        exit_code=outcome["exit_code"],
        detail=outcome["detail"],
        result=None,
    )
    _log.info("%s: %s", encode_job_line(job), outcome["detail"])


def drain_live_runs(
    loaded: _config.LoadedWorkspace,
    credentials: McpCredentials,
    identity: JSONObject,
    *,
    alias: str,
    node: NodeConfig,
    roll: RollGuard,
) -> tuple[str, ...]:
    """Claim and execute queued ``live-run`` jobs back-to-back until empty or rolled.

    Runs strictly concurrency 1 FIFO: each job guarantees desktop teardown and
    closes before the loop immediately asks the queue for the next job, giving
    zero idle gap between back-to-back runs.

    Args:
        loaded: Loaded workspace and record directories.
        credentials: Queue endpoint and auth headers.
        identity: Node runner identity dict.
        alias: Node alias.
        node: Node configuration.
        roll: Guard checking whether ``refs/fleet/rolled`` moved.

    Returns:
        Tuple of handled job IDs in FIFO execution order.
    """
    desktop = node.get("live_run_desktop")
    if desktop is None:
        return ()
    handled: list[str] = []
    while roll.moved() is None:
        try:
            job = queue.claim_next(
                credentials,
                lane=DispatchLane.LIVE_RUN,
                tags=(),
                node=alias,
                projects=None,
                widths=(),
                lease_seconds=LIVE_RUN_LEASE_SECONDS,
                identity=identity,
            )
        except AppError as fault:
            if unanswered(fault):
                _log.info("%s: live-run claim unanswered: %s", alias, fault.message)
                break
            raise
        if job is None:
            break
        _log.info("claimed %s", encode_job_line(job))
        run_one_live_run(
            loaded,
            credentials,
            identity,
            alias=alias,
            node=node,
            desktop=desktop,
            job=job,
        )
        handled.append(job["job_id"])
    return tuple(handled)


class LiveRunWorker:
    """Single-slot background worker draining ``live-run`` beside CI checks.

    Used as ``with live_run_worker`` inside :func:`fleet.cli.node_agent.main`:
    nodes without ``live_run_desktop`` do nothing and spawn no background task.
    """

    def __init__(
        self,
        loaded: _config.LoadedWorkspace,
        credentials: McpCredentials,
        identity: JSONObject,
        *,
        alias: str,
        node: NodeConfig,
        roll: RollGuard,
    ) -> None:
        """Bind the worker to ``node`` with concurrency 1.

        Args:
            loaded: Loaded workspace and record directories.
            credentials: Queue endpoint and auth headers.
            identity: Node runner identity dict.
            alias: Node alias.
            node: Node declaration.
            roll: Roll guard checked before each claim.
        """
        self._loaded = loaded
        self._credentials = credentials
        self._identity = identity
        self._alias = alias
        self._node = node
        self._roll = roll
        self._enabled = node.get("live_run_desktop") is not None
        self._executor = (
            _test_hooks.executor(workers=1, name=f"fleet-live-run-{alias}")
            if self._enabled
            else None
        )
        self._lock = threading.Lock()
        self._active: Future[tuple[str, ...]] | None = None
        self._failed: Future[tuple[str, ...]] | None = None

    def busy(self) -> bool:
        """Whether a live-run drain pass is currently running on the worker thread.

        Returns:
            True while the worker holds an active live run; False otherwise.
        """
        with self._lock:
            return self._active is not None and not self._active.done()

    def poke(self) -> None:
        """Trigger a drain pass if this node hosts a desktop and is currently idle."""
        if self._executor is None:
            return
        with self._lock:
            if self._active is not None and not self._active.done():
                return
            future = self._executor.submit(
                drain_live_runs,
                self._loaded,
                self._credentials,
                self._identity,
                alias=self._alias,
                node=self._node,
                roll=self._roll,
            )
            self._active = future
            future.add_done_callback(self._done)

    def raise_failed(self) -> None:
        """Re-raise the first worker failure, if any occurred."""
        with self._lock:
            failed = self._failed
        if failed is not None:
            failed.result()

    def _done(self, future: Future[tuple[str, ...]]) -> None:
        """Record an unhandled worker exception for the serve loop to observe."""
        if future.exception() is None:
            return
        with self._lock:
            if self._failed is None:
                self._failed = future

    def __enter__(self) -> LiveRunWorker:
        """Enter the worker context."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Wait for any in-flight live run (and its teardown) before exiting."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        if exc_type is None:
            self.raise_failed()


__all__ = [
    "LIVE_RUN_LEASE_SECONDS",
    "LiveRunWorker",
    "drain_live_runs",
    "run_one_live_run",
]
