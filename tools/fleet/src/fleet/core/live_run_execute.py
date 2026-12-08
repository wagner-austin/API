"""Execute one bounded live-run job on loki with guaranteed desktop teardown.

Board task 7cd68d35 (paired with MCPs 061d417c). Stages the exact ``osrs-lab``
commit from the hub's bare mirror onto ``loki``'s managed desktop tree, runs
``quick-run/host.sh all`` under a hard wall-clock bound, and unconditionally
runs :func:`fleet.core.live_run_scripts.render_teardown_script` in a ``finally``
block so RuneLite JVM termination and RuneLite profile restoration are verified
before returning — whether the run passed, failed, timed out, or lost SSH.
"""

from __future__ import annotations

import pathlib
from typing import Final

from platform_core.errors import AppError, FleetErrorCode
from typing_extensions import TypedDict

from fleet.contracts.dispatch import ClosingStatus, DispatchJob
from fleet.contracts.live_run import LiveRunDesktopConfig, LiveRunRequest
from fleet.contracts.node import NodeConfig
from fleet.core import _test_hooks, export, remote
from fleet.core.live_run_scripts import (
    LIVE_RUN_BUILD_OVERHEAD_SECONDS,
    TEARDOWN_OK_MARKER,
    parse_live_run_summary,
    render_live_run_script,
    render_teardown_script,
)

#: Extra SSH deadline cushion above the remote ``timeout`` wrapper.
LIVE_RUN_SSH_CUSHION_SECONDS: Final[int] = 120

#: Maximum seconds allowed for post-run teardown + profile restore.
LIVE_RUN_TEARDOWN_TIMEOUT_SECONDS: Final[int] = 90

#: Exit code used when a live run finishes non-zero without a specific code.
LIVE_RUN_FAILURE_EXIT_CODE: Final[int] = 1


class LiveRunOutcome(TypedDict):
    """Terminal result of one bounded live-run execution on loki.

    Attributes:
        status: ``passed`` (exit 0 + verified teardown), ``failed`` (ran and
            exited non-zero or teardown failed), or ``refused`` (never started,
            e.g. unknown sha or desktop unavailable).
        exit_code: 0 for passed, non-zero for failed, None for refused.
        detail: One-line summary carrying trace id, exit status, and teardown.
        teardown_ok: True iff teardown verified 0 Java processes and restored profile.
    """

    status: ClosingStatus
    exit_code: int | None
    detail: str
    teardown_ok: bool


def _archive_commit(mirror: pathlib.Path, sha: str, destination: pathlib.Path) -> None:
    """Write ``git archive --format=tar <sha>`` from ``mirror`` to ``destination``.

    Args:
        mirror: Bare hub mirror holding ``sha``.
        sha: Full 40-hex commit id.
        destination: Local tar file path to create.

    Raises:
        AppError: ``EXPORT_FAILED`` if ``git archive`` exits non-zero.
    """
    _test_hooks.make_directory(destination.parent)
    result = _test_hooks.run(
        ("git", "-C", str(mirror), "archive", "--format=tar", "-o", str(destination), sha),
        timeout_seconds=export.ARCHIVE_TIMEOUT_SECONDS,
    )
    if result["returncode"] != 0:
        raise AppError(
            FleetErrorCode.EXPORT_FAILED,
            f"git archive {sha} from {mirror} exited {result['returncode']}: "
            f"{result['stderr'].strip()}",
        )


def _run_teardown(node: NodeConfig, desktop: LiveRunDesktopConfig, *, script_path: str) -> bool:
    """Execute the unconditional desktop teardown script on ``node``.

    Args:
        node: Target node configuration (``loki``).
        desktop: Managed desktop declaration.
        script_path: Remote path for the teardown script.

    Returns:
        True iff the teardown script exited 0 and emitted :data:`TEARDOWN_OK_MARKER`.
    """
    outcome = remote.attempt_script(
        node["host"],
        render_teardown_script(desktop),
        script_path,
        timeout_seconds=LIVE_RUN_TEARDOWN_TIMEOUT_SECONDS,
    )
    return outcome["failure"] is None and TEARDOWN_OK_MARKER in outcome["output"]


def execute_live_run(
    *,
    mirrors_root: pathlib.Path,
    archives_root: pathlib.Path,
    remote_url: str,
    node: NodeConfig,
    desktop: LiveRunDesktopConfig,
    job: DispatchJob,
    request: LiveRunRequest,
    sha: str,
) -> LiveRunOutcome:
    """Stage ``sha``, run one bounded live run on ``node``, and guarantee teardown.

    Args:
        mirrors_root: Hub bare mirrors directory.
        archives_root: Hub scratch directory for temporary tarballs.
        remote_url: Git remote URL for ``osrs-lab``.
        node: Node configuration for ``loki``.
        desktop: Managed desktop declaration on ``loki``.
        job: Claimed ``live-run`` dispatch job.
        request: Validated :class:`LiveRunRequest`.
        sha: Full 40-hex commit id to build and run.

    Returns:
        :class:`LiveRunOutcome` naming status, exit code, trace summary, and
        teardown verification.
    """
    short = job["job_id"][:8]
    local_tar = archives_root / f"live-run-{short}-{sha[:12]}.tar"
    remote_tar = f"{node['stage_root'].rstrip('/')}/live-run-{short}.tar"
    run_script_path = f"{node['stage_root'].rstrip('/')}/live-run-{short}.sh"
    teardown_script_path = f"{node['stage_root'].rstrip('/')}/live-run-teardown-{short}.sh"

    try:
        mirror = export.prepare_mirror(mirrors_root, remote=remote_url, sha=sha)
        _archive_commit(mirror, sha, local_tar)
        remote.send_file(node["host"], local_tar, remote_tar, size_bytes=local_tar.stat().st_size)
    except AppError as refusal:
        return LiveRunOutcome(
            status=ClosingStatus.REFUSED,
            exit_code=None,
            detail=f"{refusal.code}: {refusal.message}",
            teardown_ok=True,
        )
    finally:
        if local_tar.exists():
            local_tar.unlink()

    run_script = render_live_run_script(desktop, request, archive_path=remote_tar, sha=sha)
    deadline = (
        request["stand_seconds"] + LIVE_RUN_BUILD_OVERHEAD_SECONDS + LIVE_RUN_SSH_CUSHION_SECONDS
    )
    teardown_ok = False
    outcome: remote.RemoteOutcome | None = None
    try:
        outcome = remote.attempt_script(
            node["host"],
            run_script,
            run_script_path,
            timeout_seconds=deadline,
        )
    finally:
        teardown_ok = _run_teardown(node, desktop, script_path=teardown_script_path)

    output = outcome["output"]
    failure = outcome["failure"]
    if failure is None and teardown_ok:
        summary = parse_live_run_summary(
            output, job_id=job["job_id"], sha=sha, exit_code=0, teardown_ok=True
        )
        return LiveRunOutcome(
            status=ClosingStatus.PASSED,
            exit_code=0,
            detail=summary["detail"],
            teardown_ok=True,
        )

    combined = output if failure is None else f"{output}\n{failure['code']}: {failure['message']}"
    summary = parse_live_run_summary(
        combined,
        job_id=job["job_id"],
        sha=sha,
        exit_code=LIVE_RUN_FAILURE_EXIT_CODE,
        teardown_ok=teardown_ok,
    )
    detail = summary["detail"]
    if failure is not None:
        detail = f"{detail} | {failure['code']}: {failure['message']}"
    return LiveRunOutcome(
        status=ClosingStatus.FAILED,
        exit_code=LIVE_RUN_FAILURE_EXIT_CODE,
        detail=detail,
        teardown_ok=teardown_ok,
    )


__all__ = [
    "LIVE_RUN_FAILURE_EXIT_CODE",
    "LIVE_RUN_SSH_CUSHION_SECONDS",
    "LIVE_RUN_TEARDOWN_TIMEOUT_SECONDS",
    "LiveRunOutcome",
    "execute_live_run",
]
