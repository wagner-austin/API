"""Explicit recovery of an original run's retained systemd memory record."""

from __future__ import annotations

from platform_core.json_utils import JSONObject
from platform_core.mcp_client import McpCredentials

from fleet.cli import _config
from fleet.contracts.dispatch import DispatchCommand, DispatchStatus
from fleet.contracts.workspace import require_node
from fleet.core import queue, remote
from fleet.core.queue_memory import report_memories
from fleet.core.unit_memory import MemorySource, read_unit_memories
from fleet.core.unit_memory_journal import journal_command


def recover_memory(
    loaded: _config.LoadedWorkspace,
    credentials: McpCredentials,
    identity: JSONObject,
    *,
    alias: str,
    job_id: str,
) -> str:
    """Read and report a terminal job's original manager resource records.

    Args:
        loaded: Existing runner registry and record paths.
        credentials: Queue endpoint and authentication.
        identity: Identity derived by the existing node runner.
        alias: This runner's node.
        job_id: Original queue job, never a replacement run.
    Returns:
        Receipt count bound to the original job and run.
    Raises:
        ValueError: Wrong node, owner, command or state; absent/ambiguous native evidence.
        AppError: Queue or remote read/report failure, propagated without retry substitution.
    """
    job = queue.get_job(credentials, job_id=job_id)
    if (
        job["node"] != alias
        or job["claimed_by"] != identity.get("agent")
        or not job["run_id"]
        or job["command"] not in
        (DispatchCommand.CHECK, DispatchCommand.LINT, DispatchCommand.TEST)
        or job["status"] not in
        (DispatchStatus.PASSED, DispatchStatus.FAILED, DispatchStatus.CANCELLED)
    ):
        raise ValueError("FLEET_MEMORY_INVALID: recovery requires this runner's terminal check")
    node = require_node(loaded.workspace, alias)
    # Separate assignment and jq invocation retain journalctl's own failure.
    script = (
        "set -eu\n"
        f"records=$({journal_command(job['run_id'], MemorySource.JOURNAL)})\n"
        "printf '%s\\n' \"$records\" | jq --compact-output --slurp .\n"
    )
    path = f"{node['stage_root']}/memory-{job['run_id']}.sh"
    raw = remote.run_script(node["host"], path, script)
    readings = read_unit_memories(raw, run_id=job["run_id"], source=MemorySource.JOURNAL)
    if not readings:
        raise ValueError("FLEET_MEMORY_INVALID: original native memory journal is unavailable")
    report_memories(credentials, job=job, readings=readings, identity=identity)
    return f"memory: {job['job_id']} run={job['run_id']} units={len(readings)}"


__all__ = ["recover_memory"]
