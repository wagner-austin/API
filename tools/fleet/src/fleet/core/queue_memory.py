"""Append original unit measurements through the existing dispatch report action."""

from __future__ import annotations

from platform_core.json_utils import JSONObject
from platform_core.mcp_client import McpCredentials, call_mcp_tool

from fleet.contracts.dispatch import DispatchJob, decode_reported
from fleet.core import _test_hooks
from fleet.core.queue import report_target
from fleet.core.unit_memory import UnitMemory, encode_unit_memory


def report_memories(
    credentials: McpCredentials,
    *,
    job: DispatchJob,
    readings: tuple[UnitMemory, ...],
    identity: JSONObject,
) -> None:
    """Persist each unit before closing or retiring its original run.

    Args:
        credentials: Existing queue endpoint and authentication.
        job: Original queue row, including claim generation and runner.
        readings: Independently read, validated native journal records.
        identity: Original runner identity.
    Raises:
        ValueError: Job has no assigned node/run or caller is not its runner.
        AppError: Transport or server refusal; exact retries remain idempotent.
    """
    if not readings:
        return
    node = job["node"]
    if node is None or not job["run_id"] or identity.get("agent") != job["claimed_by"]:
        raise ValueError("FLEET_MEMORY_INVALID: receipt requires its original running identity")
    for reading in readings:
        arguments: JSONObject = {
            **identity,
            **report_target(job),
            "action": "memory",
            "memory": encode_unit_memory(reading, run_id=job["run_id"], node=node),
        }
        decode_reported(
            call_mcp_tool(_test_hooks.http_post, credentials, "dispatch_report", arguments)
        )


__all__ = ["report_memories"]
