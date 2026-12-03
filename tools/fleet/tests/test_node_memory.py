"""Recover original native evidence without creating or closing another run."""

from __future__ import annotations

import pathlib
import socket

import pytest
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject, JSONValue, dump_json_str
from platform_core.mcp_client import McpCredentials

from fleet.cli import node_agent
from fleet.contracts.dispatch import decode_job
from fleet.core import _test_hooks
from fleet.core.queue_memory import report_memories
from fleet.core.unit_memory import MemorySource, decode_unit_memory
from tests._node_agent_fixtures import _credentials_in_env, _sourced_config, node_argv
from tests._queue_fakes import DEFAULT_JOB_ID, QUEUE_CREDENTIALS, FakeQueue, queue_job
from tests._unit_memory import RUN_ID, UNIT, native_record
from tests.conftest import FakeRun, failed, ok

__all__ = ["_credentials_in_env", "_sourced_config"]


def _original(**overrides: JSONValue) -> JSONObject:
    """Original completed row, with explicit overrides for refusal cases."""
    row = queue_job(status="passed", node="lavender", runId=RUN_ID, claimedBy="fleet-node-lavender")
    row.update(overrides)
    return row


def test_explicit_recovery_preserves_original_job_and_posts_only_memory(
    sourced_config: pathlib.Path,
) -> None:
    job = _original()
    answer = dump_json_str({"job": job})
    endpoint = FakeQueue([answer, answer])
    _test_hooks.http_post = endpoint
    record = native_record(peak=9839984640, swap=0, historical=True)
    remote = FakeRun([ok(""), ok(dump_json_str([record]))])
    _test_hooks.run = remote
    assert node_agent.main([*node_argv(sourced_config), "--recover-memory", DEFAULT_JOB_ID]) == 0
    assert endpoint.tools == ["dispatch_get", "dispatch_report"]
    assert endpoint.arguments[1]["action"] == "memory"
    assert endpoint.arguments[1]["claimGeneration"] == 1
    assert endpoint.arguments[1]["jobId"] == DEFAULT_JOB_ID
    assert endpoint.arguments[1]["memory"] == {
        "runId": RUN_ID,
        "node": "lavender",
        "unit": UNIT,
        "peakBytes": 9839984640,
        "swapPeakBytes": 0,
        "bootId": "b" * 32,
        "invocationId": "a" * 32,
        "measuredAt": "1970-01-01T00:00:01.000001+00:00",
        "source": "systemd-journal",
        "locator": "s=original;i=42",
    }
    assert len(remote.calls) == 2
    assert (sourced_config.parent / "runs" / "ledger.jsonl").exists() is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("node", "sedona"),
        ("claimedBy", "another-runner"),
        ("runId", ""),
        ("command", "build-bases"),
        ("status", "running"),
    ],
)
def test_recovery_rejects_other_identity_or_nonterminal_check(
    sourced_config: pathlib.Path,
    key: str,
    value: str,
) -> None:
    endpoint = FakeQueue([dump_json_str({"job": _original(**{key: value})})])
    _test_hooks.http_post = endpoint
    remote = FakeRun([])
    _test_hooks.run = remote
    with pytest.raises(ValueError, match="this runner's terminal check"):
        node_agent.main([*node_argv(sourced_config), "--recover-memory", DEFAULT_JOB_ID])
    assert endpoint.tools == ["dispatch_get"]
    assert remote.calls == []


def test_recovery_cannot_announce_or_invent_an_absent_measurement(
    sourced_config: pathlib.Path,
) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        node_agent.main(
            [*node_argv(sourced_config), "--announce", "--recover-memory", DEFAULT_JOB_ID]
        )
    endpoint = FakeQueue([dump_json_str({"job": _original()})])
    _test_hooks.http_post = endpoint
    _test_hooks.run = FakeRun([ok(""), ok("[]")])
    with pytest.raises(ValueError, match="original native memory journal is unavailable"):
        node_agent.main([*node_argv(sourced_config), "--recover-memory", DEFAULT_JOB_ID])
    assert endpoint.tools == ["dispatch_get"]


def test_journal_read_failure_propagates_before_any_report(sourced_config: pathlib.Path) -> None:
    endpoint = FakeQueue([dump_json_str({"job": _original()})])
    _test_hooks.http_post = endpoint
    _test_hooks.run = FakeRun([ok(""), failed(1, "journal permission denied")])
    with pytest.raises(AppError) as raised:
        node_agent.main([*node_argv(sourced_config), "--recover-memory", DEFAULT_JOB_ID])
    assert raised.value.code is FleetErrorCode.DISPATCH_FAILED
    assert endpoint.tools == ["dispatch_get"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("node", None),
        ("runId", ""),
        ("claimedBy", "another-runner"),
    ],
)
def test_writer_refuses_unbound_receipts(key: str, value: JSONValue) -> None:
    job = decode_job(_original(**{key: value}), answer="original row")
    reading = decode_unit_memory(
        native_record(peak=1, swap=0), run_id=RUN_ID, source=MemorySource.CGROUP
    )
    with pytest.raises(ValueError, match="original running identity"):
        report_memories(
            QUEUE_CREDENTIALS,
            job=job,
            readings=(reading,),
            identity={"agent": "fleet-node-lavender"},
        )


def test_real_http_refusal_propagates_without_reporting_success() -> None:
    """A native report reaches the real network seam and its refused connection."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        address: tuple[str, int] = listener.getsockname()
    credentials = McpCredentials(
        url=f"http://127.0.0.1:{address[1]}/mcp", api_key="test", tenant_id="test"
    )
    job = decode_job(_original(), answer="original row")
    reading = decode_unit_memory(
        native_record(peak=1, swap=0), run_id=RUN_ID, source=MemorySource.CGROUP
    )
    assert _test_hooks.http_post is _test_hooks._default_http_post
    with pytest.raises(AppError) as raised:
        report_memories(
            credentials, job=job, readings=(reading,), identity={"agent": "fleet-node-lavender"}
        )
    assert raised.value.code is FleetErrorCode.QUEUE_UNANSWERED
