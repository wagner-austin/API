"""Native memory evidence must reach the queue before an ended run is retired."""

from __future__ import annotations

import pathlib

import pytest
from platform_core.json_utils import JSONObject, dump_json_str

from fleet.cli import node_agent
from fleet.core import _test_hooks
from fleet.core.queue_transport import answering
from tests._node_agent_fixtures import (
    PASSING_TAIL,
    VERDICT_TASK,
    _credentials_in_env,
    _sourced_config,
    held_answer,
    launch,
    node_argv,
)
from tests._queue_fakes import FakeQueue, Unanswered
from tests.conftest import DEMO_RUN_ID, FakeRun, ok

__all__ = ["_credentials_in_env", "_sourced_config"]


@pytest.mark.parametrize("suffix", ["", "-loopback"])
def test_memory_is_reported_before_close_and_an_unanswered_write_keeps_the_run(
    sourced_config: pathlib.Path, suffix: str
) -> None:
    """The native journal envelope supplies identity, separate from command output."""
    launch(sourced_config)
    ledger = sourced_config.parent / "runs" / "ledger.jsonl"
    original = ledger.read_bytes()
    unit = f"fleet-{DEMO_RUN_ID}{suffix}.service"
    # Native journal fields, and 9 GiB worked in bytes, exercise values above 32 bits.
    record: JSONObject = {
        "_SYSTEMD_UNIT": unit,
        "_SYSTEMD_INVOCATION_ID": "a" * 32,
        "_BOOT_ID": "b" * 32,
        "__CURSOR": "s=original;i=42",
        "__REALTIME_TIMESTAMP": "1757000060000000",
        "MESSAGE": "FLEET_UNIT_MEMORY "
        + dump_json_str(
            {
                "unit": unit,
                "cgroup": f"/system.slice/system-dispatch.slice/"
                f"system-dispatch-checks.slice/{unit}",
                "peakBytes": 9 * 1024**3,
                "swapPeakBytes": 0,
            }
        ),
    }
    tail = PASSING_TAIL + "\nFLEET_MEMORY_JOURNAL " + dump_json_str(record) + "\n"
    remote = FakeRun([ok(""), ok("0 1757000060"), ok(""), ok(tail)])
    _test_hooks.run = remote
    endpoint = FakeQueue([held_answer(taskId=VERDICT_TASK), Unanswered()])
    _test_hooks.http_post = answering(endpoint)

    assert node_agent.main(node_argv(sourced_config)) == 0

    assert endpoint.tools == ["dispatch_list", "dispatch_report"]
    assert endpoint.arguments[1]["action"] == "memory"
    assert endpoint.arguments[1]["memory"] == {
        "runId": DEMO_RUN_ID,
        "node": "lavender",
        "unit": unit,
        "peakBytes": 9 * 1024**3,
        "swapPeakBytes": 0,
        "bootId": "b" * 32,
        "invocationId": "a" * 32,
        "measuredAt": "2025-09-04T15:34:20+00:00",
        "source": "cgroup-v2",
        "locator": "s=original;i=42",
    }
    assert ledger.read_bytes() == original
    assert len(remote.calls) == 4
