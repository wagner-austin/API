"""Native memory evidence must reach the queue before an ended run is retired."""

from __future__ import annotations

import pathlib

import pytest
from platform_core.json_utils import JSONObject, dump_json_str

from fleet.cli import _config, node_agent, node_collect
from fleet.cli.node_collected import CollectOutcome
from fleet.contracts.dispatch import decode_job
from fleet.core import _test_hooks
from fleet.core.queue_transport import answering
from tests._node_agent_fixtures import (
    PASSING_TAIL,
    VERDICT_TASK,
    _credentials_in_env,
    _sourced_config,
    asked,
    held_answer,
    launch,
    node_argv,
)
from tests._queue_fakes import QUEUE_CREDENTIALS, FakeQueue, Unanswered, queue_job
from tests.conftest import DEMO_RUN_ID, FakeRun, ok, retire_replies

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
    tail = PASSING_TAIL + "\nFLEET_MEMORY_JOURNAL " + dump_json_str([record]) + "\n"
    remote = FakeRun([ok(""), ok("0 1757000060"), ok(""), ok(tail)])
    _test_hooks.run = remote
    endpoint = FakeQueue(
        [held_answer(taskId=VERDICT_TASK, claimedBy="fleet-node-lavender"), Unanswered()]
    )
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
        "locator": f"/sys/fs/cgroup/system.slice/system-dispatch.slice/"
        f"system-dispatch-checks.slice/{unit}/memory.peak",
    }
    assert ledger.read_bytes() == original
    assert len(remote.calls) == 4

    # Retry the same original evidence, then close only after the receipt is accepted.
    retried_remote = FakeRun(
        [
            ok(""),
            ok("0 1757000060"),
            ok(""),
            ok(tail),
            *retire_replies(),
            *asked(sourced_config, fetch=True),
        ]
    )
    _test_hooks.run = retried_remote
    retried = FakeQueue(
        [
            held_answer(taskId=VERDICT_TASK, claimedBy="fleet-node-lavender"),
            dump_json_str({"job": queue_job(status="running")}),
            dump_json_str({"job": queue_job(status="passed")}),
            dump_json_str({"claimed": None}),
        ]
    )
    _test_hooks.http_post = answering(retried)
    assert node_agent.main(node_argv(sourced_config)) == 0
    assert retried.tools == [
        "dispatch_list",
        "dispatch_report",
        "dispatch_report",
        "dispatch_claim",
    ]
    assert retried.arguments[1] == endpoint.arguments[1]
    assert retried.arguments[2]["action"] == "close"


def test_running_stop_hook_keeps_original_run_open(sourced_config: pathlib.Path) -> None:
    launch(sourced_config)
    loaded = _config.load_workspace({_config.CONFIG_FLAG: str(sourced_config)})
    original = loaded.ledger.read_bytes()
    remote = FakeRun(
        [
            ok(""),
            ok("0 1757000060"),
            ok(""),
            ok(PASSING_TAIL + "\nFLEET_MEMORY_JOURNAL null\n"),
        ]
    )
    _test_hooks.run = remote
    endpoint = FakeQueue([])
    _test_hooks.http_post = endpoint
    job = decode_job(
        queue_job(
            status="running",
            node="lavender",
            runId=DEMO_RUN_ID,
            claimedBy="fleet-node-lavender",
        ),
        answer="original running job",
    )
    collected = node_collect.collect_one_job(
        loaded, QUEUE_CREDENTIALS, job, {"agent": "fleet-node-lavender"}
    )
    assert collected["outcome"] is CollectOutcome.RUNNING
    assert endpoint.tools == []
    assert loaded.ledger.read_bytes() == original
    assert len(remote.calls) == 4
