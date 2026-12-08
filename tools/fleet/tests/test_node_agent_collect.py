"""The collect half of a node runner's tick, its ``--announce`` registration
and its entry points (MCPs board task fd5cabfa, A3).

A later tick finds the job it launched among ``held_by``, reads the result
and the transcript's tail off the node, composes the verdict line and closes
the job on both sides with it; the queue's close posts every job's outcome,
on its task's thread or in the fleet room, addressed to the submitter (MCPs
board tasks 2fecad69 and 52017b1e). The claim half is
``test_node_agent.py``; the fixtures both use are ``_node_agent_fixtures.py``.
"""

from __future__ import annotations

import pathlib
import runpy
import sys

import pytest
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import dump_json_str, narrow_json_to_str

from fleet.cli import node_agent, node_collect
from fleet.core import _test_hooks, queue
from tests._node_agent_fixtures import (
    NO_UNIT_MEMORY,
    PASSING_TAIL,
    PROBED,
    VERDICT_TASK,
    _credentials_in_env,
    _sourced_config,
    asked,
    held_answer,
    launch,
    node_argv,
)
from tests._queue_fakes import DEFAULT_JOB_ID, DEFAULT_SHA, FakeQueue, queue_job
from tests._roll_reads import ROLLED_COMMIT
from tests.conftest import DEMO_PROJECT, DEMO_RUN_ID, FakeRun, failed, ok, retire_replies

__all__ = ["_credentials_in_env", "_sourced_config"]


class TestCollecting:
    def test_a_finished_suite_naming_a_task_closes_both_sides_and_leaves_the_post_to_the_queue(
        self, sourced_config: pathlib.Path
    ) -> None:
        """The verdict line is the close's detail, and the queue's close
        writer posts it to the task's thread addressed to the submitter
        (MCPs board task 2fecad69), so the runner posts nothing itself."""
        launch(sourced_config)
        # The tail read prints the commit the launch recorded beside the run
        # (MCPs board task 1fd01f09), and the line ends with it.
        tail = f"{PASSING_TAIL}FLEET_REGISTRY: {ROLLED_COMMIT}\n"
        node = FakeRun(
            [
                ok(""),
                ok("0 1757000060"),
                ok(""),
                ok(tail + NO_UNIT_MEMORY),
                *retire_replies(),
                *asked(sourced_config, fetch=True),
            ]
        )
        _test_hooks.run = node
        endpoint = FakeQueue(
            [
                held_answer(taskId=VERDICT_TASK),
                dump_json_str({"job": queue_job(status="passed")}),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_report", "dispatch_claim"]
        closed = endpoint.arguments[1]
        line = narrow_json_to_str(closed["detail"])
        assert line == (
            f"FLEET-CHECK {DEFAULT_JOB_ID[:8]} {DEMO_PROJECT} sha={DEFAULT_SHA} node=lavender "
            "exit=0 banner=yes tests=887p/0f coverage=statements=100% branches=100% "
            "budget=unread ended=2025-09-04T15:34:20Z "
            f"log=lavender:/home/corvis/fleet/stage/logs/{DEMO_RUN_ID}.log run={DEMO_RUN_ID} "
            "workers=7 slowest=unread ci=unread dispatch=unread vmtests=unread drivers=unread "
            "generation=unread began=unread phases=unread stores=unread "
            f"steps=unread registry={ROLLED_COMMIT} artifact=unread "
            "mutation=unread stalls=unread containers=unread "
            f"results=lavender:/home/corvis/fleet/stage/logs/{DEMO_RUN_ID}.results"
        )
        # Retired after the tail was read and the job closed (fleet.cli.node_settle):
        # the fifth and sixth calls send the retire to the stage root and run it.
        retire_path = f"/home/corvis/fleet/stage/retire-{DEMO_RUN_ID}.sh"
        assert [retire_path in " ".join(call) for call in node.calls[:6]] == [
            False,
            False,
            False,
            False,
            True,
            True,
        ]
        assert closed["action"] == "close"
        assert closed["status"] == "passed"
        assert closed["exitCode"] == 0
        ledger = (sourced_config.parent / "runs" / "ledger.jsonl").read_text(encoding="utf-8")
        assert "passed" in ledger

    def test_the_queue_job_is_closed_before_the_generations_removal_whose_failure_goes_on(
        self, sourced_config: pathlib.Path
    ) -> None:
        """The removal is housekeeping no waiting session reads, so it runs
        after the close (MCPs board task 8993c306): a removal that fails has
        already left the job closed, and its error still ends the serve."""
        launch(sourced_config)
        node = FakeRun(
            [
                ok(""),
                ok("0 1757000060"),
                ok(""),
                ok(PASSING_TAIL + NO_UNIT_MEMORY),
                *retire_replies()[:2],
                ok(""),  # generations: send the script
                failed(1, "Remove-Item: access denied"),  # generations: run it
            ]
        )
        _test_hooks.run = node
        endpoint = FakeQueue(
            [held_answer(taskId=VERDICT_TASK), dump_json_str({"job": queue_job(status="passed")})]
        )
        _test_hooks.http_post = endpoint

        with pytest.raises(AppError, match="access denied"):
            node_agent.main(node_argv(sourced_config))

        assert endpoint.tools == ["dispatch_list", "dispatch_report"]
        assert endpoint.arguments[1]["action"] == "close"
        assert len(node.calls) == 8
        ledger = (sourced_config.parent / "runs" / "ledger.jsonl").read_text(encoding="utf-8")
        assert "passed" in ledger

    def test_a_job_with_no_task_is_closed_with_its_verdict_and_the_runner_posts_nothing(
        self, sourced_config: pathlib.Path
    ) -> None:
        launch(sourced_config)
        _test_hooks.run = FakeRun(
            [
                ok(""),
                ok("2 1757000060"),
                ok(""),
                ok("3 failed, 100 passed\n" + NO_UNIT_MEMORY),
                *retire_replies(),
                *asked(sourced_config, fetch=True),
            ]
        )
        endpoint = FakeQueue(
            [
                held_answer(),
                dump_json_str({"job": queue_job(status="failed")}),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        # MCPs board task 52017b1e: the queue's close posts the outcome in the
        # fleet room, addressed to the submitter by the job's own row, so the
        # runner calls no board tool and the verdict travels as the detail.
        assert "task_post" not in endpoint.tools
        closed = endpoint.arguments[1]
        assert closed["action"] == "close"
        assert closed["status"] == "failed"
        assert closed["exitCode"] == 2
        detail = narrow_json_to_str(closed["detail"])
        assert detail.startswith("FLEET-CHECK ")
        assert "exit=2 banner=no tests=100p/3f coverage=unread" in detail

    def test_a_suite_still_running_has_its_lease_renewed(
        self, sourced_config: pathlib.Path
    ) -> None:
        launch(sourced_config)
        _test_hooks.run = FakeRun([ok(""), ok(""), *PROBED])
        endpoint = FakeQueue(
            [
                held_answer(),
                dump_json_str({"job": queue_job(status="running", node="lavender")}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        # The run still holds its project's lease on lavender, so the claim
        # pass leaves the one project out and asks the queue for nothing
        # (MCPs board task 939ec5c7).
        assert endpoint.tools == ["dispatch_list", "dispatch_report"]
        assert endpoint.ticks[0]["verdict"] == (
            "has room, but every project it fits is held by a lease on it; claiming nothing"
        )
        renewed = endpoint.arguments[1]
        assert renewed["action"] == "progress"
        assert renewed["leaseSeconds"] == node_collect.CLAIM_LEASE_SECONDS
        assert renewed["note"] == f"still running on lavender as {DEMO_RUN_ID}"

    def test_a_node_that_does_not_answer_the_read_is_read_again_and_its_lease_left(
        self, sourced_config: pathlib.Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """At 10:30:01Z on 2026-10-05 lavender-wsl timed out this read's ssh
        banner exchange and the raised error ended its serve (MCPs board
        task 8993c306); the next pass reads it again instead."""
        launch(sourced_config)
        _test_hooks.run = FakeRun(
            [failed(255, "Connection timed out during banner exchange"), *PROBED]
        )
        endpoint = FakeQueue([held_answer()])
        _test_hooks.http_post = endpoint

        with caplog.at_level("INFO"):
            assert node_agent.main(node_argv(sourced_config)) == 0

        assert endpoint.tools == ["dispatch_list"]
        assert any(
            ": did not answer the read: ssh to lavender failed while sending" in record.getMessage()
            and "Connection timed out during banner exchange" in record.getMessage()
            for record in caplog.records
        )

    def test_a_job_whose_run_this_machine_never_had_is_left_alone(
        self, sourced_config: pathlib.Path
    ) -> None:
        _test_hooks.run = FakeRun(asked(sourced_config))
        endpoint = FakeQueue(
            [
                dump_json_str(
                    {
                        "jobs": [
                            queue_job(status="running", node="lavender", runId="somebody-elses-run")
                        ]
                    }
                ),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_claim"]

    def test_a_build_that_outlived_its_lease_stops_the_tick(
        self, sourced_config: pathlib.Path
    ) -> None:
        launch(sourced_config)
        _test_hooks.run = FakeRun([ok(""), ok("0 1757003600")])
        _test_hooks.http_post = FakeQueue([held_answer()])

        with pytest.raises(AppError) as raised:
            node_agent.main(node_argv(sourced_config))

        assert raised.value.code is FleetErrorCode.LEASE_NOT_HELD

    def test_a_held_running_row_without_a_sha_is_a_contract_fault(
        self, sourced_config: pathlib.Path
    ) -> None:
        launch(sourced_config)
        _test_hooks.run = FakeRun([ok(""), ok("0 1757000060")])
        _test_hooks.http_post = FakeQueue([held_answer(sha=None)])

        with pytest.raises(AppError) as raised:
            node_agent.main(node_argv(sourced_config))

        assert raised.value.code is FleetErrorCode.QUEUE_ANSWER_MALFORMED


class TestAnnounceAndEntryPoints:
    def test_announce_registers_the_runner_on_the_ledger_and_claims_nothing(
        self, sourced_config: pathlib.Path
    ) -> None:
        _test_hooks.hostname = lambda: "demure"
        endpoint = FakeQueue(["checked in"])
        _test_hooks.http_post = endpoint

        assert node_agent.main([*node_argv(sourced_config), queue.ANNOUNCE_FLAG]) == 0

        assert endpoint.tools == ["task_post"]
        checkin = endpoint.arguments[0]
        assert checkin["kind"] == "checkin"
        assert checkin["harness"] == "fleet-agent"
        assert checkin["machine"] == f"{sys.platform}:demure"
        # MCPs board task 70155f6b: the reserved room MCPs
        # packages/board-registry/src/rooms.json keeps for standing services.
        assert checkin["room"] == "events"
        assert checkin["agent"] == "fleet-node-lavender"
        assert narrow_json_to_str(checkin["body"]).endswith("carrying linux")

    def test_an_undeclared_node_is_refused_before_any_call(
        self, sourced_config: pathlib.Path
    ) -> None:
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint

        with pytest.raises(AppError) as raised:
            node_agent.main(["--config", str(sourced_config), node_agent.NODE_FLAG, "nowhere"])

        assert raised.value.code is FleetErrorCode.WORKSPACE_NODE_UNKNOWN
        assert endpoint.tools == []

    def test_the_console_entry_point_exits_zero(self, sourced_config: pathlib.Path) -> None:
        _test_hooks.run = FakeRun(asked(sourced_config))
        _test_hooks.http_post = FakeQueue(
            [dump_json_str({"jobs": []}), dump_json_str({"claimed": None})]
        )
        saved = sys.argv
        sys.argv = ["fleet-node-agent", *node_argv(sourced_config)]
        try:
            with pytest.raises(SystemExit) as raised:
                node_agent.entrypoint()
        finally:
            sys.argv = saved

        assert raised.value.code == 0

    def test_running_as_a_module_actually_runs(self, sourced_config: pathlib.Path) -> None:
        """Without the ``if __name__`` block ``python -m`` imports the module,
        runs nothing and exits 0, which reads as a tick that found nothing."""
        _test_hooks.run = FakeRun(asked(sourced_config))
        _test_hooks.http_post = FakeQueue(
            [dump_json_str({"jobs": []}), dump_json_str({"claimed": None})]
        )
        saved_argv = sys.argv
        saved_module = sys.modules.pop("fleet.cli.node_agent", None)
        sys.argv = ["x", *node_argv(sourced_config)]
        try:
            with pytest.raises(SystemExit) as raised:
                runpy.run_module("fleet.cli.node_agent", run_name="__main__", alter_sys=False)
        finally:
            sys.argv = saved_argv
            if saved_module is not None:
                sys.modules["fleet.cli.node_agent"] = saved_module

        assert raised.value.code == 0
