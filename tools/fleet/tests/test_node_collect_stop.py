"""The runs a node runner's tick stops (MCPs board task fd5cabfa).

Two defects, each measured on sedona before this was written. A queue cancel
never reached the node: job 61bd1cbc was cancelled at 2026-09-22 20:22Z and
its run closed on the hub only at 00:49Z, after its processes had been killed
by hand, because the collect pass listed only live jobs and a cancelled one is
not live. And a hung build renewed its claim forever, because a renewal had
no deadline. Each test here drives one whole tick through ``node_agent.main``
against the fake queue and the fake ssh runner, and asserts what reached the
node, the queue and the ledger.

The lease the demo project gets is ``expected_minutes`` 5 at the slack of 2,
so a run launched at ``DEMO_NOW`` is past its lease from ``DEMO_NOW + 601``.
"""

from __future__ import annotations

import pathlib

import pytest
from platform_core.json_utils import JSONObject, dump_json_str, narrow_json_to_str

from fleet.cli import _config, node_agent, node_collect
from fleet.contracts.ledger import LedgerEntry
from fleet.core import _test_hooks, dialect, leases, queue_listing, records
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
from tests._queue_fakes import DEFAULT_JOB_ID, FakeQueue, queue_job
from tests.conftest import DEMO_NOW, DEMO_RUN_ID, FakeRun, ok, pin_clock, retire_replies

__all__ = ["_credentials_in_env", "_sourced_config"]

#: The first second the demo run is past its lease.
PAST_THE_LEASE = DEMO_NOW + 601

#: The job a cancel left behind: terminal, still naming this runner and run.
CANCELLED_JOB: JSONObject = queue_job(
    status="cancelled", node="lavender", runId=DEMO_RUN_ID, claimedBy="fleet-node-lavender"
)

#: The job id of a cancelled row this runner held long ago.
RETIRED_TAG_JOB_ID = "cccccccc-3333-4333-8333-cccccccccccc"

#: That row, still requiring the tag MCPs migration 1135 retired.
RETIRED_TAG_JOB: JSONObject = queue_job(
    id=RETIRED_TAG_JOB_ID,
    status="cancelled",
    node="lavender",
    runId="libs-demo-1756000000",
    claimedBy="fleet-node-lavender",
    requiredTags=["linux", "stack"],
)


def _stop_body(config_path: pathlib.Path) -> str:
    """The stop script lavender is sent for the demo run.

    Args:
        config_path: The workspace document.

    Returns:
        The script's text, as the dialect renders it.
    """
    assert (
        "lavender"
        in _config.load_workspace({_config.CONFIG_FLAG: str(config_path)}).workspace["nodes"]
    )
    return dialect.stop_script(DEMO_RUN_ID)


def _cancelled_page(jobs: list[JSONObject], next_offset: int | None) -> str:
    """One page of the cancelled listing.

    Args:
        jobs: The page's wire rows.
        next_offset: Where the next page begins, or None on the last.

    Returns:
        The rendered ``dispatch_list`` answer.
    """
    return dump_json_str({"jobs": jobs, "pagination": {"nextOffset": next_offset}})


def _ledger(config_path: pathlib.Path) -> tuple[LedgerEntry, ...]:
    """Every ledger row the workspace holds.

    Args:
        config_path: The workspace document.

    Returns:
        The rows, oldest first.
    """
    loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
    return records.read_ledger(loaded.ledger)


def _lease_released(config_path: pathlib.Path, *, now_unix: int) -> bool:
    """Whether the demo run holds no lease at a given moment.

    Args:
        config_path: The workspace document.
        now_unix: The moment asked about. At ``DEMO_NOW`` the lease taken at
            launch is unexpired, so None there means it was released.

    Returns:
        True when no lease names the run.
    """
    loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
    return leases.find_by_run(loaded.leases, run_id=DEMO_RUN_ID, now_unix=now_unix) is None


class TestPastItsLease:
    def test_a_build_still_running_past_its_lease_is_stopped_and_closed_failed(
        self, sourced_config: pathlib.Path
    ) -> None:
        launch(sourced_config)
        pin_clock(PAST_THE_LEASE)
        runner = FakeRun(
            [
                ok(""),
                ok(""),
                ok(""),
                ok("stopped"),
                ok(""),
                ok(PASSING_TAIL + NO_UNIT_MEMORY),
                *retire_replies(),
                *asked(sourced_config, fetch=True),
            ]
        )
        _test_hooks.run = runner
        endpoint = FakeQueue(
            [
                held_answer(taskId=VERDICT_TASK),
                dump_json_str({"job": queue_job(status="failed")}),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        assert runner.stdin[2] == _stop_body(sourced_config).encode("utf-8")
        # The job names a task, so the timed-out verdict reaches its thread
        # through the queue's close (MCPs board task 2fecad69), not a post.
        assert endpoint.tools == ["dispatch_list", "dispatch_report", "dispatch_claim"]
        reason = (
            "LEASE_NOT_HELD: still running 1s past its lease deadline 1757000600, so the runner "
            "ended its process tree; raise libs/demo's expected_minutes if the suite needs longer"
        )
        closed = endpoint.arguments[1]
        line = narrow_json_to_str(closed["detail"])
        assert line.startswith(f"FLEET-CHECK {DEFAULT_JOB_ID[:8]} libs/demo ")
        assert " exit=124 " in line
        assert line.endswith(f" stopped: {reason}")
        assert closed["status"] == "failed"
        assert closed["exitCode"] == node_collect.TIMED_OUT_EXIT_CODE
        last = _ledger(sourced_config)[-1]
        assert last["outcome"] == "failed"
        assert last["exit_code"] == node_collect.TIMED_OUT_EXIT_CODE
        assert last["detail"] == reason
        assert _lease_released(sourced_config, now_unix=PAST_THE_LEASE)

    def test_a_build_at_its_deadline_is_renewed_not_stopped(
        self, sourced_config: pathlib.Path
    ) -> None:
        """The deadline is the last second the lease covers, so the stop
        begins one second after it and not on it."""
        launch(sourced_config)
        pin_clock(PAST_THE_LEASE - 1)
        _test_hooks.run = FakeRun([ok(""), ok(""), *asked(sourced_config, fetch=True)])
        endpoint = FakeQueue(
            [
                held_answer(),
                dump_json_str({"job": queue_job(status="running", node="lavender")}),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_report", "dispatch_claim"]
        assert endpoint.arguments[1]["action"] == "progress"
        assert _ledger(sourced_config)[-1]["outcome"] == "running"


class TestCancelledUnderIt:
    def test_a_run_whose_job_was_cancelled_is_stopped_and_closed_cancelled(
        self, sourced_config: pathlib.Path
    ) -> None:
        launch(sourced_config)
        runner = FakeRun(
            [ok(""), ok("stopped"), *retire_replies(), *asked(sourced_config, fetch=True)]
        )
        _test_hooks.run = runner
        endpoint = FakeQueue(
            [
                dump_json_str({"jobs": []}),
                _cancelled_page([CANCELLED_JOB], None),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_list", "dispatch_claim"]
        assert endpoint.arguments[1] == {
            "claimedBy": "fleet-node-lavender",
            "status": "cancelled",
            "offset": 0,
            "limit": queue_listing.LISTING_PAGE_LIMIT,
            "full": True,
        }
        assert runner.stdin[0] == _stop_body(sourced_config).encode("utf-8")
        # Stopped first, then retired, before the row closed.
        retire_path = f"/home/corvis/fleet/stage/retire-{DEMO_RUN_ID}.sh"
        assert [retire_path in " ".join(call) for call in runner.calls[:4]] == [
            False,
            False,
            True,
            True,
        ]
        last = _ledger(sourced_config)[-1]
        assert last["outcome"] == "cancelled"
        assert last["detail"] == (
            f"queue job {DEFAULT_JOB_ID} was cancelled while it ran; stopped by "
            "fleet-node-lavender; was dispatched by opus-dispatch-0905"
        )
        assert _lease_released(sourced_config, now_unix=DEMO_NOW)

    def test_a_row_naming_a_retired_tag_is_left_out_and_the_run_is_still_stopped(
        self, sourced_config: pathlib.Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """MCPs board task 9f320b7e: six cancelled rows still requiring the
        retired ``stack`` tag ended every diphtheria tick on 2026-12-10. A
        row the runner cannot read is named and left out, and the tick goes
        on to stop the run the readable row names."""
        launch(sourced_config)
        _test_hooks.run = FakeRun(
            [ok(""), ok("stopped"), *retire_replies(), *asked(sourced_config, fetch=True)]
        )
        endpoint = FakeQueue(
            [
                dump_json_str({"jobs": []}),
                _cancelled_page([RETIRED_TAG_JOB, CANCELLED_JOB], None),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        with caplog.at_level("WARNING"):
            assert node_agent.main(node_argv(sourced_config)) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_list", "dispatch_claim"]
        assert _ledger(sourced_config)[-1]["outcome"] == "cancelled"
        assert _lease_released(sourced_config, now_unix=DEMO_NOW)
        refusals = [
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith(f"queue job {RETIRED_TAG_JOB_ID} ")
        ]
        assert len(refusals) == 1
        assert refusals[0].startswith(
            f"queue job {RETIRED_TAG_JOB_ID} is refused from the jobs cancelled under "
            "fleet-node-lavender from offset 0 and left out: "
        )
        assert "requiredTags[1] 'stack' is not one of " in refusals[0]
        assert refusals[0].endswith("; 1 row(s) of it are read")

    def test_the_listing_is_paged_until_the_run_is_found(
        self, sourced_config: pathlib.Path
    ) -> None:
        launch(sourced_config)
        _test_hooks.run = FakeRun(
            [ok(""), ok("stopped"), *retire_replies(), *asked(sourced_config, fetch=True)]
        )
        older = queue_job(status="cancelled", node="lavender", runId="libs-demo-1756000000")
        endpoint = FakeQueue(
            [
                dump_json_str({"jobs": []}),
                _cancelled_page([older], 100),
                _cancelled_page([CANCELLED_JOB], None),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        assert [arguments.get("offset") for arguments in endpoint.arguments[1:3]] == [0, 100]
        assert _ledger(sourced_config)[-1]["outcome"] == "cancelled"

    def test_paging_stops_once_every_candidate_is_accounted_for(
        self, sourced_config: pathlib.Path
    ) -> None:
        """A further page is not asked for when nothing is left to find,
        however long the runner's cancelled history is."""
        launch(sourced_config)
        _test_hooks.run = FakeRun(
            [ok(""), ok("stopped"), *retire_replies(), *asked(sourced_config, fetch=True)]
        )
        endpoint = FakeQueue(
            [
                dump_json_str({"jobs": []}),
                _cancelled_page([CANCELLED_JOB], 100),
                dump_json_str({"claimed": None}),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_list", "dispatch_claim"]

    def test_a_live_run_no_cancelled_job_names_is_left_running(
        self, sourced_config: pathlib.Path
    ) -> None:
        """A run this runner cannot account for, one dispatched by hand with
        fleet-run say, is not this runner's to stop."""
        launch(sourced_config)
        runner = FakeRun(list(PROBED))
        _test_hooks.run = runner
        endpoint = FakeQueue(
            [
                dump_json_str({"jobs": []}),
                _cancelled_page([], None),
                _cancelled_page([], None),
            ]
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        # The lost-run pass asked for the submitter's jobs and found none.
        assert endpoint.arguments[2] == {
            "project": "libs/demo",
            "submittedBy": "opus-dispatch-0905",
            "offset": 0,
            "limit": queue_listing.LISTING_PAGE_LIMIT,
            "full": True,
        }
        assert len(runner.calls) == len(PROBED)
        assert _ledger(sourced_config)[-1]["outcome"] == "running"
        assert not _lease_released(sourced_config, now_unix=DEMO_NOW)

    def test_a_tick_with_no_live_run_asks_the_queue_nothing_about_cancels(
        self, sourced_config: pathlib.Path
    ) -> None:
        _test_hooks.run = FakeRun(asked(sourced_config))
        endpoint = FakeQueue([dump_json_str({"jobs": []}), dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(sourced_config)) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_claim"]
