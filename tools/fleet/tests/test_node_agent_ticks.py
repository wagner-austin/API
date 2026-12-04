"""What a node runner's tick records on the queue (MCPs board task 939ec5c7, A4).

On 2026-10-02 thirteen jobs queued behind four running, and finding out why
each node took nothing meant reading seven runner logs on the hub. Every tick
now records one row through ``dispatch_tick``: the tags its probe detected,
the runs, workers and free memory it holds, the projects it fits, whether it
asked the queue, and the verdict line it logged. These drive whole ticks of
lavender's runner through each gate and assert the exact row each records.
"""

from __future__ import annotations

import pathlib

import pytest
from platform_core.json_utils import JSONObject, dump_json_str, narrow_json_to_str

from fleet.cli import node_agent
from fleet.core import _test_hooks
from tests._node_agent_fixtures import (
    NOTHING_MATCHED,
    PROBED,
    _credentials_in_env,
    _sourced_config,
    node_argv,
)
from tests._queue_fakes import FakeQueue, tick_body
from tests._roll_reads import roll_read
from tests._store_fixtures import EMPTY_STORE_WIRE
from tests._toolchain_fixtures import DIPHTHERIA_2026_09_23, NO_PYTHON
from tests.conftest import CALM, DEMO_PROJECT, PROBE_OK, FakeRun, failed, ok

__all__ = ["_credentials_in_env", "_sourced_config"]

#: lavender's load with 27.0 GB of memory and 860.0 GB of disk free and no
#: live run, PROBE_OK's answer, which publishes no action cache counts and
#: no GPU, and an empty build store.
ROOMY: JSONObject = {
    "runs": 0,
    "workers": 0,
    "freeRamGb": 27.0,
    "freeDiskGb": 860.0,
    "actionCache": None,
    "gpus": [],
    "onBattery": False,
    "prepare": EMPTY_STORE_WIRE,
}


def _ticked(
    config_path: pathlib.Path, runs: list[_test_hooks.CommandResult], replies: list[str]
) -> tuple[FakeQueue, JSONObject]:
    """Run one tick and read the one tick it recorded.

    Args:
        config_path: The workspace document.
        runs: What each ssh call returns, in order.
        replies: What the queue answers, ``dispatch_tick`` aside.

    Returns:
        The queue it spoke to, and its one recorded tick without identity.
    """
    _test_hooks.run = FakeRun(runs)
    endpoint = FakeQueue(replies)
    _test_hooks.http_post = endpoint
    assert node_agent.main(node_argv(config_path)) == 0
    assert len(endpoint.ticks) == 1
    assert endpoint.ticks[0]["agent"] == "fleet-node-lavender"
    return endpoint, tick_body(endpoint.ticks[0])


class TestATickThatClaimsNothing:
    def test_a_silent_node_records_no_load_and_no_tags(self, sourced_config: pathlib.Path) -> None:
        _, tick = _ticked(
            sourced_config,
            [failed(255, "ssh: connect to host lavender: timed out")],
            [dump_json_str({"jobs": []})],
        )

        assert tick == {
            "node": "lavender",
            "tags": [],
            "fits": [],
            "claiming": False,
            "verdict": "did not answer; claiming nothing: ssh to lavender failed while sending "
            "/home/corvis/fleet/stage/fleet-capacity-lavender.sh: ssh: connect to host lavender: "
            "timed out",
        }

    def test_a_toolchain_that_did_not_answer_records_the_load_but_no_tags(
        self, sourced_config: pathlib.Path
    ) -> None:
        _, tick = _ticked(
            sourced_config,
            [ok(""), ok(PROBE_OK), ok(""), ok("banner\n")],
            [dump_json_str({"jobs": []})],
        )

        assert (tick["load"], tick["tags"], tick["claiming"]) == (ROOMY, [], False)
        assert tick["verdict"] == (
            "did not answer the toolchain probe; claiming nothing: NODE_TOOL_MISSING: lavender: "
            "a toolchain probe returned nothing recognisable, so the node was never asked: "
            "'banner'"
        )

    def test_a_node_that_cannot_build_records_why(self, sourced_config: pathlib.Path) -> None:
        _, tick = _ticked(
            sourced_config,
            [ok(""), ok(PROBE_OK), ok(""), ok(NO_PYTHON)],
            [dump_json_str({"jobs": []})],
        )

        assert (tick["load"], tick["tags"], tick["fits"]) == (ROOMY, [], [])
        assert narrow_json_to_str(tick["verdict"]).startswith(
            "cannot build; claiming nothing: NODE_TOOL_MISSING: "
        )

    @pytest.mark.parametrize(
        ("free", "verdict"),
        [
            (
                "2.2",
                "has room for nothing; claiming nothing: NODE_OWNER_RESERVED: lavender has 2.2 GB "
                "free",
            ),
            (
                "6.0",
                "has room for one worker but not for any project's minimum; claiming nothing",
            ),
        ],
        ids=["room for nothing", "room for no project's minimum"],
    )
    def test_a_full_node_records_its_tags_and_free_memory(
        self, sourced_config: pathlib.Path, free: str, verdict: str
    ) -> None:
        endpoint, tick = _ticked(
            sourced_config,
            [
                ok(""),
                ok(f"free_ram_gb={free}\nfree_disk_gb=860.0\nreserved_cores=0\n{CALM}"),
                ok(""),
                ok(DIPHTHERIA_2026_09_23),
            ],
            [dump_json_str({"jobs": []})],
        )

        assert endpoint.tools == ["dispatch_list"]
        assert (tick["tags"], tick["fits"], tick["claiming"]) == (["linux"], [], False)
        assert tick["load"] == {
            "runs": 0,
            "workers": 0,
            "freeRamGb": float(free),
            "freeDiskGb": 860.0,
            "actionCache": None,
            "gpus": [],
            "onBattery": False,
            "prepare": EMPTY_STORE_WIRE,
        }
        assert narrow_json_to_str(tick["verdict"]).startswith(verdict)

    def test_a_node_on_its_battery_records_the_reading_and_claims_nothing(
        self, sourced_config: pathlib.Path
    ) -> None:
        """MCPs board task 3268afdf: the queue keeps this tick in its history
        (MCPs mig 903), so an audit reads the refusal and the power reading
        after the next tick has replaced it."""
        endpoint, tick = _ticked(
            sourced_config,
            [
                ok(""),
                ok(PROBE_OK.replace("on_battery=no", "on_battery=yes")),
                ok(""),
                ok(DIPHTHERIA_2026_09_23),
            ],
            [dump_json_str({"jobs": []})],
        )

        assert endpoint.tools == ["dispatch_list"]
        assert (tick["load"], tick["claiming"]) == ({**ROOMY, "onBattery": True}, False)
        assert narrow_json_to_str(tick["verdict"]).startswith(
            "has room for nothing; claiming nothing: NODE_ON_BATTERY: lavender is running on its "
            "battery"
        )

    def test_a_node_that_reaches_no_package_index_asks_the_queue_for_nothing(
        self, sourced_config: pathlib.Path
    ) -> None:
        """MCPs board task e70cdf05: lavender at 04:00Z on 2026-11-25, its IPv4
        lease lost, answering ssh while neither index's name resolved. The
        tick records the refusal as its verdict, and no claim is asked for, so
        the queue hands the node no check."""
        lost = PROBE_OK.replace("egress_0=0 ", "egress_0=6 ").replace("egress_1=0 ", "egress_1=6 ")
        endpoint, tick = _ticked(
            sourced_config,
            [ok(""), ok(lost), ok(""), ok(DIPHTHERIA_2026_09_23)],
            [dump_json_str({"jobs": []})],
        )

        assert endpoint.tools == ["dispatch_list"]
        assert (tick["load"], tick["fits"], tick["claiming"]) == (ROOMY, [], False)
        assert tick["verdict"] == (
            "has room for nothing; claiming nothing: NODE_EGRESS_LOST: lavender cannot reach the "
            "internet: https://pypi.org/simple/pip/ could not resolve its host (curl exit 6); "
            "https://registry.npmjs.org/ could not resolve its host (curl exit 6). Every check's "
            "setup downloads what its lockfile pins from these indexes, so a check placed here "
            "would fail as its package's own red. It takes the next job once one answers."
        )


class TestATickThatAsksTheQueue:
    def test_an_empty_lane_records_the_fitting_projects_it_asked_for(
        self, sourced_config: pathlib.Path
    ) -> None:
        endpoint, tick = _ticked(
            sourced_config,
            [*PROBED, *roll_read(sourced_config)],
            [dump_json_str({"jobs": []}), dump_json_str({"claimed": None})],
        )

        assert endpoint.tools == ["dispatch_list", "dispatch_claim"]
        assert tick == {
            "node": "lavender",
            "tags": ["linux"],
            "fits": [DEMO_PROJECT],
            "load": ROOMY,
            "claiming": True,
            "verdict": NOTHING_MATCHED.removeprefix("lavender "),
        }
