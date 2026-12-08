"""The runner tick's wire shape and the queue call that records it (MCPs 939ec5c7, A4)."""

from __future__ import annotations

import pytest
from platform_core.errors import AppError
from platform_core.json_utils import (
    InvalidJsonError,
    JSONObject,
    JSONTypeError,
    JSONValue,
    dump_json_str,
)

from fleet.contracts.action_cache import ActionCacheCounts
from fleet.contracts.build_store import ProjectBuild, StoredBuild, TickInventory, TickPrepare
from fleet.contracts.gpu_reading import GpuMemory, GpuReading, GpuSource
from fleet.contracts.runner_tick import (
    RunnerTick,
    TickLoad,
    decode_recorded_at,
    decode_runner_tick,
    encode_runner_tick,
)
from fleet.contracts.tags import NodeTag
from fleet.core import _test_hooks, tick_report
from tests._queue_fakes import (
    QUEUE_CREDENTIALS,
    RUNNER_IDENTITY,
    TICKED_AT,
    FakeQueue,
    FakeRefusingQueue,
)

#: sedona's card as nvidia-smi read it over ssh on 2026-11-02: 8192 MiB, 7828 free.
SEDONA_GPU = GpuReading(
    address="0000:01:00.0",
    vendor="nvidia",
    name="NVIDIA GeForce RTX 3070 Ti Laptop GPU",
    driver="nvidia",
    memory=GpuMemory(
        source=GpuSource.NVIDIA_SMI, total_bytes=8192 * 1048576, free_bytes=7828 * 1048576
    ),
)

#: The same card encoded as dispatch_tick's load carries it.
SEDONA_GPU_WIRE: JSONObject = {
    "address": "0000:01:00.0",
    "vendor": "nvidia",
    "name": "NVIDIA GeForce RTX 3070 Ti Laptop GPU",
    "driver": "nvidia",
    "memory": {"source": "nvidia-smi", "totalBytes": 8589934592, "freeBytes": 8208252928},
}

#: A build key, as maketools' sha256 of a build's inputs spells one.
WIKI_CHECK_KEY = "ac124ecdb3e5" + "0" * 52

#: sedona's store holding wiki-check-mcp's own build, read a minute after it
#: was written.
SEDONA_PREPARE = TickPrepare(
    observed=1796368242,
    inventory=TickInventory(
        written=1796368182,
        builds=(StoredBuild(key=WIKI_CHECK_KEY, packages=("mcp-shared", "packages/db")),),
        projects=(
            ProjectBuild(
                project="MCPs/wiki-check-mcp",
                key=WIKI_CHECK_KEY,
                planned=("mcp-shared", "packages/db", "wiki-check-mcp"),
            ),
        ),
    ),
)

#: The same reading as dispatch_tick's load carries it.
SEDONA_PREPARE_WIRE: JSONObject = {
    "observed": 1796368242,
    "inventory": {
        "written": 1796368182,
        "builds": [{"key": WIKI_CHECK_KEY, "packages": ["mcp-shared", "packages/db"]}],
        "projects": [
            {
                "project": "MCPs/wiki-check-mcp",
                "key": WIKI_CHECK_KEY,
                "planned": ["mcp-shared", "packages/db", "wiki-check-mcp"],
            }
        ],
    },
}

#: A store holding no inventory, read at the same instant.
NO_INVENTORY = TickPrepare(observed=1796368242, inventory=None)

#: sedona's tick when its runner could claim two projects.
SEDONA = RunnerTick(
    node="sedona",
    tags=(NodeTag.CXX, NodeTag.GPU, NodeTag.LINUX),
    fits=("libs/platform_core", "tools/fleet"),
    load=TickLoad(
        runs=1,
        workers=8,
        free_ram_gb=9.5,
        free_disk_gb=412.5,
        action_cache=None,
        gpus=(SEDONA_GPU,),
        on_battery=False,
        prepare=SEDONA_PREPARE,
        host_environment=None,
    ),
    claiming=True,
    verdict="sedona asked for 2 fitting project(s); nothing in the node lane matched",
)

#: lavender-wsl's tick on 2026-10-15, its eight runners reading the cache.
LAVENDER = RunnerTick(
    node="lavender-wsl",
    tags=(NodeTag.LINUX, NodeTag.DOCKER),
    fits=("tools/fleet-execution-linux",),
    load=TickLoad(
        runs=2,
        workers=4,
        free_ram_gb=11.0,
        free_disk_gb=150.0,
        action_cache=ActionCacheCounts(runners=8, reading=8, served=8, missed=0),
        gpus=(),
        on_battery=False,
        prepare=NO_INVENTORY,
        host_environment=None,
    ),
    claiming=True,
    verdict="lavender-wsl asked for 1 fitting project(s)",
)

#: loki's tick on its battery on 2026-11-03 at 18:26:52Z, refused.
LOKI_ON_BATTERY = RunnerTick(
    node="loki",
    tags=(NodeTag.LINUX, NodeTag.NIXOS_TEST),
    fits=(),
    load=TickLoad(
        runs=0,
        workers=0,
        free_ram_gb=40.0,
        free_disk_gb=300.0,
        action_cache=None,
        gpus=(),
        on_battery=True,
        prepare=NO_INVENTORY,
        host_environment=None,
    ),
    claiming=False,
    verdict=(
        "has room for nothing; claiming nothing: NODE_ON_BATTERY: loki is running on its battery"
    ),
)

#: Counts that cannot describe one set of runners: more reading than counted.
OVERCOUNTED: JSONObject = {"runners": 8, "reading": 9, "served": 0, "missed": 0}


def _sedona_load(action_cache: JSONValue, gpus: JSONValue) -> JSONObject:
    """sedona's encoded load carrying the given ``actionCache`` and ``gpus``.

    Args:
        action_cache: What the load's ``actionCache`` holds.
        gpus: What the load's ``gpus`` holds.

    Returns:
        The load as the wire carries it.
    """
    return {
        "runs": 1,
        "workers": 8,
        "freeRamGb": 9.5,
        "freeDiskGb": 412.5,
        "actionCache": action_cache,
        "gpus": gpus,
        "onBattery": False,
        "prepare": SEDONA_PREPARE_WIRE,
    }


#: A node that did not answer its probe.
SILENT = RunnerTick(
    node="sedona",
    tags=(),
    fits=(),
    load=None,
    claiming=False,
    verdict="did not answer; claiming nothing: ssh timed out",
)


class TestTheWireShape:
    def test_a_tick_encodes_to_dispatch_tick_s_arguments(self) -> None:
        """No ``elevated`` field: MCPs' dispatch_tick refuses one since MCPs
        board task f36daa1c, and no runner is elevated since board task
        e705f08c."""
        assert encode_runner_tick(SEDONA) == {
            "node": "sedona",
            "tags": ["cxx", "gpu", "linux"],
            "fits": ["libs/platform_core", "tools/fleet"],
            "claiming": True,
            "verdict": SEDONA["verdict"],
            "load": {
                "runs": 1,
                "workers": 8,
                "freeRamGb": 9.5,
                "freeDiskGb": 412.5,
                "actionCache": None,
                "gpus": [SEDONA_GPU_WIRE],
                "onBattery": False,
                "prepare": SEDONA_PREPARE_WIRE,
            },
        }

    def test_a_runner_host_s_action_cache_counts_ride_in_its_load(self) -> None:
        assert encode_runner_tick(LAVENDER)["load"] == {
            "runs": 2,
            "workers": 4,
            "freeRamGb": 11.0,
            "freeDiskGb": 150.0,
            "actionCache": {"runners": 8, "reading": 8, "served": 8, "missed": 0},
            "gpus": [],
            "onBattery": False,
            "prepare": {"observed": 1796368242, "inventory": None},
        }

    def test_a_node_on_its_battery_says_so_in_its_load(self) -> None:
        """The queue keeps it in the tick's history (MCPs mig 903)."""
        assert encode_runner_tick(LOKI_ON_BATTERY)["load"] == {
            "runs": 0,
            "workers": 0,
            "freeRamGb": 40.0,
            "freeDiskGb": 300.0,
            "actionCache": None,
            "gpus": [],
            "onBattery": True,
            "prepare": {"observed": 1796368242, "inventory": None},
        }

    def test_a_silent_node_omits_its_load(self) -> None:
        assert "load" not in encode_runner_tick(SILENT)

    @pytest.mark.parametrize(
        "tick",
        [SEDONA, LAVENDER, LOKI_ON_BATTERY, SILENT],
        ids=["with load", "with cache counts", "on battery", "without load"],
    )
    def test_it_round_trips(self, tick: RunnerTick) -> None:
        assert decode_runner_tick(encode_runner_tick(tick)) == tick

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ([], "runner tick must be a JSON object, got list"),
            ({**encode_runner_tick(SEDONA), "load": 3}, "load must be a JSON object, got int"),
            ({**encode_runner_tick(SEDONA), "tags": ["linux", "linux"]}, "repeats 'linux'"),
            ({**encode_runner_tick(SEDONA), "tags": ["windows"]}, "tags[0] must be one of"),
            ({**encode_runner_tick(SEDONA), "tags": ["quantum"]}, "tags[0] must be one of"),
            (
                {
                    **encode_runner_tick(SEDONA),
                    "load": {"runs": 1, "workers": 8, "freeRamGb": 9.5, "freeDiskGb": 412.5},
                },
                "load.actionCache is missing",
            ),
            (
                {**encode_runner_tick(SEDONA), "load": _sedona_load(8, [])},
                "actionCache must be a JSON object or null, got int",
            ),
            (
                {**encode_runner_tick(SEDONA), "load": _sedona_load(OVERCOUNTED, [])},
                "do not describe one set of runners: 8 runner.s., 9 reading, 0 served, 0 missed",
            ),
            (
                {
                    **encode_runner_tick(SEDONA),
                    "load": {k: v for k, v in _sedona_load(None, []).items() if k != "gpus"},
                },
                "load.gpus is missing",
            ),
            (
                {**encode_runner_tick(SEDONA), "load": _sedona_load(None, {"gpu": 1})},
                "gpus must be a JSON list, got dict",
            ),
            (
                {
                    **encode_runner_tick(SEDONA),
                    "load": _sedona_load(None, [{**SEDONA_GPU_WIRE, "vendor": "NVIDIA"}]),
                },
                "0000:01:00.0's vendor is outside the vocabulary: 'NVIDIA'",
            ),
            (
                {
                    **encode_runner_tick(SEDONA),
                    "load": {k: v for k, v in _sedona_load(None, []).items() if k != "onBattery"},
                },
                "Missing required field 'onBattery'",
            ),
            (
                {
                    **encode_runner_tick(SEDONA),
                    "load": {**_sedona_load(None, []), "onBattery": "Discharging"},
                },
                "Field 'onBattery' must be a boolean, got str",
            ),
            (
                {
                    **encode_runner_tick(SEDONA),
                    "load": {k: v for k, v in _sedona_load(None, []).items() if k != "prepare"},
                },
                "load.prepare is missing",
            ),
            (
                {
                    **encode_runner_tick(SEDONA),
                    "load": {
                        **_sedona_load(None, []),
                        "prepare": {"observed": 0, "inventory": None},
                    },
                },
                "prepare.observed must be epoch seconds above 0, got 0",
            ),
        ],
        ids=[
            "not an object",
            "load not an object",
            "a repeated tag",
            "the retired windows tag",
            "a tag outside the set",
            "no action cache key",
            "action cache not an object",
            "action cache over-counted",
            "no gpus key",
            "gpus not a list",
            "a gpu outside its shape",
            "no onBattery key",
            "onBattery not a bool",
            "no prepare key",
            "a reading before the epoch's first second",
        ],
    )
    def test_a_malformed_tick_is_refused_by_name(self, value: JSONValue, message: str) -> None:
        with pytest.raises(JSONTypeError, match=message.replace("[", r"\[").replace("]", r"\]")):
            decode_runner_tick(value)


class TestTheRecordedAnswer:
    def test_it_reads_when_the_queue_stored_the_tick(self) -> None:
        answer = dump_json_str({"tick": {"runner": "fleet-node-sedona", "tickedAt": TICKED_AT}})

        assert decode_recorded_at(answer) == TICKED_AT

    def test_an_answer_that_is_not_an_object_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="dispatch_tick must answer an object, got list"):
            decode_recorded_at("[]")

    def test_an_answer_that_is_not_json_is_refused(self) -> None:
        with pytest.raises(InvalidJsonError):
            decode_recorded_at("stored")


class TestRecordingATick:
    def test_it_sends_the_tick_under_the_runner_s_identity(self) -> None:
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint

        assert tick_report.record_tick(QUEUE_CREDENTIALS, SEDONA, identity=RUNNER_IDENTITY) == (
            TICKED_AT
        )
        assert endpoint.ticks == [{**encode_runner_tick(SEDONA), **RUNNER_IDENTITY}]

    def test_a_refusal_propagates(self) -> None:
        _test_hooks.http_post = FakeRefusingQueue("verdict must be at most 2000 characters")

        with pytest.raises(AppError, match="verdict must be at most 2000 characters"):
            tick_report.record_tick(QUEUE_CREDENTIALS, SEDONA, identity=RUNNER_IDENTITY)
