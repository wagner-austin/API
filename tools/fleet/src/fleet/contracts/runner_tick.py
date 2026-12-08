"""What a node runner records about one tick (MCPs board task 939ec5c7, A4).

Each runner probes its node and decides whether to claim every three
minutes, and until now the answer lived only in that runner's daily log on
the hub: on 2026-10-02 thirteen jobs queued behind four running and finding
out why each node took nothing meant reading seven logs. The runner now
sends this record through MCPs ``dispatch_tick`` at the end of every tick,
which keeps one row per runner (MCPs mig 640), and ``fleet_status`` renders
them node by node: the tags its probe detected, the runs and workers it
holds, its free memory and free disk (MCPs board task b109a596), its CI
runners' use of the action archive cache (MCPs board task ce2b92e0), its GPUs
and their free memory (MCPs board task b4d5ca0f), whether it runs on its
battery (MCPs board task 3268afdf), the
projects it could launch and why it is or is not claiming. The queue also
appends every tick to a 30-day history (MCPs mig 903), so what a node did
across a window outlives the next tick.
"""

from __future__ import annotations

from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    load_json_str,
    require_bool,
    require_dict,
    require_float,
    require_int,
    require_str,
    require_str_list,
)
from typing_extensions import TypedDict

from fleet.contracts.action_cache import (
    ActionCacheCounts,
    decode_action_cache,
    encode_action_cache,
)
from fleet.contracts.build_store import TickPrepare, decode_tick_prepare, encode_tick_prepare
from fleet.contracts.gpu_reading import GpuReading, decode_gpus, encode_gpus
from fleet.contracts.host_environment import decode_host_environment, encode_host_environment
from fleet.contracts.tags import NodeTag, decode_required_tags, encode_tags


class TickLoad(TypedDict):
    """What a runner's node holds and has free this tick.

    Attributes:
        runs: The fleet runs live on it.
        workers: The workers those runs were granted.
        free_ram_gb: The memory its capacity probe read free.
        free_disk_gb: The space its capacity probe read free on the node's
            staging drive (MCPs board task b109a596, A1): the operator, by
            text on 2026-10-03, "howcome you can't see the pcs?".
        action_cache: The node's CI runners and the action archive cache
            (:mod:`fleet.contracts.action_cache`, MCPs board task ce2b92e0),
            or None when the node publishes no counts.
        gpus: Every GPU on the node with its memory when a driver counter
            reads it (:mod:`fleet.contracts.gpu_reading`, MCPs board task
            b4d5ca0f, MCPs mig 895); empty for a node with none.
        on_battery: Whether its capacity probe read the node running from
            its battery, a system battery discharging while no external
            supply reads online (MCPs board task 3268afdf, MCPs mig 903),
            the reading the runner refuses a node on (NODE_ON_BATTERY);
            False on mains and on a node with no battery.
            The queue keeps it in each tick's history, so an audit can read
            a node's power source at every tick of a window.
        prepare: What the node's MCPs build store holds, each workspace's
            own build named by the registry projects that build it
            (:mod:`fleet.contracts.build_store`, MCPs board task 5d55c2e1,
            MCPs mig 1087), which the queue's claim reads to leave a check
            to a node holding more of its build.
    """

    runs: int
    workers: int
    free_ram_gb: float
    free_disk_gb: float
    action_cache: ActionCacheCounts | None
    gpus: tuple[GpuReading, ...]
    on_battery: bool
    prepare: TickPrepare
    host_environment: dict[str, str] | None


class RunnerTick(TypedDict):
    """One tick of one node runner.

    Attributes:
        node: The node it serves.
        tags: The tags its probe detected this tick, in vocabulary order;
            empty when the tick ended before its toolchain probe.
        fits: The projects its node could launch now; empty when it fits
            none or the tick ended earlier.
        load: What the node holds, or None when it did not answer its probe.
        claiming: Whether this tick asked the queue for a job.
        verdict: The line saying why it is or is not claiming.
    """

    node: str
    tags: tuple[NodeTag, ...]
    fits: tuple[str, ...]
    load: TickLoad | None
    claiming: bool
    verdict: str


def encode_runner_tick(tick: RunnerTick) -> JSONObject:
    """Encode a tick as ``dispatch_tick``'s arguments, identity aside.

    Args:
        tick: The tick.

    Returns:
        The arguments; ``load`` is omitted when the node did not answer,
        since the tool's schema is strict and reads an absent load as none.
    """
    encoded: JSONObject = {
        "node": tick["node"],
        "tags": encode_tags(tick["tags"]),
        "fits": list(tick["fits"]),
        "claiming": tick["claiming"],
        "verdict": tick["verdict"],
    }
    load = tick["load"]
    if load is not None:
        encoded_load: JSONObject = {
            "runs": load["runs"],
            "workers": load["workers"],
            "freeRamGb": load["free_ram_gb"],
            "freeDiskGb": load["free_disk_gb"],
            "actionCache": encode_action_cache(load["action_cache"]),
            "gpus": encode_gpus(load["gpus"]),
            "onBattery": load["on_battery"],
            "prepare": encode_tick_prepare(load["prepare"]),
        }
        host_env = encode_host_environment(load["host_environment"])
        if host_env is not None:
            encoded_load["hostEnvironment"] = host_env
        encoded["load"] = encoded_load
    return encoded


def decode_runner_tick(value: JSONValue) -> RunnerTick:
    """Decode a tick from the shape :func:`encode_runner_tick` writes.

    Args:
        value: The encoded tick.

    Returns:
        The tick.

    Raises:
        JSONTypeError: If it or its load is not an object, a field is missing
            or mistyped, its tags repeat or leave the vocabulary, or its build
            store reading fails :func:`fleet.contracts.build_store.decode_tick_prepare`.
    """
    if not isinstance(value, dict):
        raise JSONTypeError(f"runner tick must be a JSON object, got {type(value).__name__}")
    raw_load = value.get("load")
    load: TickLoad | None = None
    if raw_load is not None:
        if not isinstance(raw_load, dict):
            raise JSONTypeError(f"load must be a JSON object, got {type(raw_load).__name__}")
        if "actionCache" not in raw_load:
            raise JSONTypeError(
                "load.actionCache is missing; a tick carries the node's action cache counts "
                "or null when it publishes none"
            )
        if "gpus" not in raw_load:
            raise JSONTypeError(
                "load.gpus is missing; a tick carries every GPU its probe read, [] for none"
            )
        if "prepare" not in raw_load:
            raise JSONTypeError(
                "load.prepare is missing; a tick carries its node's build store reading, its "
                "inventory null when the store holds none"
            )
        load = TickLoad(
            runs=require_int(raw_load, "runs"),
            workers=require_int(raw_load, "workers"),
            free_ram_gb=require_float(raw_load, "freeRamGb"),
            free_disk_gb=require_float(raw_load, "freeDiskGb"),
            action_cache=decode_action_cache(raw_load["actionCache"]),
            gpus=decode_gpus(raw_load["gpus"]),
            on_battery=require_bool(raw_load, "onBattery"),
            prepare=decode_tick_prepare(raw_load["prepare"]),
            host_environment=decode_host_environment(
                raw_load.get("hostEnvironment"), field="load.hostEnvironment"
            ),
        )
    return RunnerTick(
        node=require_str(value, "node"),
        tags=decode_required_tags(value.get("tags"), field="tags"),
        fits=tuple(require_str_list(value, "fits")),
        load=load,
        claiming=require_bool(value, "claiming"),
        verdict=require_str(value, "verdict"),
    )


def decode_recorded_at(answer: str) -> str:
    """Read when ``dispatch_tick`` stored a tick, from its answer.

    Args:
        answer: The tool's text: JSON whose ``tick`` object carries the
            stored row, ``tickedAt`` among it.

    Returns:
        The stored row's ``tickedAt``, the instant ``fleet_status`` ages it
        from.

    Raises:
        InvalidJsonError: If the answer is not JSON.
        JSONTypeError: If it is not an object holding a ``tick`` object with
            a string ``tickedAt``.
    """
    body = load_json_str(answer)
    if not isinstance(body, dict):
        raise JSONTypeError(f"dispatch_tick must answer an object, got {type(body).__name__}")
    return require_str(require_dict(body, "tick"), "tickedAt")


__all__ = [
    "RunnerTick",
    "TickLoad",
    "decode_recorded_at",
    "decode_runner_tick",
    "encode_runner_tick",
]
