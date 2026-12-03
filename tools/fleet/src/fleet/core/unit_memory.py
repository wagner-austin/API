"""Validate native per-unit memory evidence without trusting recipe output.

The capture helper reads cgroup v2 at ExecStopPost; journald supplies its
identity. Explicit historical recovery instead reads systemd's own resource
record. These are distinct sources, never substitutes tried on parse failure.
"""

from __future__ import annotations

import datetime
import re
from enum import StrEnum
from typing import NamedTuple

from platform_core.json_utils import (
    JSONObject,
    JSONValue,
    load_json_str,
    narrow_json_to_dict,
    narrow_json_to_list,
    require_int,
    require_str,
)

from fleet.core import names

MAX_BYTES = 2**53 - 1
IDENTIFIER = re.compile(r"[0-9a-f]{32}")
CAPTURE_MARKER = "FLEET_UNIT_MEMORY "
JOURNAL_MARKER = "FLEET_MEMORY_JOURNAL "
RESOURCE_MESSAGE_ID = "ae8f7b866b0347b9af31fe1c80b127c0"


class MemorySource(StrEnum):
    """Native producers admitted by the immutable dispatch receipt contract."""

    CGROUP = "cgroup-v2"
    JOURNAL = "systemd-journal"


class UnitMemory(NamedTuple):
    """One unit's reading and the original journal record identifying it."""

    unit: str
    peak_bytes: int
    swap_peak_bytes: int | None
    boot_id: str
    invocation_id: str
    measured_at: str
    source: MemorySource
    locator: str


def _bytes(value: int, *, minimum: int) -> int:
    """Require a byte count representable exactly by the queue's JSON contract.

    Args:
        value: Decoded integer.
        minimum: One for measured memory, zero for measured swap.
    Returns:
        The unchanged count.
    Raises:
        ValueError: A count is outside the admitted interval.
    """
    if not minimum <= value <= MAX_BYTES:
        raise ValueError(f"FLEET_MEMORY_INVALID: byte count {value} outside native range")
    return value


def _id(record: JSONObject, key: str) -> str:
    """Require a journal boot or invocation identity.

    Args:
        record: Native JSON journal entry.
        key: Identity field.
    Returns:
        Its unchanged 32-digit lowercase hexadecimal value.
    Raises:
        ValueError: Invalid identity.
        TypeError: Missing or non-string field.
    """
    value = require_str(record, key)
    if IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"FLEET_MEMORY_INVALID: invalid {key}")
    return value


def decode_unit_memory(value: JSONValue, *, run_id: str, source: MemorySource) -> UnitMemory:
    """Read one native entry, binding its unit to this exact run.

    Args:
        value: A JSON journal entry read independently of recipe output.
        run_id: Original dispatch run.
        source: Explicit producer, never inferred as a fallback.
    Returns:
        One immutable unit reading.
    Raises:
        ValueError: Wrong identity, source, unit, cgroup or byte count.
        TypeError: Malformed native fields.
    """
    record = narrow_json_to_dict(value)
    if source is MemorySource.CGROUP:
        unit = require_str(record, "_SYSTEMD_UNIT")
        invocation = _id(record, "_SYSTEMD_INVOCATION_ID")
        message = require_str(record, "MESSAGE")
        if not message.startswith(CAPTURE_MARKER):
            raise ValueError("FLEET_MEMORY_INVALID: not a native capture record")
        capture = narrow_json_to_dict(load_json_str(message[len(CAPTURE_MARKER) :]))
        if set(capture) != {"unit", "cgroup", "peakBytes", "swapPeakBytes"}:
            raise ValueError("FLEET_MEMORY_INVALID: capture field inventory differs")
        cgroup = f"/system.slice/system-dispatch.slice/system-dispatch-checks.slice/{unit}"
        if require_str(capture, "unit") != unit or require_str(capture, "cgroup") != cgroup:
            raise ValueError("FLEET_MEMORY_INVALID: capture and native unit disagree")
        peak = _bytes(require_int(capture, "peakBytes"), minimum=1)
        swap_value = capture["swapPeakBytes"]
        swap = (
            None if swap_value is None else _bytes(require_int(capture, "swapPeakBytes"), minimum=0)
        )
        locator = f"/sys/fs/cgroup{cgroup}/memory.peak"
    else:
        unit = require_str(record, "UNIT")
        invocation = _id(record, "INVOCATION_ID")
        if (
            require_str(record, "_PID"),
            require_str(record, "_UID"),
            require_str(record, "MESSAGE_ID"),
        ) != ("1", "0", RESOURCE_MESSAGE_ID):
            raise ValueError("FLEET_MEMORY_INVALID: not the system manager's resource record")
        peak = _bytes(int(require_str(record, "MEMORY_PEAK")), minimum=1)
        swap_text = record.get("MEMORY_SWAP_PEAK")
        swap = (
            None
            if swap_text is None
            else _bytes(int(require_str(record, "MEMORY_SWAP_PEAK")), minimum=0)
        )
        locator = require_str(record, "__CURSOR")
    base = names.task_name(run_id)
    if unit not in (f"{base}.service", f"{base}-loopback.service"):
        raise ValueError("FLEET_MEMORY_INVALID: unit belongs to another run")
    cursor = require_str(record, "__CURSOR")
    if not cursor.startswith("s=") or len(cursor) > 2048 or "\n" in cursor or "\r" in cursor:
        raise ValueError("FLEET_MEMORY_INVALID: invalid journal cursor")
    micros = int(require_str(record, "__REALTIME_TIMESTAMP"))
    instant = datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC) + datetime.timedelta(
        microseconds=micros
    )
    return UnitMemory(
        unit,
        peak,
        swap,
        _id(record, "_BOOT_ID"),
        invocation,
        instant.isoformat(),
        source,
        locator,
    )


def encode_unit_memory(reading: UnitMemory, *, run_id: str, node: str) -> JSONObject:
    """Encode exactly the existing dispatch memory action's wire contract.

    Args:
        reading: Validated original unit reading.
        run_id: Original run checked by the decoder.
        node: Original node of the queue job.
    Returns:
        The memory action's receipt, with no summed peak or terminal result.
    """
    return {
        "runId": run_id,
        "node": node,
        "unit": reading.unit,
        "peakBytes": reading.peak_bytes,
        "swapPeakBytes": reading.swap_peak_bytes,
        "bootId": reading.boot_id,
        "invocationId": reading.invocation_id,
        "measuredAt": reading.measured_at,
        "source": reading.source.value,
        "locator": reading.locator,
    }


def read_unit_memories(raw: str, *, run_id: str, source: MemorySource) -> tuple[UnitMemory, ...]:
    """Decode a collector-owned JSON array and reject ambiguous unit invocations.

    Args:
        raw: Journal entries, already separated from the transcript.
        run_id: Original run.
        source: Explicit producer.
    Returns:
        Distinct original units, empty when no native reading was retained.
    Raises:
        ValueError: Multiple readings claim one unit, or a reading is invalid.
        TypeError: Invalid array or native fields.
    """
    readings = tuple(
        decode_unit_memory(value, run_id=run_id, source=source)
        for value in narrow_json_to_list(load_json_str(raw))
    )
    if len({reading.unit for reading in readings}) != len(readings):
        raise ValueError("FLEET_MEMORY_INVALID: more than one invocation or receipt for a unit")
    return readings


__all__ = [
    "CAPTURE_MARKER",
    "IDENTIFIER",
    "JOURNAL_MARKER",
    "MAX_BYTES",
    "RESOURCE_MESSAGE_ID",
    "MemorySource",
    "UnitMemory",
    "decode_unit_memory",
    "encode_unit_memory",
    "read_unit_memories",
]
