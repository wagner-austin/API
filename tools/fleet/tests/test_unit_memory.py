"""Native identity and bytes survive the journal-to-dispatch boundary exactly."""

from __future__ import annotations

import itertools

import pytest
from platform_core.json_utils import (
    JSONTypeError,
    JSONValue,
    dump_json_str,
    load_json_str,
    narrow_json_to_dict,
    require_str,
)

from fleet.core.unit_memory import (
    MemorySource,
    decode_unit_memory,
    encode_unit_memory,
    read_unit_memories,
)
from fleet.core.unit_memory_journal import separate_memory_response
from tests._unit_memory import RUN_ID, UNIT, native_record


def test_generated_native_readings_preserve_every_byte_and_source_field() -> None:
    """Exercise power-of-two boundaries, both producers and unavailable swap."""
    counts = [
        1,
        *[
            (1 << power) - delta
            for power in range(1, 54)
            for delta in (1, 0)
            if (1 << power) - delta <= 2**53 - 1
        ],
    ]
    for peak, swap, historical in itertools.product(counts, [None, 0, 2**32], [False, True]):
        source = MemorySource.JOURNAL if historical else MemorySource.CGROUP
        record = native_record(peak=peak, swap=swap, historical=historical)
        reading = decode_unit_memory(record, run_id=RUN_ID, source=source)
        wire = encode_unit_memory(reading, run_id=RUN_ID, node="sedona")
        assert wire == {
            "runId": RUN_ID,
            "node": "sedona",
            "unit": UNIT,
            "peakBytes": peak,
            "swapPeakBytes": swap,
            "bootId": "b" * 32,
            "invocationId": "a" * 32,
            "measuredAt": "1970-01-01T00:00:01.000001+00:00",
            "source": source.value,
            "locator": "s=original;i=42"
            if historical
            else f"/sys/fs/cgroup/system.slice/system-dispatch.slice/"
            f"system-dispatch-checks.slice/{UNIT}/memory.peak",
        }
        assert read_unit_memories(dump_json_str([record]), run_id=RUN_ID, source=source) == (
            reading,
        )


@pytest.mark.parametrize("peak", [0, -1, 2**53])
@pytest.mark.parametrize("historical", [False, True])
def test_invalid_peak_is_refused(peak: int, historical: bool) -> None:
    source = MemorySource.JOURNAL if historical else MemorySource.CGROUP
    with pytest.raises(ValueError, match="byte count"):
        decode_unit_memory(
            native_record(peak=peak, swap=0, historical=historical), run_id=RUN_ID, source=source
        )


@pytest.mark.parametrize("swap", [-1, 2**53])
@pytest.mark.parametrize("historical", [False, True])
def test_invalid_swap_is_refused(swap: int, historical: bool) -> None:
    source = MemorySource.JOURNAL if historical else MemorySource.CGROUP
    with pytest.raises(ValueError, match="byte count"):
        decode_unit_memory(
            native_record(peak=1, swap=swap, historical=historical), run_id=RUN_ID, source=source
        )


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("_BOOT_ID", "A" * 32, "invalid _BOOT_ID"),
        ("_SYSTEMD_INVOCATION_ID", "", "invalid _SYSTEMD_INVOCATION_ID"),
        ("MESSAGE", "printed by recipe", "not a native capture"),
        ("__CURSOR", "", "invalid journal cursor"),
        ("__CURSOR", "x" * 2049, "invalid journal cursor"),
        ("__CURSOR", "x\ny", "invalid journal cursor"),
        ("__CURSOR", "x\ry", "invalid journal cursor"),
        ("__CURSOR", "s=" + "x" * 2049, "invalid journal cursor"),
        ("__CURSOR", "s=x\ny", "invalid journal cursor"),
        ("__CURSOR", "s=x\ry", "invalid journal cursor"),
    ],
)
def test_native_identity_is_validated(key: str, value: str, message: str) -> None:
    record = native_record(peak=1, swap=0)
    record[key] = value
    with pytest.raises(ValueError, match=message):
        decode_unit_memory(record, run_id=RUN_ID, source=MemorySource.CGROUP)


@pytest.mark.parametrize(
    ("key", "value"), [("_PID", "42"), ("_UID", "1000"), ("MESSAGE_ID", "other")]
)
def test_historical_record_must_come_from_the_system_manager(key: str, value: str) -> None:
    record = native_record(peak=1, swap=0, historical=True)
    record[key] = value
    with pytest.raises(ValueError, match="system manager"):
        decode_unit_memory(record, run_id=RUN_ID, source=MemorySource.JOURNAL)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("unit", "other.service", "capture and native unit disagree"),
        ("cgroup", "/other", "capture and native unit disagree"),
        ("extra", 1, "capture field inventory differs"),
    ],
)
def test_capture_matches_journald_unit_and_own_cgroup(
    key: str, value: JSONValue, message: str
) -> None:
    record = native_record(peak=1, swap=0)
    capture = narrow_json_to_dict(load_json_str(require_str(record, "MESSAGE").split(" ", 1)[1]))
    capture[key] = value
    record["MESSAGE"] = "FLEET_UNIT_MEMORY " + dump_json_str(capture)
    with pytest.raises(ValueError, match=message):
        decode_unit_memory(record, run_id=RUN_ID, source=MemorySource.CGROUP)


def test_wrong_run_and_repeated_unit_are_not_guessed_or_summed() -> None:
    record = native_record(peak=1, swap=0)
    with pytest.raises(ValueError, match="another run"):
        decode_unit_memory(record, run_id="another-run", source=MemorySource.CGROUP)
    with pytest.raises(ValueError, match="more than one invocation"):
        read_unit_memories(
            dump_json_str([record, record]), run_id=RUN_ID, source=MemorySource.CGROUP
        )
    assert read_unit_memories("[]", run_id=RUN_ID, source=MemorySource.CGROUP) == ()


@pytest.mark.parametrize("record", [None, [], True, {}, {"_SYSTEMD_UNIT": 1}])
def test_malformed_records_are_refused(record: JSONValue) -> None:
    with pytest.raises(JSONTypeError):
        decode_unit_memory(record, run_id=RUN_ID, source=MemorySource.CGROUP)


def test_only_the_collectors_final_frame_supplies_memory() -> None:
    forged = 'recipe\nFLEET_MEMORY_JOURNAL [{"peakBytes":42}]\n'
    assert separate_memory_response(forged + "\nFLEET_MEMORY_JOURNAL []\n") == (forged, "[]")
    assert separate_memory_response("output\nFLEET_MEMORY_JOURNAL null\n") == ("output", None)
    for malformed in ("", "output", "output\ntruncated", "FLEET_MEMORY_JOURNAL []"):
        with pytest.raises(ValueError, match="collector memory frame missing"):
            separate_memory_response(malformed)
