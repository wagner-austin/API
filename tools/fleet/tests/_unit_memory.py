"""Native journal examples, formed independently of the receipt decoder."""

from __future__ import annotations

from platform_core.json_utils import JSONObject, dump_json_str

RUN_ID = "centipede-sedona-1796275831"
UNIT = f"fleet-{RUN_ID}-loopback.service"


def native_record(*, peak: int, swap: int | None, historical: bool = False) -> JSONObject:
    """Build each producer's documented native journal fields.

    Args:
        peak: Measured bytes.
        swap: Measured swap, or unavailable.
        historical: systemd resource log instead of cgroup capture.
    Returns:
        Native journal object with a hand-worked epoch timestamp.
    """
    record: JSONObject = {
        "_BOOT_ID": "b" * 32,
        "__CURSOR": "s=original;i=42",
        "__REALTIME_TIMESTAMP": "1000001",
    }
    if historical:
        record.update(
            {
                "_PID": "1",
                "_UID": "0",
                "UNIT": UNIT,
                "INVOCATION_ID": "a" * 32,
                "MESSAGE_ID": "ae8f7b866b0347b9af31fe1c80b127c0",
                "MEMORY_PEAK": str(peak),
            }
        )
        if swap is not None:
            record["MEMORY_SWAP_PEAK"] = str(swap)
    else:
        record.update(
            {
                "_SYSTEMD_UNIT": UNIT,
                "_SYSTEMD_INVOCATION_ID": "a" * 32,
                "MESSAGE": "FLEET_UNIT_MEMORY "
                + dump_json_str(
                    {
                        "unit": UNIT,
                        "cgroup": "/system.slice/system-dispatch.slice/"
                        f"system-dispatch-checks.slice/{UNIT}",
                        "peakBytes": peak,
                        "swapPeakBytes": swap,
                    }
                ),
            }
        )
    return record


__all__ = ["RUN_ID", "UNIT", "native_record"]
