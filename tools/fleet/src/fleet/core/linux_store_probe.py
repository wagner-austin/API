"""The capacity probe's lines for what the node's MCPs build store holds (MCPs task 5d55c2e1).

WHERE THE STORE IS. The node's cache root is ``<stage_root>/cache``
(:func:`fleet.core.names.cache_root`), and the probe runs as
``<stage_root>/<stem>.sh`` (:func:`fleet.core.dialect.script_path`), so the
inventory maketools writes beside the store is
``$(dirname "$0")/cache/fleet-prepare.inventory.json``, found from the
script's own path with nothing substituted into the probe.

THE OUTPUT. ``prepare_observed=`` the node's clock in epoch seconds, read
before the file, then, when the file is there, ``prepare_inventory=`` its
JSON with its line breaks removed, which leaves the JSON whole because
maketools escapes every line break inside a string. maketools replaces the
file whole (a pending file renamed over it), so the probe reads one write.
:func:`read_store` reads them into a :class:`fleet.contracts.build_store.StoreReading`,
and refuses the node's reading by name when either cannot be read, as
:mod:`fleet.core.probe` refuses every other field.

Since the path is read from the script's own place, a test writes the script
unaltered beside a ``cache`` directory of its own and runs it under ``sh``.
"""

from __future__ import annotations

import re
from typing import Final

from platform_core.json_utils import InvalidJsonError, JSONTypeError

from fleet.contracts.build_store import INVENTORY_NAME, StoreReading, decode_store_inventory
from fleet.core import names

#: Where the probe reads the store's inventory: the cache root beside the script.
STORE_LINE: Final = f'store="$(dirname "$0")/{names.CACHE_DIRECTORY}/{INVENTORY_NAME}"\n'

#: When the probe read the store.
OBSERVED_FIELD: Final = "prepare_observed"

#: The inventory, on one line, printed only when the store holds one.
INVENTORY_FIELD: Final = "prepare_inventory"

#: The probe's build store lines.
STORE_PROBE_PART: Final = (
    STORE_LINE
    + f"printf '{OBSERVED_FIELD}=%s\\n' \"$(date +%s)\"\n"
    + 'if [ -e "$store" ]; then\n'
    + f"  printf '{INVENTORY_FIELD}=%s\\n' \"$(tr -d '\\n' < \"$store\")\"\n"
    + "fi\n"
)

_WHOLE: Final = re.compile(r"[1-9][0-9]*")


def read_store(host: str, fields: dict[str, str]) -> tuple[StoreReading | None, str]:
    """Read what the probe printed of the node's build store.

    Args:
        host: The node, for the message.
        fields: The probe's key=value pairs.

    Returns:
        The reading and an empty string, its inventory None when the store
        held none; or None and the reason, naming the node, when the instant
        is missing or not whole epoch seconds, or the inventory is not one
        maketools writes.
    """
    observed = fields.get(OBSERVED_FIELD)
    if observed is None or _WHOLE.fullmatch(observed) is None:
        return None, f"{host} reported {OBSERVED_FIELD}={observed!r}, which is not epoch seconds"
    text = fields.get(INVENTORY_FIELD)
    if text is None:
        return StoreReading(observed=int(observed), inventory=None), ""
    try:
        inventory = decode_store_inventory(text)
    except (InvalidJsonError, JSONTypeError) as fault:
        return None, f"{host} holds a build store inventory its probe cannot read: {fault}"
    return StoreReading(observed=int(observed), inventory=inventory), ""


__all__ = [
    "INVENTORY_FIELD",
    "OBSERVED_FIELD",
    "STORE_LINE",
    "STORE_PROBE_PART",
    "read_store",
]
