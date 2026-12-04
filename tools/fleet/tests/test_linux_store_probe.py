"""The capacity probe's build store lines, RUN under ``sh`` (MCPs board task 5d55c2e1).

Each case writes the lines unaltered as ``<stage>/probe.sh``, the way the
fleet sends the probe to ``<stage_root>/<stem>.sh``, beside a ``cache``
directory holding the store's inventory or none, and reads what they print
through :func:`fleet.core.linux_store_probe.read_store`. The inventory is
lenovold's own file (:data:`tests._store_fixtures.LENOVOLD_INVENTORY`).
"""

from __future__ import annotations

import hashlib
import pathlib
import subprocess
import time

from fleet.contracts.build_store import INVENTORY_NAME, StoreReading
from fleet.core import probe
from fleet.core.dialect import CAPACITY_PROBE_SCRIPT, PROLOGUE, SH_INVOCATION
from fleet.core.linux_capacity_probe import CAPACITY_PROBE_BODY
from fleet.core.linux_store_probe import (
    INVENTORY_FIELD,
    OBSERVED_FIELD,
    STORE_LINE,
    STORE_PROBE_PART,
    read_store,
)
from tests._store_fixtures import (
    LENOVOLD_INVENTORY,
    LENOVOLD_SHA256,
    LENOVOLD_STORE,
    OBSERVED,
)
from tests.conftest import IDLE, PROBE_OK
from tests.test_dialect_linux import fields_of


def _run(stage: pathlib.Path, inventory: str | None) -> dict[str, str]:
    """Run the store lines from ``stage``, beside a cache holding ``inventory``.

    Args:
        stage: The directory standing for the node's stage root.
        inventory: The inventory file's text, or None for a store with none.

    Returns:
        The fields the lines printed.
    """
    cache = stage / "cache"
    cache.mkdir(parents=True)
    if inventory is not None:
        (cache / INVENTORY_NAME).write_text(inventory, encoding="utf-8")
    script = stage / "probe.sh"
    script.write_text(PROLOGUE + STORE_PROBE_PART, encoding="utf-8")
    completed = subprocess.run(
        [*SH_INVOCATION, str(script)], capture_output=True, text=True, check=False, timeout=60
    )
    assert (completed.returncode, completed.stderr) == (0, "")
    return fields_of(completed.stdout)


def test_the_probe_runs_the_store_lines_last() -> None:
    assert CAPACITY_PROBE_SCRIPT.startswith(PROLOGUE + CAPACITY_PROBE_BODY)
    assert CAPACITY_PROBE_BODY.endswith(STORE_PROBE_PART)
    assert STORE_PROBE_PART.startswith(STORE_LINE)
    assert STORE_LINE == 'store="$(dirname "$0")/cache/fleet-prepare.inventory.json"\n'


def test_the_copied_inventory_is_lenovold_s_file() -> None:
    """The sha256sum lenovold printed for the file the fixture copies."""
    digest = hashlib.sha256(LENOVOLD_INVENTORY.encode()).hexdigest()
    assert digest == LENOVOLD_SHA256


def test_it_reads_lenovold_s_store_beside_the_script(tmp_path: pathlib.Path) -> None:
    before = int(time.time())
    fields = _run(tmp_path, LENOVOLD_INVENTORY)
    after = int(time.time())

    assert set(fields) == {OBSERVED_FIELD, INVENTORY_FIELD}
    assert "\n" not in fields[INVENTORY_FIELD]
    observed = int(fields[OBSERVED_FIELD])
    assert before <= observed <= after
    assert read_store("lenovold", fields) == (
        StoreReading(observed=observed, inventory=LENOVOLD_STORE),
        "",
    )


def test_a_store_with_no_inventory_reads_as_unknown(tmp_path: pathlib.Path) -> None:
    """The claim reads it as unknown, never as an empty store."""
    fields = _run(tmp_path, None)

    assert set(fields) == {OBSERVED_FIELD}
    assert read_store("lenovold", fields) == (
        StoreReading(observed=int(fields[OBSERVED_FIELD]), inventory=None),
        "",
    )


def test_a_store_that_is_not_maketools_refuses_the_node_s_reading(
    tmp_path: pathlib.Path,
) -> None:
    fields = _run(tmp_path, '{"entries": [], "workspaces": []}\n')

    assert read_store("lenovold", fields) == (
        None,
        "lenovold holds a build store inventory its probe cannot read: inventory must carry "
        "exactly ['entries', 'workspaces', 'written'], got ['entries', 'workspaces']",
    )


def test_a_half_written_store_refuses_the_node_s_reading(tmp_path: pathlib.Path) -> None:
    """Text that is not JSON, as a torn write would leave it."""
    fields = _run(tmp_path, LENOVOLD_INVENTORY[:100])

    reading, problem = read_store("lenovold", fields)

    assert (reading, problem.partition(": ")[0]) == (
        None,
        "lenovold holds a build store inventory its probe cannot read",
    )


def test_an_instant_that_is_not_epoch_seconds_refuses_the_reading() -> None:
    for fields, shown in (
        ({}, "None"),
        ({OBSERVED_FIELD: "0"}, "'0'"),
        ({OBSERVED_FIELD: "1.5"}, "'1.5'"),
    ):
        assert read_store("loki", fields) == (
            None,
            f"loki reported {OBSERVED_FIELD}={shown}, which is not epoch seconds",
        )


def test_the_node_s_state_carries_its_store() -> None:
    """A probe answer with lenovold's file is read whole into the state."""
    output = PROBE_OK + f"{INVENTORY_FIELD}={LENOVOLD_INVENTORY.replace(chr(10), '')}\n"

    state = probe.parse_probe("lenovold", output, live=IDLE)

    assert state["store"] == StoreReading(observed=OBSERVED, inventory=LENOVOLD_STORE)


def test_a_state_whose_store_cannot_be_read_is_refused() -> None:
    outcome = probe.read_state("lenovold", PROBE_OK + f"{INVENTORY_FIELD}=[]\n", live=IDLE)

    assert outcome == {
        "state": None,
        "reason": "lenovold holds a build store inventory its probe cannot read: inventory "
        "must be a JSON object, got list",
    }
