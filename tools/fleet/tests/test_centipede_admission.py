"""The complete browser check gets its CPU and memory budget before it starts.

Board tasks 36042b1c and f5126fdd: seven workers retain the 1.5 GiB charge
and require 10.5 GiB, while an eight-worker grant still needs 12 GiB. MCPs
board task 508338bc: each worker is charged 2 cores, so lavender (16 logical
cores, 2 reserved, and no CPU quota on its dispatch slices, whose workers
share by CPUWeight) books all 14 of its spare cores for the seven and takes
centipede only when no other check is live there. These cases read the
shipped registry and exercise the real admission function, including
refusal below minimum.
"""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.node import LiveLoad, NodeState
from fleet.contracts.project import run_ram_gb
from fleet.contracts.tags import node_tags
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace


def test_lavender_grants_seven_workers_on_all_fourteen_spare_cores() -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["lavender"]
    project = workspace["projects"]["centipede"]

    granted = assess(node, idle_state(node), project, node_tags(node))

    assert granted == {"workers": 7, "code": None, "reason": ""}
    assert granted["workers"] * project["worker_cores"] == 14
    assert node["logical_cores"] - node["budget"]["reserved_cores"] == 14
    assert run_ram_gb(project, granted["workers"]) == 10.5
    # The ordinary check's budget is 300 seconds; the prior complete baseline
    # 8d715114 took 254 seconds. The old 90-minute browser lease is obsolete.
    assert project["expected_minutes"] == 5


@pytest.mark.parametrize(("occupied", "affords"), [(1, 6), (2, 6), (4, 5)])
def test_lavender_places_centipede_beside_no_live_run(occupied: int, affords: int) -> None:
    """Spare cores are 16 less 2 reserved less the live run's, two to a worker."""
    workspace = shipped_workspace()
    node = workspace["nodes"]["lavender"]
    project = workspace["projects"]["centipede"]
    state: NodeState = {
        **idle_state(node),
        "live": LiveLoad(runs=1, workers=occupied, cores=occupied, ram_gb=occupied * 1.5),
    }

    refused = assess(node, state, project, node_tags(node))

    assert refused["workers"] == 0
    assert refused["code"] == FleetErrorCode.NODE_MEMORY_EXHAUSTED
    assert refused["reason"].startswith(
        f"lavender affords {affords} worker(s) for a suite that declares a minimum of 7: "
        "16 cores against 2 reserved, 24.0 GB free, 1.5 GB per worker, 2.0 GB reserved for "
        f"the node's owner, and its 1 live fleet run(s) hold {occupied} worker(s) on "
        f"{occupied} core(s)"
    )


@pytest.mark.parametrize("free_ram_gb", [10.5, 11.2, 11.99])
def test_sedona_waits_until_seven_workers_fit_beside_its_owner(free_ram_gb: float) -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["sedona"]
    project = workspace["projects"]["centipede"]

    refused = assess(node, idle_state(node, free_ram_gb=free_ram_gb), project, node_tags(node))

    assert refused["workers"] == 0
    assert refused["code"] == FleetErrorCode.NODE_MEMORY_EXHAUSTED
    assert "minimum of 7" in refused["reason"]


def test_sedona_grants_seven_where_its_memory_affords_eight() -> None:
    """13.5 GB less 1.5 reserved holds 8 workers of 1.5 GB, and its 18 spare
    cores 9 of 2, but one grant is held to the half of them a second check is
    left, 9 cores, never below the minimum of 7 (job_ceiling)."""
    workspace = shipped_workspace()
    node = workspace["nodes"]["sedona"]
    project = workspace["projects"]["centipede"]

    granted = assess(node, idle_state(node, free_ram_gb=13.5), project, node_tags(node))

    assert granted == {"workers": 7, "code": None, "reason": ""}
    assert run_ram_gb(project, granted["workers"]) == 10.5
