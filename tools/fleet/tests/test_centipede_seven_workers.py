"""Seven-worker admission widens hardware without reducing booked memory.

Board task f5126fdd: Sedona reported 12.62 GiB available, including its
owner's 1.5 GiB reservation. Seven workers book 10.5 GiB; eight book 12.
These are admission measurements, not evidence of full-suite runtime.
"""

from __future__ import annotations

import pytest

from fleet.contracts.node import LiveLoad, NodeState
from fleet.contracts.project import run_ram_gb
from fleet.contracts.tags import node_tags
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace


@pytest.mark.parametrize("free_ram_gb", [12.0, 12.62, 12.7, 13.0, 13.49])
def test_sedona_admits_seven_workers_without_discounting_memory(free_ram_gb: float) -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["sedona"]
    project = workspace["projects"]["centipede"]

    granted = assess(node, idle_state(node, free_ram_gb=free_ram_gb), project, node_tags(node))

    assert granted == {"workers": 7, "code": None, "reason": ""}
    assert project["minimum_workers"] == 7
    assert project["worker_ram_gb"] == 1.5
    assert run_ram_gb(project, granted["workers"]) == 10.5
    assert project["expected_minutes"] == 5


def test_lavender_can_grant_seven_remaining_cpu_slots() -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["lavender"]
    project = workspace["projects"]["centipede"]
    state: NodeState = {
        **idle_state(node),
        "check_cpu_quota": 8.0,
        "live": LiveLoad(runs=1, workers=1, cores=1, ram_gb=1.5),
    }

    granted = assess(node, state, project, node_tags(node))

    assert granted == {"workers": 7, "code": None, "reason": ""}
    assert run_ram_gb(project, granted["workers"]) == 10.5
