"""The complete browser check gets its CPU and memory budget before it starts.

Board task 36042b1c: Lavender's dispatch ancestor quota measured eight CPUs
on 2026-12-03. Four-worker combined checks exceeded 300 seconds. Eight workers
at the existing 1.5 GB measurement need 12 GB, within Lavender's eight spare
cores and Sedona's 13.8 GB after its owner reservation. These cases read the
shipped registry and exercise the real admission function, including refusal.
"""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.node import LiveLoad, NodeState
from fleet.contracts.project import run_ram_gb
from fleet.contracts.tags import node_tags
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace


def test_lavender_grants_the_complete_eight_cpu_budget() -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["lavender"]
    project = workspace["projects"]["centipede"]
    state: NodeState = {**idle_state(node), "check_cpu_quota": 8.0}

    granted = assess(node, state, project, node_tags(node))

    assert granted == {"workers": 8, "code": None, "reason": ""}
    assert run_ram_gb(project, granted["workers"]) == 12.0
    # The ordinary check's budget is 300 seconds; the prior complete baseline
    # 8d715114 took 254 seconds. The old 90-minute browser lease is obsolete.
    assert project["expected_minutes"] == 5


@pytest.mark.parametrize("occupied", [1, 2, 3, 4])
def test_lavender_waits_when_another_run_holds_part_of_the_quota(occupied: int) -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["lavender"]
    project = workspace["projects"]["centipede"]
    state: NodeState = {
        **idle_state(node),
        "check_cpu_quota": 8.0,
        "live": LiveLoad(runs=1, workers=occupied, cores=occupied, ram_gb=occupied * 1.5),
    }

    refused = assess(node, state, project, node_tags(node))

    assert refused["workers"] == 0
    assert refused["code"] == FleetErrorCode.NODE_OWNER_RESERVED
    assert "minimum of 8 worker(s) occupies 8" in refused["reason"]


@pytest.mark.parametrize("free_ram_gb", [12.0, 12.7, 13.0, 13.49])
def test_sedona_waits_until_eight_workers_fit_beside_its_owner(free_ram_gb: float) -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["sedona"]
    project = workspace["projects"]["centipede"]

    refused = assess(node, idle_state(node, free_ram_gb=free_ram_gb), project, node_tags(node))

    assert refused["workers"] == 0
    assert refused["code"] == FleetErrorCode.NODE_MEMORY_EXHAUSTED
    assert "minimum of 8" in refused["reason"]


def test_sedona_admits_at_the_worker_memory_boundary() -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["sedona"]
    project = workspace["projects"]["centipede"]

    granted = assess(node, idle_state(node, free_ram_gb=13.5), project, node_tags(node))

    assert granted == {"workers": 8, "code": None, "reason": ""}
    assert run_ram_gb(project, granted["workers"]) == 12.0
