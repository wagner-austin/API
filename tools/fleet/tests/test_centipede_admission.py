"""The complete browser check gets its CPU and memory budget before it starts.

Board tasks 36042b1c and f5126fdd: Lavender's dispatch quota measured eight
CPUs. Seven workers retain the 1.5 GiB charge and require 10.5 GiB, while an
eight-worker grant still needs 12 GiB. These cases read the shipped registry
and exercise the real admission function, including refusal below minimum.
"""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.node import LiveLoad, NodeState
from fleet.contracts.project import run_ram_gb
from fleet.contracts.tags import node_tags
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace


def test_lavender_grants_seven_workers_within_its_eight_cpu_quota() -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["lavender"]
    project = workspace["projects"]["centipede"]
    state: NodeState = {**idle_state(node), "check_cpu_quota": 8.0}

    granted = assess(node, state, project, node_tags(node))

    assert granted == {"workers": 7, "code": None, "reason": ""}
    assert run_ram_gb(project, granted["workers"]) == 10.5
    # The ordinary check's budget is 300 seconds; the prior complete baseline
    # 8d715114 took 254 seconds. The old 90-minute browser lease is obsolete.
    assert project["expected_minutes"] == 5


@pytest.mark.parametrize("occupied", [2, 3, 4])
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
    assert "minimum of 7 worker(s) occupies 7" in refused["reason"]


@pytest.mark.parametrize("free_ram_gb", [10.5, 11.2, 11.99])
def test_sedona_waits_until_seven_workers_fit_beside_its_owner(free_ram_gb: float) -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["sedona"]
    project = workspace["projects"]["centipede"]

    refused = assess(node, idle_state(node, free_ram_gb=free_ram_gb), project, node_tags(node))

    assert refused["workers"] == 0
    assert refused["code"] == FleetErrorCode.NODE_MEMORY_EXHAUSTED
    assert "minimum of 7" in refused["reason"]


def test_sedona_admits_at_the_worker_memory_boundary() -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["sedona"]
    project = workspace["projects"]["centipede"]

    granted = assess(node, idle_state(node, free_ram_gb=13.5), project, node_tags(node))

    assert granted == {"workers": 8, "code": None, "reason": ""}
    assert run_ram_gb(project, granted["workers"]) == 12.0
