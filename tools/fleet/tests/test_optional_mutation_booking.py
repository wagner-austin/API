"""Ordinary checks do not reserve optional mutation (MCPs board task 3c3232ff)."""

from __future__ import annotations

from fleet.contracts.mutation_checker import mutation_floor_gb
from fleet.contracts.project import ProjectConfig, run_ram_gb
from fleet.contracts.tags import node_tags
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace


def test_sedona_admits_the_check_with_the_observed_eleven_gb_available() -> None:
    workspace = shipped_workspace()
    # Keep the historical four-worker contract that exposed the mutation
    # overbooking. The current eight-worker boundary is tested separately.
    project: ProjectConfig = {**workspace["projects"]["centipede"], "minimum_workers": 4}
    node = workspace["nodes"]["sedona"]
    # The preflight refused 11.20 GB available solely for mutation's 14.50 GB
    # minimum. Keep that measurement and the owner's reservation separate.
    state = idle_state(node, free_ram_gb=11.2 + node["budget"]["reserved_ram_gb"])
    verdict = assess(node, state, project, node_tags(node))

    assert verdict["code"] is None
    assert verdict["workers"] >= 4
    assert run_ram_gb(project, verdict["workers"]) == verdict["workers"] * 1.5
    assert run_ram_gb(project, verdict["workers"]) <= 11.2
    step = project["mutation"]
    assert step and mutation_floor_gb(step, worker_ram_gb=1.5) == 14.5
