"""The shipped stack checks use measured capabilities and keep their database lease."""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.tags import NodeTag
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace


@pytest.mark.parametrize("name", ["doc-extract-api", "transcriber-api", "pg-backup-sidecar"])
def test_stack_projects_admit_capable_workers_and_reject_missing_prerequisites(name: str) -> None:
    """Use real declarations and admission, including a non-pinned worker."""
    workspace = shipped_workspace()
    project = workspace["projects"][f"MCPs/{name}"]
    node = workspace["nodes"]["sedona"]
    state = idle_state(node, free_ram_gb=node["ram_gb"])
    needed: tuple[NodeTag, ...] = (NodeTag.TESTDB, NodeTag.CXX, NodeTag.STACK)
    if name != "pg-backup-sidecar":
        needed = (*needed, NodeTag.GPU)
    assert project["node"] is None
    assert project["required_tags"] == needed
    assert project["exclusive_resources"] == ("corvis-fleet-testdb",)
    carried = frozenset((*needed, NodeTag.LINUX))
    allowed = assess(node, state, project, carried)
    assert allowed["code"] is None
    assert allowed["workers"] >= project["minimum_workers"]
    for missing in needed:
        refused = assess(node, state, project, carried - {missing})
        assert refused["code"] is FleetErrorCode.NODE_LACKS_TAG
        assert refused["workers"] == 0


def test_cpu_only_backup_remains_eligible_without_gpu() -> None:
    """The CPU backup does not inherit the two CUDA services' requirement."""
    workspace = shipped_workspace()
    project = workspace["projects"]["MCPs/pg-backup-sidecar"]
    node = workspace["nodes"]["lacrymal"]
    state = idle_state(node, free_ram_gb=node["ram_gb"])
    carried = frozenset({NodeTag.LINUX, NodeTag.TESTDB, NodeTag.CXX, NodeTag.STACK})
    verdict = assess(node, state, project, carried)
    assert verdict["code"] is None
    assert verdict["workers"] >= project["minimum_workers"]
