"""The shipped stack checks use measured capabilities and keep their database lease."""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.tags import NodeTag
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace

#: The stack checks. None needs a card: doc-extract-api and
#: transcriber-api run their real docTR and Whisper cases on the
#: processor (MCPs board task 89579582).
_STACK_PROJECTS: tuple[str, ...] = ("doc-extract-api", "transcriber-api", "pg-backup-sidecar")

#: Every tag a stack check requires, and nothing else.
_STACK_TAGS: tuple[NodeTag, ...] = (NodeTag.TESTDB, NodeTag.CXX, NodeTag.STACK)


@pytest.mark.parametrize("name", _STACK_PROJECTS)
def test_stack_projects_admit_capable_workers_and_reject_missing_prerequisites(name: str) -> None:
    """Use real declarations and admission, including a non-pinned worker."""
    workspace = shipped_workspace()
    project = workspace["projects"][f"MCPs/{name}"]
    node = workspace["nodes"]["sedona"]
    state = idle_state(node, free_ram_gb=node["ram_gb"])
    assert project["node"] is None
    assert project["required_tags"] == _STACK_TAGS
    assert project["exclusive_resources"] == ("corvis-fleet-testdb",)
    carried = frozenset((*_STACK_TAGS, NodeTag.LINUX))
    allowed = assess(node, state, project, carried)
    assert allowed["code"] is None
    assert allowed["workers"] >= project["minimum_workers"]
    for missing in _STACK_TAGS:
        refused = assess(node, state, project, carried - {missing})
        assert refused["code"] is FleetErrorCode.NODE_LACKS_TAG
        assert refused["workers"] == 0


@pytest.mark.parametrize("name", _STACK_PROJECTS)
def test_stack_projects_are_eligible_on_a_worker_without_a_gpu(name: str) -> None:
    """A kept CPU worker takes every stack check: none requires the gpu tag."""
    workspace = shipped_workspace()
    project = workspace["projects"][f"MCPs/{name}"]
    node = workspace["nodes"]["lacrymal"]
    state = idle_state(node, free_ram_gb=node["ram_gb"])
    carried = frozenset({NodeTag.LINUX, *_STACK_TAGS})
    assert NodeTag.GPU not in carried
    verdict = assess(node, state, project, carried)
    assert verdict["code"] is None
    assert verdict["workers"] >= project["minimum_workers"]
