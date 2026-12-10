"""The container checks need the test database alone, never the compose stack.

doc-extract-api, transcriber-api and pg-backup-sidecar once required the
``stack`` tag because their suites started the deployed stack's images on
its network. Their docker suites were deleted (MCPs board task 89579582) or
moved onto images built from public bases (MCPs board task c95335d2), so
each requires exactly what its global test setup and native install need.
"""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.tags import NodeTag
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace

#: The checks that required ``stack`` until MCPs board task c95335d2. None
#: needs a card: doc-extract-api and transcriber-api run their real docTR
#: and Whisper cases on the processor (MCPs board task 89579582).
_FORMER_STACK_PROJECTS: tuple[str, ...] = (
    "doc-extract-api",
    "transcriber-api",
    "pg-backup-sidecar",
)

#: Every tag each of them requires, and nothing else.
_TAGS: tuple[NodeTag, ...] = (NodeTag.TESTDB, NodeTag.CXX)


@pytest.mark.parametrize("name", _FORMER_STACK_PROJECTS)
def test_former_stack_projects_admit_testdb_workers_and_reject_missing_prerequisites(
    name: str,
) -> None:
    """Use real declarations and admission, including a non-pinned worker."""
    workspace = shipped_workspace()
    project = workspace["projects"][f"MCPs/{name}"]
    node = workspace["nodes"]["sedona"]
    state = idle_state(node, free_ram_gb=node["ram_gb"])
    assert project["node"] is None
    assert project["required_tags"] == _TAGS
    assert project["exclusive_resources"] == ()
    carried = frozenset((*_TAGS, NodeTag.LINUX))
    allowed = assess(node, state, project, carried)
    assert allowed["code"] is None
    assert allowed["workers"] >= project["minimum_workers"]
    for missing in _TAGS:
        refused = assess(node, state, project, carried - {missing})
        assert refused["code"] is FleetErrorCode.NODE_LACKS_TAG
        assert refused["workers"] == 0


@pytest.mark.parametrize("name", _FORMER_STACK_PROJECTS)
def test_former_stack_projects_are_eligible_on_a_worker_without_a_gpu(name: str) -> None:
    """A kept CPU worker takes every one of them: none requires the gpu tag."""
    workspace = shipped_workspace()
    project = workspace["projects"][f"MCPs/{name}"]
    node = workspace["nodes"]["loki"]
    state = idle_state(node, free_ram_gb=node["ram_gb"])
    carried = frozenset({NodeTag.LINUX, *_TAGS})
    assert node["gpu"] is None
    assert NodeTag.GPU not in carried
    verdict = assess(node, state, project, carried)
    assert verdict["code"] is None
    assert verdict["workers"] >= project["minimum_workers"]
