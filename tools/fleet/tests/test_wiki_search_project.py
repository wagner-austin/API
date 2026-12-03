"""Exercise the wiki-search floor against the actual shipped node budgets.

MCPs board task aea7d6c3 follows measured job 0c40c9ee: Lenovold's two
workers took 140 seconds building the workspace, 13 preparing the database,
and 66 checking, after 119 seconds queued. Three is an allocation experiment,
not a claim that extra workers alone meet the whole-batch 300-second target.
"""

from __future__ import annotations

from platform_core.errors import FleetErrorCode

from fleet.contracts.tags import NodeTag, node_tags
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace


def test_wiki_search_refuses_two_workers_and_admits_wider_nodes() -> None:
    """Use production admission with the shipped floor, charges and capabilities."""
    workspace = shipped_workspace()
    project = workspace["projects"]["MCPs/wiki-search"]
    assert project["minimum_workers"] == 3
    assert project["worker_ram_gb"] == 0.5
    assert project["required_tags"] == (NodeTag.TESTDB, NodeTag.CXX)
    assert project["exclusive_resources"] == ("corvis-fleet-testdb",)
    node = workspace["nodes"]["lenovold"]
    refused = assess(node, idle_state(node, free_ram_gb=node["ram_gb"]), project, node_tags(node))
    assert refused["workers"] == 0
    assert refused["code"] == FleetErrorCode.NODE_MEMORY_EXHAUSTED
    for name in ("sedona", "serendipity", "lavender"):
        available = workspace["nodes"][name]
        granted = assess(
            available,
            idle_state(available, free_ram_gb=available["ram_gb"]),
            project,
            node_tags(available),
        )
        assert granted["code"] is None
        assert granted["workers"] >= 3
