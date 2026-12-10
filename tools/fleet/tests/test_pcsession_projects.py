"""Keep the session suite above its measured two-worker bottleneck.

Recovered from API 6f924813c under MCPs board task 343f966e. The original
2026-11-07 run on Lenovold took a 52-second workspace build and 134-second
check, leaving the gate 109 seconds behind its other verdicts. The problem
still occurred on 2026-12-03: fleet job 65151cfa at MCPs fd78f1b19 took
349.499 seconds after claim, including 52 seconds installing, 89 building,
14 preparing its database and 183 checking. Lenovold affords two workers;
the existing capacity mechanism must refuse that allocation while wider
eligible workers remain available. The project keeps its database lease.
"""

from __future__ import annotations

from fleet.contracts.tags import NodeTag, node_tags
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace


def test_pcsession_mcp_requires_at_least_three_workers_and_wider_nodes_admit_it() -> None:
    """Decode the shipped declaration and exercise real admission on its nodes."""
    workspace = shipped_workspace()
    project = workspace["projects"]["MCPs/pcsession-mcp"]
    assert project["minimum_workers"] == 3
    assert project["required_tags"] == (NodeTag.TESTDB, NodeTag.CXX)
    assert project["exclusive_resources"] == ()
    assert "lenovold" not in workspace["nodes"]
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
