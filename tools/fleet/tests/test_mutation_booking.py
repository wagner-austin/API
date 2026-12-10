"""Ordinary admission and accounting reserve workers (MCPs board task 3c3232ff).

The shipped packages/db row retains the measured mutation charges from
board task 330b0465, but its required check no longer executes mutation.
Its workers cost 0.5 GB each and pendragon reserves 1.5 GB for its owner.
Optional diagnostic metadata must not inflate admission or live accounting.
"""

from __future__ import annotations

import pathlib

from fleet.contracts.ledger import NO_EXIT_CODE, LedgerEntry, LedgerOutcome
from fleet.contracts.node import LiveLoad, NodeConfig, NodeState
from fleet.contracts.project import ProjectConfig
from fleet.contracts.tags import node_tags
from fleet.core import records
from fleet.core.capacity import assess
from fleet.core.memory_budget import smallest_job_gb
from tests._registry import idle_state, shipped_workspace

#: The shipped row whose check was killed.
DB = "MCPs/packages/db"

#: A shipped row that declares no checker: 0.3 GB a worker.
SHARED_PY = "MCPs/mcp-shared-py"

#: One live run beside the check being weighed: 2 workers on 2 cores, 1.0 GB.
BESIDE = LiveLoad(runs=1, workers=2, cores=2, ram_gb=1.0)


def _pendragon() -> tuple[NodeConfig, ProjectConfig]:
    """pendragon and packages/db, as the shipped registry declares them.

    Returns:
        The node and the project.
    """
    workspace = shipped_workspace()
    return workspace["nodes"]["pendragon"], workspace["projects"][DB]


def _beside(node: NodeConfig, free_ram_gb: float) -> NodeState:
    """The node with that much memory free and :data:`BESIDE` live on it.

    Args:
        node: The node.
        free_ram_gb: Its free memory.

    Returns:
        Its state.
    """
    state = idle_state(node, free_ram_gb=free_ram_gb)
    state["live"] = BESIDE
    return state


def _running(run_id: str, project: str, workers: int) -> LedgerEntry:
    """A running ledger row on pendragon.

    Args:
        run_id: Its id.
        project: Its project.
        workers: Its grant.

    Returns:
        The row.
    """
    return LedgerEntry(
        run_id=run_id,
        node="pendragon",
        host="pendragon",
        project=project,
        agent="opus-mcps-1125-8f88",
        session_id="8f887420-b076-406f-8a6f-6fb640351f42",
        started_unix=1_795_716_200,
        ended_unix=1_795_716_200,
        outcome=LedgerOutcome.RUNNING,
        exit_code=NO_EXIT_CODE,
        workers=workers,
        detail="running",
    )


class TestAdmission:
    def test_workers_fit_even_when_optional_mutation_does_not(self) -> None:
        # 5.0 free - 1.0 live - 1.5 reserved = 2.5 GB: 5 workers of 0.5 fit
        # it, over the minimum of 3, and the 3.0 GB floor does not.
        node, db = _pendragon()
        tags = node_tags(node) | frozenset(db["required_tags"])
        verdict = assess(node, _beside(node, 5.0), db, tags)
        assert (verdict["workers"], verdict["code"], verdict["reason"]) == (5, None, "")

    def test_memory_left_exactly_at_the_floor_is_granted(self) -> None:
        # 5.5 - 1.0 - 1.5 = 3.0 GB, the floor exactly: 6 workers of 0.5.
        node, db = _pendragon()
        tags = node_tags(node) | frozenset(db["required_tags"])
        verdict = assess(node, _beside(node, 5.5), db, tags)
        assert verdict["code"] is None
        assert verdict["workers"] == 6

    def test_a_project_without_a_checker_is_weighed_by_its_workers_alone(self) -> None:
        # 3.8 - 1.0 - 1.5 = 1.3 GB: 4 workers of 0.3, its minimum of 4.
        workspace = shipped_workspace()
        node = workspace["nodes"]["pendragon"]
        shared = workspace["projects"][SHARED_PY]
        tags = node_tags(node) | frozenset(shared["required_tags"])
        verdict = assess(node, _beside(node, 3.8), shared, tags)
        assert (verdict["workers"], verdict["code"]) == (4, None)


class TestBookings:
    def test_live_runs_hold_their_workers_with_or_without_mutation_metadata(
        self, tmp_path: pathlib.Path
    ) -> None:
        ledger = tmp_path / "ledger.jsonl"
        records.append_ledger(ledger, _running("db-1", DB, 3))
        records.append_ledger(ledger, _running("py-1", SHARED_PY, 4))
        shipped = shipped_workspace()["projects"]
        live = records.live_load(
            ledger, node="pendragon", plan_of=lambda row: shipped.get(row["project"])
        )
        # Neither check runs mutation: 3 x 0.5 plus 4 x 0.3 GB.
        assert live == LiveLoad(runs=2, workers=7, cores=7, ram_gb=3 * 0.5 + 4 * 0.3)

    def test_the_smallest_job_a_node_holds_books_its_minimum_workers(
        self,
    ) -> None:
        node, db = _pendragon()
        # minimum_workers 3 x 0.5 is 1.5 GB; the floor is 3.0.
        assert smallest_job_gb(node, (db,)) == 1.5
