"""The suites whose runs hold more memory than their workers do are booked what they held.

A project's ``worker_ram_gb`` is what admission books for each worker it
grants, against the memory a node's probe found free (MCPs board task
939ec5c7): a run's own memory comes off that memory once the run is live, so
a booking under what the run holds lets a node admit beside it more than fits.

MCPs/embed-api is booked 2.4 GB a worker (MCPs board task ac1d3248). Its
``make check`` installs a fresh CUDA venv on every run (``poetry install
--no-cache --with dev``: torch 2.10.0+cu128 and the nvidia-* wheels), and
systemd's accounting of its units on pendragon read 6.6 to 7.2 GB written and
a memory peak of 4.8, 3.8 and 4.0 GB at 7, 7 and 3 workers with no other
fleet run beside them (runs 1795860768, 1795865892 and 1795886676): the
install's pages, not its workers, so the peak is a run's whatever its
workers, and 2.4 GB at its minimum of 2 workers books the 4.8 GB peak. Booked
0.3 GB, it was admitted third on pendragon at 2026-11-28T20:13:36Z beside
MCPs/execution-deploy's 3 workers (4.5 GB booked) and MCPs/repo-contracts' 3
(1.5 GB), the three filling the 14 CPUs of the node's dispatch-slice quota
exactly. repo-contracts then read 1.5 GB from disk against 11 MB to 313 MB in
its other pendragon runs, stalled 42 s on I/O and none on memory, and a 30 s
case timed out (fleet job c9d0eb72). Booked 2.4, pendragon refuses whichever
of the three would come third, and an idle pendragon still grants it 2.
"""

from __future__ import annotations

from platform_core.errors import FleetErrorCode

from fleet.contracts.node import LiveLoad, NodeConfig, NodeState
from fleet.contracts.project import ProjectConfig, run_ram_gb
from fleet.contracts.tags import node_tags
from fleet.core.capacity import assess
from fleet.core.node_refusal import DispatchVerdict
from tests._registry import idle_state, shipped_workspace

#: pendragon's dispatch-slice quota: ``cpu.max`` read ``1400000 100000`` there
#: on 2026-11-28.
PENDRAGON_QUOTA = 14.0

#: pendragon's free memory at 20:13Z. Its probe granted MCPs/embed-api 2
#: workers at 0.3 GB beside 6.0 GB booked and its 1.5 GB reservation, so it
#: read at least 6.0 + 1.5 + 2 x 0.3 = 8.1 GB; 8.2 keeps that grant clear of
#: the float subtraction's rounding at 8.1. ``free -m`` there read 7322 MB
#: available at 20:45Z with nothing of the fleet's running.
PENDRAGON_FREE_GB = 8.2

#: What MCPs/execution-deploy and MCPs/repo-contracts were each granted on
#: pendragon at 20:13Z (fleet jobs 3e9aa307 and c9d0eb72), and embed-api the
#: same day there (fleet job 8d1d327f).
DEPLOY_WORKERS = 3
CONTRACTS_WORKERS = 3
EMBED_WORKERS = 2


def placed(project: ProjectConfig, workers: int) -> LiveLoad:
    """What one live run of ``project`` at ``workers`` workers holds of a node.

    Args:
        project: The run's project.
        workers: The workers it was granted.

    Returns:
        Its load, as the ledger sums it.
    """
    return LiveLoad(
        runs=1,
        workers=workers,
        cores=workers * project["worker_cores"],
        ram_gb=run_ram_gb(project, workers),
    )


def beside(*loads: LiveLoad) -> LiveLoad:
    """The load of several live runs on one node, summed as the ledger sums them.

    Args:
        *loads: Each run's load.

    Returns:
        Their total.
    """
    return LiveLoad(
        runs=sum(load["runs"] for load in loads),
        workers=sum(load["workers"] for load in loads),
        cores=sum(load["cores"] for load in loads),
        ram_gb=sum(load["ram_gb"] for load in loads),
    )


def pendragon_with(live: LiveLoad) -> tuple[NodeConfig, NodeState]:
    """pendragon as its probe found it at 20:13Z, with ``live`` on it.

    Args:
        live: The fleet's runs already live there.

    Returns:
        Its declaration and that state.
    """
    node = shipped_workspace()["nodes"]["pendragon"]
    state = idle_state(node, free_ram_gb=PENDRAGON_FREE_GB)
    state["check_cpu_quota"] = PENDRAGON_QUOTA
    state["live"] = live
    return node, state


def weigh(name: str, live: LiveLoad) -> DispatchVerdict:
    """Admission's answer for the shipped project ``name`` on pendragon beside ``live``.

    Args:
        name: The project's registry name.
        live: The runs already live there.

    Returns:
        The verdict.
    """
    project = shipped_workspace()["projects"][name]
    node, state = pendragon_with(live)
    return assess(node, state, project, node_tags(node) | frozenset(project["required_tags"]))


def test_embed_api_is_booked_its_run_s_peak_at_its_minimum_of_workers() -> None:
    embed = shipped_workspace()["projects"]["MCPs/embed-api"]
    assert embed["minimum_workers"] == EMBED_WORKERS
    assert embed["worker_ram_gb"] * embed["minimum_workers"] == 4.8


def test_an_idle_pendragon_grants_embed_api_its_two_workers() -> None:
    idle = LiveLoad(runs=0, workers=0, cores=0, ram_gb=0.0)
    assert weigh("MCPs/embed-api", idle) == {"workers": 2, "code": None, "reason": ""}


def test_pendragon_refuses_embed_api_beside_the_deploy_rehearsal_and_repo_contracts() -> None:
    projects = shipped_workspace()["projects"]
    live = beside(
        placed(projects["MCPs/execution-deploy"], DEPLOY_WORKERS),
        placed(projects["MCPs/repo-contracts"], CONTRACTS_WORKERS),
    )
    verdict = weigh("MCPs/embed-api", live)
    assert (verdict["workers"], verdict["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)
    assert verdict["reason"].startswith(
        "pendragon has 8.2 GB free against a reservation of 1.5 GB for whoever is using it"
    )


def test_pendragon_refuses_the_deploy_rehearsal_beside_embed_api_and_repo_contracts() -> None:
    projects = shipped_workspace()["projects"]
    live = beside(
        placed(projects["MCPs/embed-api"], EMBED_WORKERS),
        placed(projects["MCPs/repo-contracts"], CONTRACTS_WORKERS),
    )
    verdict = weigh("MCPs/execution-deploy", live)
    assert (verdict["workers"], verdict["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)


def test_pendragon_refuses_repo_contracts_beside_embed_api_and_the_deploy_rehearsal() -> None:
    projects = shipped_workspace()["projects"]
    live = beside(
        placed(projects["MCPs/embed-api"], EMBED_WORKERS),
        placed(projects["MCPs/execution-deploy"], DEPLOY_WORKERS),
    )
    verdict = weigh("MCPs/repo-contracts", live)
    assert (verdict["workers"], verdict["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)
