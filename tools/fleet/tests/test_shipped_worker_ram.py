"""The suites whose runs hold more memory than their workers do are booked what they held.

A project's ``worker_ram_gb`` is what admission books for each worker it
grants, against the memory a node's probe found free (MCPs board task
939ec5c7): a run's own memory comes off that memory once the run is live, so
a booking under what the run holds lets a node admit beside it more than fits.

MCPs/embed-api is booked 2.4 GB a worker (MCPs board task ac1d3248), in its
MCPs ``service.json`` since this registry dropped its row (MCPs board task
d01e98e2), so these cases weigh a suite of that shape (:func:`torch_suite`). Its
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


def weigh(project: ProjectConfig, live: LiveLoad) -> DispatchVerdict:
    """Admission's answer for ``project`` on pendragon beside ``live``.

    Args:
        project: The project's declaration.
        live: The runs already live there.

    Returns:
        The verdict.
    """
    node, state = pendragon_with(live)
    return assess(node, state, project, node_tags(node) | frozenset(project["required_tags"]))


def torch_suite() -> ProjectConfig:
    """A suite booked 2.4 GB a worker at a minimum of 2, its run's 4.8 GB peak.

    MCPs/embed-api's row declared it until its manifest took it out of this
    registry (MCPs board task d01e98e2); it is made from repo-contracts'
    shipped row, so it carries real tags.
    """
    suite = shipped_workspace()["projects"]["MCPs/repo-contracts"].copy()
    suite["worker_ram_gb"] = 2.4
    suite["worker_cores"] = 1
    suite["worker_cores_measurement"] = None
    suite["minimum_workers"] = EMBED_WORKERS
    return suite


def shipped(name: str) -> ProjectConfig:
    """The shipped project ``name``.

    Args:
        name: Its registry name.

    Returns:
        Its declaration.
    """
    return shipped_workspace()["projects"][name]


def test_an_idle_pendragon_grants_the_torch_suite_its_two_workers() -> None:
    idle = LiveLoad(runs=0, workers=0, cores=0, ram_gb=0.0)
    assert weigh(torch_suite(), idle) == {"workers": 2, "code": None, "reason": ""}


def test_pendragon_refuses_the_torch_suite_beside_the_deploy_rehearsal_and_repo_contracts() -> None:
    live = beside(
        placed(shipped("MCPs/execution-deploy"), DEPLOY_WORKERS),
        placed(shipped("MCPs/repo-contracts"), CONTRACTS_WORKERS),
    )
    verdict = weigh(torch_suite(), live)
    assert (verdict["workers"], verdict["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)
    assert verdict["reason"].startswith(
        "pendragon has 8.2 GB free against a reservation of 1.5 GB for whoever is using it"
    )


def test_pendragon_refuses_the_deploy_rehearsal_beside_the_torch_suite_and_repo_contracts() -> None:
    live = beside(
        placed(torch_suite(), EMBED_WORKERS),
        placed(shipped("MCPs/repo-contracts"), CONTRACTS_WORKERS),
    )
    verdict = weigh(shipped("MCPs/execution-deploy"), live)
    assert (verdict["workers"], verdict["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)


def test_pendragon_refuses_repo_contracts_beside_the_torch_suite_and_the_deploy_rehearsal() -> None:
    live = beside(
        placed(torch_suite(), EMBED_WORKERS),
        placed(shipped("MCPs/execution-deploy"), DEPLOY_WORKERS),
    )
    verdict = weigh(shipped("MCPs/repo-contracts"), live)
    assert (verdict["workers"], verdict["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)


def test_execution_deploy_and_maketools_are_booked_from_their_pendragon_peaks() -> None:
    """MCPs board task 006cfbc6: post-fix pendragon cgroup memory.peak runs
    28f3ba85 (5.29 GB at 3 workers) and 01e66b14 (3.73 GB at 7 workers)
    divided by each project's minimum_workers book 5.4 GB and 3.8 GB (9.2 GB
    together) instead of 6.6 GB, refusing any third check beside the pair."""
    projects = shipped_workspace()["projects"]
    deploy = projects["MCPs/execution-deploy"]
    maketools = projects["MCPs/packages/maketools"]
    assert deploy["minimum_workers"] == DEPLOY_WORKERS
    assert round(deploy["worker_ram_gb"] * deploy["minimum_workers"], 2) == 5.4
    assert maketools["minimum_workers"] == 4
    assert round(maketools["worker_ram_gb"] * maketools["minimum_workers"], 2) == 3.8

    # pendragon with 10.8 GB free (11.4 GiB node, 1.5 GB reserved -> 9.3 GB
    # available) still places maketools beside execution-deploy at 4 workers,
    # then refuses a third check into memory the pair already holds.
    node = shipped_workspace()["nodes"]["pendragon"]
    state = idle_state(node, free_ram_gb=10.8)
    state["check_cpu_quota"] = PENDRAGON_QUOTA
    state["live"] = placed(deploy, DEPLOY_WORKERS)
    pair_verdict = assess(
        node, state, maketools, node_tags(node) | frozenset(maketools["required_tags"])
    )
    assert pair_verdict == {"workers": 4, "code": None, "reason": ""}

    state["live"] = beside(placed(deploy, DEPLOY_WORKERS), placed(maketools, 4))
    contracts = projects["MCPs/repo-contracts"]
    third_verdict = assess(
        node, state, contracts, node_tags(node) | frozenset(contracts["required_tags"])
    )
    assert (third_verdict["workers"], third_verdict["code"]) == (
        0,
        FleetErrorCode.NODE_OWNER_RESERVED,
    )
