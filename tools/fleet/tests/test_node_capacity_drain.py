"""The real readiness gate distinguishes offered capacity from launchable work.

Eight quota CPUs minus four live CPUs leave four available. The pending
eight-worker GPU project may retain an offer, but never a launch permission.
Memory stays measured: no test adds booked bytes back to MemAvailable.
"""

from __future__ import annotations

import pathlib

import pytest

from fleet.cli._config import LoadedWorkspace
from fleet.cli.node_ready import Gate, Ready, _claimable
from fleet.contracts.node import LiveLoad, NodeState
from fleet.contracts.project import ProjectConfig
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import FleetWorkspace
from fleet.core import leases, run_lease, toolchain
from tests._registry import idle_state, shipped_workspace
from tests._served_fixtures import nothing_withheld
from tests._toolchain_fixtures import UBUNTU_READY
from tests.conftest import DEMO_NOW, pin_clock


def _workspace(tmp_path: pathlib.Path) -> LoadedWorkspace:
    """Keep shipped hardware and size two independent projects by hand.

    Each worker is charged one core whatever centipede's row declares, so
    these cases weigh offers against launches and not its measured charge
    (MCPs board task 508338bc).

    Args:
        tmp_path: Directory holding the actual lease file.

    Returns:
        A workspace with eight-worker GPU and four-worker CPU projects.
    """
    shipped = shipped_workspace()
    gpu: ProjectConfig = {
        **shipped["projects"]["centipede"],
        "minimum_workers": 8,
        "worker_cores": 1,
        "worker_cores_measurement": None,
        "source": None,
        "exclusive_resources": (),
    }
    cpu: ProjectConfig = {**gpu, "minimum_workers": 4, "required_tags": (NodeTag.LINUX,)}
    workspace: FleetWorkspace = {**shipped, "projects": {"gpu": gpu, "cpu": cpu}}
    return LoadedWorkspace(workspace, tmp_path / "registry", tmp_path)


def _gate(loaded: LoadedWorkspace, state: NodeState, *, gpu: bool = True) -> Gate:
    """Ask the actual readiness gate with decoded toolchain reports.

    Args:
        loaded: Workspace and real lease paths.
        state: Measured capacity for this tick.
        gpu: Whether the toolchain detected a CUDA device.

    Returns:
        The gate's exact launch permissions and capacity offers.
    """
    reports = UBUNTU_READY + ("gpu=yes=Test CUDA, 8.6\n" if gpu else "")
    return _claimable(
        loaded,
        alias="lavender",
        node=loaded.workspace["nodes"]["lavender"],
        state=state,
        answered=toolchain.read_reports(reports),
        launching_plans=(),
        specs={},
        withhold=nothing_withheld,
        queued=(),
    )


@pytest.mark.parametrize("occupied", [1, 2, 3, 4])
def test_gpu_offer_survives_partial_occupancy_without_becoming_launchable(
    tmp_path: pathlib.Path, occupied: int
) -> None:
    loaded = _workspace(tmp_path)
    state: NodeState = {
        **idle_state(loaded.workspace["nodes"]["lavender"]),
        "check_cpu_quota": 8.0,
        "live": LiveLoad(runs=1, workers=occupied, cores=occupied, ram_gb=1.5 * occupied),
    }

    gate = _gate(loaded, state)
    cpu_workers = min(7, 8 - occupied)

    assert gate["ready"] == Ready(
        state=state,
        tags=frozenset({NodeTag.LINUX, NodeTag.GPU}),
        fits=("cpu",),
        specs={},
        plans={"cpu": loaded.workspace["projects"]["cpu"]},
        widths=({"project": "cpu", "workers": cpu_workers}, {"project": "gpu", "workers": 8}),
        waiting=0,
    )
    assert gate["tick"]["fits"] == ("cpu",)
    # Removing the actual occupancy makes the same GPU offer launchable.
    drained: NodeState = {**state, "live": LiveLoad(runs=0, workers=0, cores=0, ram_gb=0.0)}
    after = _gate(loaded, drained)
    assert after["ready"] == Ready(
        state=drained,
        tags=frozenset({NodeTag.LINUX, NodeTag.GPU}),
        fits=("cpu", "gpu"),
        specs={},
        plans={name: loaded.workspace["projects"][name] for name in ("cpu", "gpu")},
        widths=({"project": "cpu", "workers": 7}, {"project": "gpu", "workers": 8}),
        waiting=0,
    )


@pytest.mark.parametrize("reason", ["memory", "quota", "pin", "tag", "lease"])
def test_infeasible_or_held_gpu_offers_do_not_stop_cpu_progress(
    tmp_path: pathlib.Path, reason: str
) -> None:
    loaded = _workspace(tmp_path)
    node = loaded.workspace["nodes"]["lavender"]
    state: NodeState = {
        **idle_state(node, free_ram_gb=12.0 if reason == "memory" else 24.0),
        "check_cpu_quota": 6.0 if reason == "quota" else 8.0,
    }
    if reason == "pin":
        loaded.workspace["projects"]["gpu"]["node"] = "sedona"
    if reason == "lease":
        pin_clock(DEMO_NOW)
        lease = run_lease.open_lease(
            node="lavender",
            project="gpu",
            run_id="held-gpu",
            agent="test-agent",
            session_id="test-session",
            plan=loaded.workspace["projects"]["gpu"],
            window_seconds=600,
            node_local=(),
            now_unix=DEMO_NOW,
        )
        leases.acquire(loaded.leases, lease, now_unix=DEMO_NOW)

    gate = _gate(loaded, state, gpu=reason != "tag")
    expected_cpu = 6 if reason in ("memory", "quota") else 7

    assert gate["ready"] == Ready(
        state=state,
        tags=frozenset({NodeTag.LINUX} if reason == "tag" else {NodeTag.LINUX, NodeTag.GPU}),
        fits=("cpu",),
        specs={},
        plans={"cpu": loaded.workspace["projects"]["cpu"]},
        widths=({"project": "cpu", "workers": expected_cpu},),
        waiting=0,
    )
