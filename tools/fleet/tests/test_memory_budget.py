"""A node's CI cap, reservation and smallest job fit its memory (MCPs board task 5d6e57e7).

On 2026-09-29 lavender's runners.slice was allowed 18 GB of the VM that
lavender-wsl runs in while the registry reserved 12 GB of it, on a node
declaring 25.4 GB, so the testdb lane could never dispatch while CI held its
cap. The first case reads the two real declarations, so a later edit to
either file that breaks the sum fails here; the others pin the rule on that
measured shape and on the nodes it does not reach.

Since lavender was reimaged to Ubuntu on 2026-10-19 (MCPs board task
1e9ab738) its runners run on the machine itself, and a runners.json host
joins the node of its own name. lavender dispatches nothing until it is
provisioned, so the measured shape is a real Linux node's declaration
renamed lavender, with the guest's 25.4 GB. Since MCPs board task 6bc075ac
lavender carries no runner and the shipped roster's one host is lacrymal,
so the measured shape's roster is built here with lavender's 8 GB slice as
runners.json declared it until then.
"""

from __future__ import annotations

from pathlib import Path

from fleet.cli.runners import load_runner_spec
from fleet.contracts.node import NodeConfig
from fleet.contracts.runner_slice import CiSlice
from fleet.contracts.runners import RunnerSpec
from fleet.contracts.workspace import FleetWorkspace, decode_fleet_workspace, require_node
from fleet.core.memory_budget import budget_gaps, slice_cap_gb, smallest_job_gb
from tests._registry import shipped_document
from tests._runner_fixtures import a_host

PACKAGE = Path(__file__).resolve().parents[1]


def _workspace() -> FleetWorkspace:
    """The real registry.

    Returns:
        The decoded workspace.
    """
    return decode_fleet_workspace(shipped_document())


def _runners() -> RunnerSpec:
    """The real runners.json.

    Returns:
        The decoded roster.
    """
    return load_runner_spec(str(PACKAGE / "runners.json"))


def _lavender_runners() -> RunnerSpec:
    """lavender's runner host as runners.json declared it until MCPs board task 6bc075ac.

    Returns:
        The roster: one lavender host whose CI slice throttles at 6 GB and
        stops at 8 GB.
    """
    host = a_host()
    host["ci_slice"] = CiSlice(
        memory_high_gb=6,
        memory_max_gb=8,
        swap_max_gb=1,
        cpu_weight=20,
        io_read_mb_per_s=200,
        io_read_iops=5000,
    )
    return RunnerSpec(hosts=[host])


def _lavender(workspace: FleetWorkspace, reserved_gb: float) -> NodeConfig:
    """lacrymal's declaration as lavender, with the guest's memory and a reservation.

    Args:
        workspace: The real workspace.
        reserved_gb: The reservation to declare.

    Returns:
        The node.
    """
    node = require_node(workspace, "lacrymal").copy()
    budget = node["budget"].copy()
    budget["reserved_ram_gb"] = reserved_gb
    node["budget"] = budget
    node["ram_gb"] = 25.4
    return node


def _with_lavender(workspace: FleetWorkspace, reserved_gb: float) -> FleetWorkspace:
    """The workspace with :func:`_lavender` declared as the node lavender.

    Args:
        workspace: The real workspace.
        reserved_gb: lavender's reservation.

    Returns:
        A copy differing only there.
    """
    nodes = dict(workspace["nodes"])
    nodes["lavender"] = _lavender(workspace, reserved_gb)
    changed = workspace.copy()
    changed["nodes"] = nodes
    return changed


def test_the_real_declarations_add_up_for_every_node() -> None:
    workspace = _workspace()
    runners = _runners()

    assert budget_gaps(workspace, runners) == ()
    assert runners["hosts"], "runners.json declares no runner host"
    for host in runners["hosts"]:
        assert slice_cap_gb(host["name"], runners) == host["ci_slice"]["memory_max_gb"]


def test_the_measured_split_of_the_afternoon_is_refused_naming_all_four_numbers() -> None:
    """runners.slice at 8 GB beside an 18 GB reservation exceeding 25.4 GB."""
    workspace = _with_lavender(_workspace(), 18.0)

    assert budget_gaps(workspace, _lavender_runners()) == (
        "lavender: CI slice 8 GB + reservation 18.0 GB + smallest job 0.25 GB is 26.25 GB, "
        "past its 25.4 GB, so while CI holds its cap the node can never dispatch; lower the "
        "reservation in registry/machines/lavender.json or the slice in runners.json",
    )


def test_a_reservation_that_leaves_room_for_the_slice_and_a_job_passes() -> None:
    """The 6 GB the guest reserved after the afternoon fits beside the slice."""
    assert budget_gaps(_with_lavender(_workspace(), 6.0), _lavender_runners()) == ()


def test_a_machine_running_no_runners_here_has_no_slice() -> None:
    """Every registry node the roster does not name, read from both, never typed."""
    runners = _runners()
    hosts = {host["name"] for host in runners["hosts"]}
    others = [name for name in _workspace()["nodes"] if name not in hosts]

    assert others, "every registry node is a runner host"
    assert [slice_cap_gb(name, runners) for name in others] == [0] * len(others)


def test_a_node_that_can_serve_no_project_needs_no_room_for_one() -> None:
    workspace = _workspace()
    lane = _lavender(workspace, 6.0)

    assert smallest_job_gb(lane, ()) == 0.0
    assert smallest_job_gb(lane, tuple(workspace["projects"].values())) == 0.25
