"""The claim offers no served project its host does not yet run (MCPs board task 8cc767c5).

The real readiness gate (:func:`fleet.cli.node_ready._claimable`) asks its
``withhold`` which of the projects it fits to leave out, as
:func:`fleet.cli.node_served.withheld` answers for a served lane whose host
has not deployed what its queued jobs check. A project left out is offered
neither as a fit nor as a width, so the queue cannot hand it out, and a
node left with nothing says why. The projects a lease holds are left out
first and never asked about.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence

import pytest

from fleet.cli._config import LoadedWorkspace
from fleet.cli.node_ready import Gate, _claimable
from fleet.contracts.node import NodeState
from fleet.contracts.project import ProjectConfig
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import FleetWorkspace
from fleet.core import leases, run_lease, toolchain
from tests._registry import idle_state, shipped_workspace
from tests._toolchain_fixtures import UBUNTU_READY
from tests.conftest import DEMO_NOW, pin_clock

#: Why the case's gate leaves a project out.
NOT_YET = "lavender: its ts deploy 1a2b3c4d5e6f lacks 7a8b9c0d1e2f"


class Withholding:
    """A gate answer that leaves out the projects it names, recording each question.

    Satisfies :class:`fleet.cli.node_ready.Withhold`.

    Attributes:
        names: The projects it leaves out.
        asked: Each ``fits`` it was asked about, in order.
    """

    names: frozenset[str]
    asked: list[tuple[str, ...]]

    def __init__(self, *names: str) -> None:
        """Leave out these projects.

        Args:
            names: The projects.
        """
        self.names = frozenset(names)
        self.asked = []

    def __call__(self, *, fits: Sequence[str]) -> Mapping[str, str]:
        """Answer which of ``fits`` to leave out.

        Args:
            fits: The projects the gate fits and no lease holds.

        Returns:
            Each of them it names, with :data:`NOT_YET`.
        """
        self.asked.append(tuple(fits))
        return {name: NOT_YET for name in fits if name in self.names}


def _workspace(tmp_path: pathlib.Path) -> LoadedWorkspace:
    """Two small Linux projects, each declaring nothing exclusive.

    Args:
        tmp_path: Directory holding the lease file.

    Returns:
        A workspace with projects ``served`` and ``plain``.
    """
    shipped = shipped_workspace()
    plain: ProjectConfig = {
        **shipped["projects"]["centipede"],
        "minimum_workers": 1,
        "required_tags": (NodeTag.LINUX,),
        "source": None,
        "exclusive_resources": (),
    }
    workspace: FleetWorkspace = {**shipped, "projects": {"served": plain, "plain": plain}}
    return LoadedWorkspace(workspace, tmp_path / "registry", tmp_path)


def _gate(loaded: LoadedWorkspace, withhold: Withholding) -> tuple[Gate, NodeState]:
    """Ask the real gate on an idle lavender.

    Args:
        loaded: Workspace and lease paths.
        withhold: The gate answer.

    Returns:
        The gate and the state it was asked with.
    """
    state: NodeState = {
        **idle_state(loaded.workspace["nodes"]["lavender"]),
        "check_cpu_quota": 8.0,
    }
    gate = _claimable(
        loaded,
        alias="lavender",
        node=loaded.workspace["nodes"]["lavender"],
        state=state,
        answered=toolchain.read_reports(UBUNTU_READY),
        launching_plans=(),
        specs={},
        withhold=withhold,
        queued=(),
    )
    return gate, state


def test_a_project_left_out_is_offered_neither_as_a_fit_nor_as_a_width(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    loaded = _workspace(tmp_path)
    withhold = Withholding("served")

    with caplog.at_level("INFO"):
        gate, _ = _gate(loaded, withhold)

    ready = gate["ready"]
    if ready is None:
        raise AssertionError(f"expected lavender ready, it said: {gate['tick']['verdict']}")
    assert ready["fits"] == ("plain",)
    assert [offer["project"] for offer in ready["widths"]] == ["plain"]
    assert gate["tick"]["fits"] == ("plain",)
    # Asked once, in the order capacity.fitting_projects offers them: by name.
    assert withhold.asked == [("plain", "served")]
    assert (
        f"lavender leaves out served until its host runs what its queued jobs check: {NOT_YET}"
        in [record.getMessage() for record in caplog.records]
    )


def test_a_node_whose_every_project_is_left_out_claims_nothing_and_says_why(
    tmp_path: pathlib.Path,
) -> None:
    loaded = _workspace(tmp_path)

    gate, _ = _gate(loaded, Withholding("served", "plain"))

    assert gate["ready"] is None
    assert (gate["tick"]["claiming"], gate["tick"]["fits"]) == (False, ())
    assert gate["tick"]["verdict"] == (
        "has room, but every project it fits is a served lane whose host does not yet "
        "run what its queued jobs check; claiming nothing"
    )


def test_a_project_a_lease_holds_is_never_asked_about(tmp_path: pathlib.Path) -> None:
    """The lease leaves ``plain`` out first, so the gate asks about ``served``
    alone, and leaving that out too closes the claim with the served reason."""
    loaded = _workspace(tmp_path)
    pin_clock(DEMO_NOW)
    lease = run_lease.open_lease(
        node="lavender",
        project="plain",
        run_id="held-plain",
        agent="test-agent",
        session_id="test-session",
        plan=loaded.workspace["projects"]["plain"],
        window_seconds=600,
        node_local=(),
        now_unix=DEMO_NOW,
    )
    leases.acquire(loaded.leases, lease, now_unix=DEMO_NOW)
    withhold = Withholding("served")

    gate, _ = _gate(loaded, withhold)

    assert withhold.asked == [("served",)]
    assert gate["ready"] is None
    assert gate["tick"]["verdict"].startswith("has room, but every project it fits is a served")


def test_a_node_whose_every_project_a_lease_holds_never_asks_the_gate(
    tmp_path: pathlib.Path,
) -> None:
    loaded = _workspace(tmp_path)
    pin_clock(DEMO_NOW)
    for project in ("served", "plain"):
        lease = run_lease.open_lease(
            node="lavender",
            project=project,
            run_id=f"held-{project}",
            agent="test-agent",
            session_id="test-session",
            plan=loaded.workspace["projects"][project],
            window_seconds=600,
            node_local=(),
            now_unix=DEMO_NOW,
        )
        leases.acquire(loaded.leases, lease, now_unix=DEMO_NOW)
    withhold = Withholding("served")

    gate, _ = _gate(loaded, withhold)

    assert withhold.asked == [()]
    assert gate["tick"]["verdict"] == (
        "has room, but every project it fits is held by a lease on it; claiming nothing"
    )
