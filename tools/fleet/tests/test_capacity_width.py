"""A check runs narrow while another waits for its node (MCPs board task d8716b63).

lavender declares 16 cores with 2 reserved and no ``checks_at_once``, so
:func:`fleet.core.capacity.job_ceiling` grants a lone check 7 workers. While
the queue holds another check lavender fits, the gate offers and the launch
grants at most :data:`~fleet.core.capacity_width.NARROW_WORKERS`, or a
project's minimum when larger. These cases hold the rule, the gate that
offers it and the launch that grants it.
"""

from __future__ import annotations

import pathlib
from typing import Final

import pytest
from platform_core.json_utils import JSONValue

from fleet.cli._config import LoadedWorkspace
from fleet.cli.node_prepare import Admitted, admit
from fleet.cli.node_ready import Gate, Ready, _claimable
from fleet.contracts.dispatch import DispatchJob, decode_job
from fleet.contracts.node import NodeConfig
from fleet.contracts.project import ProjectConfig
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import FleetWorkspace
from fleet.core import capacity_width, toolchain
from tests._queue_fakes import queue_job
from tests._registry import idle_state, shipped_workspace
from tests._served_fixtures import nothing_withheld
from tests._toolchain_fixtures import UBUNTU_READY

#: The workers lavender grants a lone check: half its 14 spare cores, rounded up.
LONE: Final = 7


def _project(minimum: int) -> ProjectConfig:
    """A linux suite charged one core and 1.5 GB a worker, with the minimum given."""
    shipped = shipped_workspace()["projects"]["centipede"]
    return {
        **shipped,
        "minimum_workers": minimum,
        "worker_cores": 1,
        "worker_cores_measurement": None,
        "required_tags": (NodeTag.LINUX,),
        "source": None,
        "exclusive_resources": (),
    }


def _loaded(tmp_path: pathlib.Path) -> LoadedWorkspace:
    """The shipped hardware with two projects: ``narrow`` (minimum 2) and ``floor`` (6)."""
    workspace: FleetWorkspace = {
        **shipped_workspace(),
        "projects": {"narrow": _project(2), "floor": _project(6)},
    }
    return LoadedWorkspace(workspace, tmp_path / "registry", tmp_path)


def _job(job_id: str, project: str, *tags: str) -> DispatchJob:
    """A queued check of ``project`` requiring ``tags``."""
    required: list[JSONValue] = list(tags)
    return decode_job(
        queue_job(id=job_id, project=project, requiredTags=required), answer="dispatch_list"
    )


def _lavender() -> NodeConfig:
    """lavender's shipped declaration."""
    return shipped_workspace()["nodes"]["lavender"]


class TestTheRule:
    def test_claimable_keeps_a_job_whose_project_the_node_fits_and_whose_tags_it_carries(
        self,
    ) -> None:
        fits = ("narrow", "floor")
        jobs = (
            _job("a", "narrow", "linux"),
            _job("b", "floor"),
            _job("c", "other", "linux"),
            _job("d", "narrow", "linux", "gpu"),
        )

        kept = capacity_width.claimable(jobs, fits=fits, tags=frozenset({NodeTag.LINUX}))

        assert [job["job_id"] for job in kept] == ["a", "b"]
        assert capacity_width.waiting(jobs, fits=fits, tags=frozenset({NodeTag.LINUX})) == 1

    @pytest.mark.parametrize("count", [0, 1])
    def test_one_claimable_job_or_none_leaves_nothing_waiting(self, count: int) -> None:
        jobs = tuple(_job(f"j{index}", "narrow") for index in range(count))

        assert capacity_width.waiting(jobs, fits=("narrow",), tags=frozenset()) == 0

    @pytest.mark.parametrize(
        ("minimum", "workers", "others", "granted"),
        [
            (2, LONE, 0, LONE),
            (2, LONE, 1, capacity_width.NARROW_WORKERS),
            (2, LONE, 5, capacity_width.NARROW_WORKERS),
            (6, LONE, 1, 6),
            (2, 3, 1, 3),
        ],
    )
    def test_a_grant_narrows_only_while_another_check_waits(
        self, minimum: int, workers: int, others: int, granted: int
    ) -> None:
        narrowed = capacity_width.narrowed(_lavender(), _project(minimum), workers, others=others)

        assert narrowed == granted

    def test_a_node_that_carries_one_check_at_once_is_never_narrowed(self) -> None:
        lavender = _lavender()
        one: NodeConfig = {**lavender, "budget": {**lavender["budget"], "checks_at_once": 1}}

        assert capacity_width.narrowed(one, _project(2), 14, others=3) == 14


def _gate(loaded: LoadedWorkspace, queued: tuple[DispatchJob, ...]) -> Gate:
    """Ask lavender's readiness gate, idle, with the queue holding ``queued``."""
    return _claimable(
        loaded,
        alias="lavender",
        node=loaded.workspace["nodes"]["lavender"],
        state=idle_state(loaded.workspace["nodes"]["lavender"]),
        answered=toolchain.read_reports(UBUNTU_READY),
        launching_plans=(),
        specs={},
        withhold=nothing_withheld,
        queued=queued,
    )


def _ready(gate: Gate) -> Ready:
    """The gate's ready node, which an idle lavender always is."""
    ready = gate["ready"]
    if ready is None:
        raise AssertionError(f"expected lavender ready, it said: {gate['tick']['verdict']}")
    return ready


def _widths(gate: Gate) -> dict[str, int]:
    """The gate's offers, project to workers."""
    return {offer["project"]: offer["workers"] for offer in _ready(gate)["widths"]}


class TestTheGateAndTheLaunch:
    def test_with_one_check_queued_it_offers_and_grants_the_lone_ceiling(
        self, tmp_path: pathlib.Path
    ) -> None:
        loaded = _loaded(tmp_path)

        gate = _gate(loaded, (_job("a", "narrow"),))

        assert _widths(gate) == {"floor": LONE, "narrow": LONE}
        ready = _ready(gate)
        assert ready["waiting"] == 0
        granted = admit(
            loaded, _job("a", "narrow"), node=loaded.workspace["nodes"]["lavender"], ready=ready
        )
        assert granted == Admitted(plan=loaded.workspace["projects"]["narrow"], workers=LONE)

    def test_with_another_check_waiting_it_offers_and_grants_the_narrow_width(
        self, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        loaded = _loaded(tmp_path)
        caplog.set_level("INFO")

        gate = _gate(loaded, (_job("a", "narrow"), _job("b", "floor")))

        assert _widths(gate) == {"floor": 6, "narrow": capacity_width.NARROW_WORKERS}
        ready = _ready(gate)
        assert ready["waiting"] == 1
        assert "1 other check(s) it fits wait in the queue" in caplog.text
        node = loaded.workspace["nodes"]["lavender"]
        assert admit(loaded, _job("a", "narrow"), node=node, ready=ready) == Admitted(
            plan=loaded.workspace["projects"]["narrow"], workers=capacity_width.NARROW_WORKERS
        )
        assert admit(loaded, _job("b", "floor"), node=node, ready=ready) == Admitted(
            plan=loaded.workspace["projects"]["floor"], workers=6
        )

    def test_a_queued_job_the_node_cannot_take_does_not_narrow_it(
        self, tmp_path: pathlib.Path
    ) -> None:
        loaded = _loaded(tmp_path)

        gate = _gate(loaded, (_job("a", "narrow"), _job("b", "narrow", "gpu"), _job("c", "x")))

        assert _widths(gate) == {"floor": LONE, "narrow": LONE}
