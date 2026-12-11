"""A node runner fits, claims, admits and launches a check from its project spec.

MCPs board task 30ca8546. The queue matches a check carrying its project's
spec by the spec's digest, never its project's name (MCPs mig 1139), so the
gate fits each queued spec as a candidate of its own beside the registered
projects, the claim names it by digest, and everything that weighs a lease
or a launch under way weighs it as the project it is of.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence

from platform_core.json_utils import JSONValue, dump_json_str, narrow_json_to_dict

from fleet.cli import _config, node_agent, node_claim, node_prepare, node_served
from fleet.cli._config import LoadedWorkspace
from fleet.cli.node_ready import Gate, Ready, _claimable, _named, tick_load
from fleet.contracts.build_store import (
    ProjectBuild,
    StoredBuild,
    StoreInventory,
    StoreReading,
    TickInventory,
    WorkspaceBuild,
)
from fleet.contracts.dispatch import decode_job
from fleet.contracts.host_claim import LaunchingPlan
from fleet.contracts.job_spec import JobSpec
from fleet.contracts.node import NodeState
from fleet.contracts.project import ProjectConfig
from fleet.contracts.source import ProjectSource
from fleet.contracts.tags import NodeTag
from fleet.contracts.width_offer import WidthOffer
from fleet.contracts.workspace import FleetWorkspace
from fleet.core import (
    _test_hooks,
    leases,
    records,
    run_lease,
    spec_plans,
    spec_records,
    staging,
    toolchain,
)
from fleet.core.spec_plans import SpecCandidate
from tests._node_agent_fixtures import (
    NPM_CI,
    PROBED,
    _credentials_in_env,
    _sourced_config,
    handed_a_job,
    launch_steps,
    node_argv,
    prebuilt_export,
    sourced_document,
)
from tests._queue_fakes import (
    QUEUE_CREDENTIALS,
    RUNNER_IDENTITY,
    FakeQueue,
    queue_job,
    spec_row,
    wire_spec,
)
from tests._registry import idle_state, shipped_workspace
from tests._specs import spec_of
from tests._toolchain_fixtures import UBUNTU_READY
from tests.conftest import DEMO_NOW, DEMO_PROJECT, FakeRun, pin_clock
from tests.test_runner_tick import LAVENDER

__all__ = ["_credentials_in_env", "_sourced_config"]

#: Two digests of the registered project ``cpu`` and one of a project only
#: a spec declares; the gate never reads a digest's text.
CPU_NARROW = "a" * 64
CPU_WIDE = "b" * 64
SVC = "c" * 64


def _cpu() -> ProjectConfig:
    """A linux suite charged one core a worker, from shipped hardware's centipede row."""
    return {
        **shipped_workspace()["projects"]["centipede"],
        "minimum_workers": 4,
        "worker_cores": 1,
        "worker_cores_measurement": None,
        "required_tags": (NodeTag.LINUX,),
        "source": None,
        "exclusive_resources": (),
    }


def _sourced_spec(**overrides: JSONValue) -> JobSpec:
    """A spec of the demo project as ``sourced_config`` registers it, some fields changed."""
    projects = narrow_json_to_dict(sourced_document((NPM_CI,))["projects"])
    return spec_of({**narrow_json_to_dict(projects[DEMO_PROJECT]), **overrides})


def _loaded(tmp_path: pathlib.Path) -> LoadedWorkspace:
    """Shipped hardware registering ``cpu`` alone."""
    shipped = shipped_workspace()
    workspace: FleetWorkspace = {**shipped, "projects": {"cpu": _cpu()}}
    return LoadedWorkspace(workspace, tmp_path / "registry", tmp_path)


def _specs() -> dict[str, SpecCandidate]:
    """Two specs of ``cpu``, one charging two cores a worker, and one of ``svc``."""
    return {
        CPU_NARROW: SpecCandidate(
            project="cpu", plan={**_cpu(), "worker_cores": 2, "minimum_workers": 2}
        ),
        CPU_WIDE: SpecCandidate(project="cpu", plan={**_cpu(), "minimum_workers": 2}),
        SVC: SpecCandidate(project="svc", plan={**_cpu(), "minimum_workers": 2}),
    }


def _gate(
    loaded: LoadedWorkspace,
    *,
    launching: Sequence[LaunchingPlan] = (),
    asked: list[tuple[str, ...]] | None = None,
) -> Gate:
    """Ask lavender's readiness gate, idle on eight quota CPUs, with the specs queued."""

    def withhold(*, fits: Sequence[str]) -> Mapping[str, str]:
        if asked is not None:
            asked.append(tuple(fits))
        return {}

    return _claimable(
        loaded,
        alias="lavender",
        node=loaded.workspace["nodes"]["lavender"],
        state={**idle_state(loaded.workspace["nodes"]["lavender"]), "check_cpu_quota": 8.0},
        answered=toolchain.read_reports(UBUNTU_READY),
        launching_plans=launching,
        specs=_specs(),
        withhold=withhold,
        queued=(),
    )


class TestTheGate:
    def test_each_spec_is_fitted_by_its_digest_and_reported_by_its_project(
        self, tmp_path: pathlib.Path
    ) -> None:
        asked: list[tuple[str, ...]] = []

        gate = _gate(_loaded(tmp_path), asked=asked)

        ready = gate["ready"]
        if ready is None:
            raise AssertionError(f"an idle lavender is ready: {gate['tick']['verdict']}")
        assert sorted(ready["fits"]) == sorted(("cpu", CPU_NARROW, CPU_WIDE, SVC))
        assert ready["specs"] == {CPU_NARROW: "cpu", CPU_WIDE: "cpu", SVC: "svc"}
        assert ready["plans"] == {"cpu": _cpu(), **{d: s["plan"] for d, s in _specs().items()}}
        assert [offer["project"] for offer in ready["widths"]] == ["cpu", "svc"]
        assert gate["tick"]["fits"] == ("cpu", "svc")
        # Only the registry declares a served lane, so only its names are asked.
        assert asked == [("cpu",)]

    def test_a_spec_s_project_names_the_store_workspace_its_source_builds(
        self, tmp_path: pathlib.Path
    ) -> None:
        # MCPs board task d01e98e2: an MCPs service's row lives in its
        # manifest, so only its queued spec says which workspace builds it.
        loaded = _loaded(tmp_path)
        source = ProjectSource(
            remote=loaded.workspace["prepare_store_remote"],
            path="svc-dir",
            install=(),
            companions=(),
        )
        specs = {SVC: SpecCandidate(project="svc", plan={**_cpu(), "source": source})}
        build = StoredBuild(key="d" * 64, packages=("svc-dir",))
        held = WorkspaceBuild(workspace="svc-dir", key="d" * 64, planned=("svc-dir",))
        store = StoreReading(
            observed=DEMO_NOW,
            inventory=StoreInventory(written=DEMO_NOW, builds=(build,), workspaces=(held,)),
        )
        state: NodeState = {**idle_state(loaded.workspace["nodes"]["lavender"]), "store": store}

        load = tick_load(state, loaded.workspace, specs)

        assert load["prepare"]["inventory"] == TickInventory(
            written=DEMO_NOW,
            builds=(build,),
            projects=(ProjectBuild(project="svc", key="d" * 64, planned=("svc-dir",)),),
        )
        assert tick_load(state, loaded.workspace, {})["prepare"]["inventory"] == TickInventory(
            written=DEMO_NOW, builds=(build,), projects=()
        )

    def test_a_lease_on_a_project_holds_its_specs_too(self, tmp_path: pathlib.Path) -> None:
        loaded = _loaded(tmp_path)
        pin_clock(DEMO_NOW)
        lease = run_lease.open_lease(
            node="lavender",
            project="cpu",
            run_id="held-cpu",
            agent="test-agent",
            session_id="test-session",
            plan=_cpu(),
            window_seconds=600,
            node_local=(),
            now_unix=DEMO_NOW,
        )
        leases.acquire(loaded.leases, lease, now_unix=DEMO_NOW)

        ready = _gate(loaded)["ready"]

        assert ready is not None and ready["fits"] == (SVC,)

    def test_a_launch_under_way_holds_every_candidate_of_its_project(
        self, tmp_path: pathlib.Path
    ) -> None:
        launching = (LaunchingPlan(project="cpu", plan=_specs()[CPU_WIDE]["plan"]),)

        ready = _gate(_loaded(tmp_path), launching=launching)["ready"]

        assert ready is not None and ready["fits"] == (SVC,)

    def test_a_project_s_width_is_the_narrowest_any_of_its_candidates_was_offered(self) -> None:
        offers = (
            WidthOffer(project="cpu", workers=7),
            WidthOffer(project=CPU_NARROW, workers=2),
            WidthOffer(project=CPU_WIDE, workers=5),
            WidthOffer(project=SVC, workers=3),
        )
        project_of = {"cpu": "cpu", CPU_NARROW: "cpu", CPU_WIDE: "cpu", SVC: "svc"}

        assert _named(offers, project_of) == (
            WidthOffer(project="cpu", workers=2),
            WidthOffer(project="svc", workers=3),
        )


class TestTheClaim:
    def test_both_lanes_name_projects_by_name_and_specs_by_digest(self) -> None:
        endpoint = FakeQueue([dump_json_str({"claimed": None}), dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint
        ready = Ready(
            state=idle_state(shipped_workspace()["nodes"]["lavender"]),
            tags=frozenset({NodeTag.LINUX}),
            fits=(DEMO_PROJECT, SVC),
            specs={SVC: "svc"},
            plans={DEMO_PROJECT: _cpu(), SVC: _cpu()},
            widths=(),
            waiting=0,
        )

        node_claim.ask_queue(
            QUEUE_CREDENTIALS,
            RUNNER_IDENTITY,
            LAVENDER,
            ready,
            alias="lavender",
            probe_projects=(DEMO_PROJECT, SVC),
        )

        assert [(args["lane"], args["projects"], args["specs"]) for args in endpoint.arguments] == [
            ("probe", [DEMO_PROJECT], [SVC]),
            ("node", [DEMO_PROJECT], [SVC]),
        ]


class TestTheAdmission:
    def test_a_tag_the_spec_does_not_declare_is_refused_naming_the_spec(
        self, sourced_config: pathlib.Path
    ) -> None:
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(sourced_config)})
        spec = _sourced_spec()
        job = decode_job(queue_job(requiredTags=["gpu"], projectSpec=wire_spec(spec)), answer="{}")
        node = loaded.workspace["nodes"]["lavender"]
        ready = Ready(
            state=idle_state(node),
            tags=frozenset({NodeTag.LINUX, NodeTag.GPU}),
            fits=(spec["digest"],),
            specs={spec["digest"]: DEMO_PROJECT},
            plans={spec["digest"]: loaded.workspace["projects"][DEMO_PROJECT]},
            widths=(),
            waiting=0,
        )

        refused = node_prepare.admit(loaded, job, node=node, ready=ready)

        assert refused == (
            "PROJECT_TAGS_MISMATCH: the job requires [gpu], which its project spec "
            f"{spec['digest'][:12]} does not declare (it declares []); resubmit with the "
            "declared tags"
        )

    def test_a_spec_job_is_never_held_for_a_served_host(self, sourced_config: pathlib.Path) -> None:
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(sourced_config)})
        spec = _sourced_spec()
        job = decode_job(queue_job(projectSpec=wire_spec(spec)), answer="{}")

        gap = node_served.claimed_gap(
            loaded, alias="lavender", node=loaded.workspace["nodes"]["lavender"], job=job
        )

        assert gap is None


class TestTheLaunch:
    def test_a_claimed_spec_job_launches_from_its_spec_and_stages_it_for_the_check(
        self, sourced_config: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        config_path = sourced_config
        spec = _sourced_spec(minimum_workers=1)
        # The registry the check must be handed: the rolled one, the spec as the project's file.
        expected = spec_plans.stage_registry(
            config_path, tmp_path / "expected", project=DEMO_PROJECT, spec=spec
        )
        payload = prebuilt_export(config_path)
        _test_hooks.run = FakeRun(
            [
                *handed_a_job(config_path),
                *launch_steps(staging.digest(payload), registry=expected, commit_present=True),
                # The re-probe finds the spec's project held by the run just
                # launched, the registered project and the spec alike.
                *PROBED,
            ]
        )
        claimed = queue_job(status="claimed", projectSpec=wire_spec(spec))
        running = queue_job(status="running", node="lavender", projectSpec=wire_spec(spec))
        endpoint = FakeQueue(
            [
                dump_json_str({"jobs": []}),
                dump_json_str({"claimed": claimed}),
                dump_json_str({"job": running}),
            ],
            specs=[spec_row(DEMO_PROJECT, spec)],
        )
        _test_hooks.http_post = endpoint

        assert node_agent.main(node_argv(config_path)) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_claim", "dispatch_report"]
        assert endpoint.arguments[1]["projects"] == [DEMO_PROJECT]
        assert endpoint.arguments[1]["specs"] == [spec["digest"]]
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
        (row,) = records.latest_rows(loaded.ledger)
        assert loaded.require_run_plan(row)["minimum_workers"] == 1
        # The claim's copy went with its host claim; the run's stays until it closes.
        assert sorted(path.name for path in loaded.run_specs.iterdir()) == [
            f"{spec_records.run_holder(row['run_id'])}.json"
        ]
