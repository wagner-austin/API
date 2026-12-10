"""A project spec read as a plan, staged as the check's registry, and kept for its run.

MCPs board task 30ca8546. A spec is decoded as its project's registry file
would be, so it meets every cross-check a registry edit meets; a check
reads it where it reads a registered project, ``CORVIS_FLEET_REGISTRY``'s
``projects/<project>.json``; and every later reader of a claim or a run
finds its plan beside the ledger.
"""

from __future__ import annotations

import pathlib

import pytest
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject

from fleet.cli import _config
from fleet.contracts.dispatch import decode_job
from fleet.contracts.host_claim import HostClaim, LaunchingPlan
from fleet.contracts.job_spec import JobSpec
from fleet.contracts.ledger import LedgerEntry, decode_ledger_entry
from fleet.contracts.source import InstallStep, ProjectSource, encode_project_source
from fleet.core import queue_specs, served_gate, spec_plans, spec_records
from tests._node_agent_fixtures import REMOTE
from tests._queue_fakes import queue_job, wire_spec
from tests._specs import SPEC_ONLY_PROJECT, demo_document, spec_of
from tests.conftest import DEMO_PROJECT

#: A spec of the demo project asking for one worker where the registry asks two.
NARROW = spec_of(demo_document(minimum_workers=1))


def _loaded(config_path: pathlib.Path) -> _config.LoadedWorkspace:
    """The shared one-project workspace, as the runner loads it."""
    return _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})


def _served_document() -> JSONObject:
    """The demo project with an install step of the served phase."""
    step = InstallStep(phase=served_gate.SERVED_PHASE, argv=("make", "served-lane"))
    source = ProjectSource(remote=REMOTE, path=DEMO_PROJECT, install=(step,), companions=())
    return demo_document(source=encode_project_source(source))


def _row(run_id: str, project: str) -> LedgerEntry:
    """A running ledger row, through the ledger's own decoder."""
    return decode_ledger_entry(
        {
            "run_id": run_id,
            "node": "lavender",
            "host": "lavender",
            "project": project,
            "agent": "opus-fleet-0904",
            "session_id": "acc774c0-3bc3-4cce-9dda-c7a12fb99519",
            "started_unix": 100,
            "ended_unix": 100,
            "outcome": "running",
            "exit_code": -1,
            "workers": 1,
            "detail": "",
        }
    )


class TestTheSpecsPlan:
    def test_a_spec_is_its_project_s_plan_registered_or_not(
        self, config_path: pathlib.Path
    ) -> None:
        workspace = _loaded(config_path).workspace

        narrowed = spec_plans.spec_plan(workspace, project=DEMO_PROJECT, spec=NARROW)
        spec_only = spec_plans.spec_plan(workspace, project=SPEC_ONLY_PROJECT, spec=NARROW)

        assert narrowed == {**workspace["projects"][DEMO_PROJECT], "minimum_workers": 1}
        assert spec_only == narrowed

    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            ("{", "not JSON"),
            (spec_of(demo_document(minimum_workers="two"))["text"], "mistyped"),
            (spec_of(demo_document(required_tags=["no-such-tag"]))["text"], "undeclared tag"),
        ],
    )
    def test_a_spec_the_rolled_registry_cannot_read_is_refused_in_the_decoder_s_words(
        self, config_path: pathlib.Path, text: str, reason: str
    ) -> None:
        spec = spec_of(demo_document())
        refused = JobSpec(text=text, digest=spec["digest"])

        with pytest.raises(AppError) as raised:
            spec_plans.spec_plan(_loaded(config_path).workspace, project=DEMO_PROJECT, spec=refused)

        assert raised.value.code is FleetErrorCode.PROJECT_SPEC_INVALID, reason
        assert raised.value.message.startswith(
            f"the project spec {spec['digest'][:12]} of {DEMO_PROJECT} does not decode against "
            "the rolled registry: "
        )

    def test_a_spec_declaring_a_served_lane_is_refused(self, config_path: pathlib.Path) -> None:
        spec = spec_of(_served_document())

        with pytest.raises(AppError) as raised:
            spec_plans.spec_plan(_loaded(config_path).workspace, project=DEMO_PROJECT, spec=spec)

        assert raised.value.code is FleetErrorCode.PROJECT_SPEC_INVALID
        assert f"declares a {served_gate.SERVED_PHASE} install step" in raised.value.message

    def test_a_job_runs_under_its_spec_s_plan_else_its_registered_project_s(
        self, config_path: pathlib.Path
    ) -> None:
        workspace = _loaded(config_path).workspace
        registered = decode_job(queue_job(), answer="{}")
        carried = decode_job(queue_job(projectSpec=wire_spec(NARROW)), answer="{}")

        assert spec_plans.job_plan(workspace, registered) == workspace["projects"][DEMO_PROJECT]
        assert spec_plans.job_plan(workspace, carried)["minimum_workers"] == 1

    def test_a_spec_the_runner_cannot_read_is_left_out_of_its_candidates_and_logged(
        self, config_path: pathlib.Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        served = spec_of(_served_document())
        queued = (
            queue_specs.QueuedSpec(project=DEMO_PROJECT, spec=NARROW),
            queue_specs.QueuedSpec(project=SPEC_ONLY_PROJECT, spec=served),
        )
        workspace = _loaded(config_path).workspace

        with caplog.at_level("INFO"):
            candidates = spec_plans.spec_candidates(workspace, queued, alias="lavender")

        assert candidates == {
            NARROW["digest"]: spec_plans.SpecCandidate(
                project=DEMO_PROJECT,
                plan=spec_plans.spec_plan(workspace, project=DEMO_PROJECT, spec=NARROW),
            )
        }
        assert f"lavender leaves out a queued spec: the project spec {served['digest'][:12]}" in (
            caplog.text
        )


class TestTheStagedRegistry:
    def test_the_check_reads_the_spec_as_its_project_s_registry_file(
        self, config_path: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        loaded = _loaded(config_path)
        before = {path: path.read_bytes() for path in loaded.registry.rglob("*") if path.is_file()}

        copy = spec_plans.stage_registry(
            loaded.registry, tmp_path / "attempt", project=SPEC_ONLY_PROJECT, spec=NARROW
        )

        staged = _config.load_workspace({_config.CONFIG_FLAG: str(copy)}).workspace
        assert staged["projects"] == {
            **loaded.workspace["projects"],
            SPEC_ONLY_PROJECT: spec_plans.spec_plan(
                loaded.workspace, project=SPEC_ONLY_PROJECT, spec=NARROW
            ),
        }
        assert copy == tmp_path / "attempt" / "registry"
        after = {path: path.read_bytes() for path in loaded.registry.rglob("*") if path.is_file()}
        assert after == before


class TestTheKeptSpec:
    def test_a_kept_spec_is_the_plan_of_its_claim_and_its_run_until_dropped(
        self, config_path: pathlib.Path
    ) -> None:
        loaded = _loaded(config_path)
        claim = spec_records.job_holder("job-a")
        run = _row("run-a", SPEC_ONLY_PROJECT)
        spec_records.keep(loaded.run_specs, claim, NARROW)
        spec_records.keep(loaded.run_specs, spec_records.run_holder("run-a"), NARROW)
        expected = spec_plans.spec_plan(loaded.workspace, project=SPEC_ONLY_PROJECT, spec=NARROW)

        assert loaded.run_specs == loaded.ledger.parent / spec_records.RUN_SPECS_DIRECTORY
        assert loaded.plan_of(claim, SPEC_ONLY_PROJECT) == expected
        assert loaded.require_run_plan(run) == expected

        spec_records.drop(loaded.run_specs, claim)
        spec_records.drop_run(loaded.ledger, "run-a")

        assert loaded.plan_of(claim, SPEC_ONLY_PROJECT) is None
        assert loaded.run_plan(run) is None
        assert sorted(loaded.run_specs.iterdir()) == []

    def test_a_registered_job_keeps_nothing_and_reads_the_registry(
        self, config_path: pathlib.Path
    ) -> None:
        loaded = _loaded(config_path)
        holder = spec_records.run_holder("run-b")

        spec_records.keep(loaded.run_specs, holder, None)

        assert not loaded.run_specs.exists()
        registered = loaded.workspace["projects"][DEMO_PROJECT]
        assert loaded.require_run_plan(_row("run-b", DEMO_PROJECT)) == registered

    def test_a_run_neither_kept_nor_registered_is_refused(self, config_path: pathlib.Path) -> None:
        with pytest.raises(AppError) as raised:
            _loaded(config_path).require_run_plan(_row("run-c", SPEC_ONLY_PROJECT))

        assert raised.value.code is FleetErrorCode.WORKSPACE_PROJECT_UNKNOWN

    def test_each_launch_under_way_is_charged_its_own_plan(self, config_path: pathlib.Path) -> None:
        loaded = _loaded(config_path)
        spec_records.keep(loaded.run_specs, spec_records.job_holder("job-s"), NARROW)

        def claim(job_id: str, project: str) -> HostClaim:
            return HostClaim(
                job_id=job_id,
                runner="fleet-node-lavender",
                project=project,
                workers=1,
                cores=1,
                ram_gb=1.1,
                until_unix=200,
            )

        launching = loaded.launching_plans(
            (claim("job-s", SPEC_ONLY_PROJECT), claim("job-r", DEMO_PROJECT))
        )

        assert launching == (
            LaunchingPlan(
                project=SPEC_ONLY_PROJECT,
                plan=spec_plans.spec_plan(loaded.workspace, project=SPEC_ONLY_PROJECT, spec=NARROW),
            ),
            LaunchingPlan(project=DEMO_PROJECT, plan=loaded.workspace["projects"][DEMO_PROJECT]),
        )
