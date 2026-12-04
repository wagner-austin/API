"""The inspect lane at the tick level (MCPs board task 3e9c99af): a claimed
``inspect`` job verifies the installed fleet-audit release, runs its
``fleet-inspect`` with only the job's machine and probe, and closes with the
inspection it printed through ``dispatch_report``'s ``inspected``.

Split by role like ``test_agent_netboot.py``: the queue speaks the real wire
shape, and the verifier and the CLI go through the same command hook every
dispatch test uses, faked at that seam; ``test_fleet_inspect.py`` runs the
command against a real process.
"""

from __future__ import annotations

import pathlib
import threading
from collections.abc import Sequence
from typing import Final

import pytest
from platform_core.errors import AppError
from platform_core.json_utils import JSONObject, JSONValue, dump_json_str, load_json_str

from fleet.cli import agent, agent_lanes
from fleet.contracts.dispatch import DispatchLane
from fleet.core import _test_hooks, fleet_inspect, sealed_release
from tests._agent_cli import (
    HELD_THEN_CLAIMED,
    HUB_HOST,
    NOTHING_HELD,
    agent_argv,
    bind_hub_tick,
    placed_argv,
    tick_run_id,
)
from tests._hub_tick import UNROLLED_TICK, unrolled_calls
from tests._queue_fakes import FakeQueue, ToolRefusal, queue_job
from tests._thread_fakes import WAIT_SECONDS
from tests.conftest import FakeRun, failed, ok

RELEASE_ID: Final = "5d0e6b1c2a3f4e5d6c7b8a9f0e1d2c3b"
REVISION: Final = "c3f1e2d4b5a6978869a7b6c5d4e3f2a1b0c9d8e7"

#: The line the CLI prints for pendragon's services, as fleet-mcp encodes it.
ANSWER: Final = (
    '{"node":"pendragon","hostname":"pendragon","probe":"services",'
    '"startedAt":"2026-11-17T06:00:00.000Z","finishedAt":"2026-11-17T06:00:01.200Z",'
    '"exitStatus":0,"data":{"systemState":"running","failedUnits":{"lines":[],"total":0}},'
    '"error":null}'
)

SUBMITTER: Final = "opus-mcps-1117-eeab"


@pytest.fixture(name="credentials_in_env", autouse=True)
def _credentials_in_env() -> None:
    """The queue's variables, and the machine and unit the tick runs in."""
    bind_hub_tick()


def place(tmp_path: pathlib.Path) -> dict[str, pathlib.Path]:
    """Lay out the installed release and the workspace, keyed by the flag naming each.

    Args:
        tmp_path: The test's temporary directory.

    Returns:
        The release checkout and the workspace.
    """
    release = tmp_path / "releases" / "fleet-audit" / RELEASE_ID / "MCPs"
    release.mkdir(parents=True)
    workspace = tmp_path / "MCPs"
    workspace.mkdir()
    return {agent_lanes.INSPECT_RELEASE_FLAG: release, agent_lanes.WORKSPACE_FLAG: workspace}


def verify_reply(release: pathlib.Path) -> _test_hooks.CommandResult:
    """The release's verifier, answering that its seal holds.

    Args:
        release: The release's checkout.

    Returns:
        Exit 0 with the line MCPs maketools prints.
    """
    return ok(f"{sealed_release.verified_line('fleet-audit', RELEASE_ID, REVISION, release)}\n")


def expected_inspection(paths: dict[str, pathlib.Path]) -> tuple[str, ...]:
    """The command the agent runs for pendragon's services from the planted release.

    Args:
        paths: What :func:`place` laid out.

    Returns:
        The argv :func:`fleet.core.fleet_inspect.inspect_argv` composes.
    """
    release = paths[agent_lanes.INSPECT_RELEASE_FLAG]
    return fleet_inspect.inspect_argv(
        fleet_inspect.InspectPlace(
            release=release, nodejs="node", workspace=paths[agent_lanes.WORKSPACE_FLAG]
        ),
        sealed_release.SealedRelease(release=RELEASE_ID, revision=REVISION, root=release),
        fleet_inspect.InspectTarget(node="pendragon", probe="services"),
    )


def inspect_row(**overrides: JSONValue) -> JSONObject:
    """A claimed inspect row in the real wire shape.

    Args:
        **overrides: Fields to vary.

    Returns:
        The wire object: the probe as the project, the machine to read as
        the requested node, and no commit (MCPs mig 987).
    """
    fields: dict[str, JSONValue] = {
        "status": "claimed",
        "command": "inspect",
        "project": "probes/services",
        "requestedNode": "pendragon",
        "submittedBy": SUBMITTER,
        "sha": None,
    }
    fields.update(overrides)
    return queue_job(**fields)


#: The queue's answer to a claim that finds its lane empty.
NOTHING_CLAIMED: Final = dump_json_str({"claimed": None})

#: An inspect tick's calls before its inspections run (MCPs board task
#: afbb3df1): the give-back's list, the claim that took the job, and the
#: claim that found the lane empty, since an inspect tick claims every
#: inspection queued before it runs any.
INSPECT_CLAIMED: Final = (*HELD_THEN_CLAIMED, "dispatch_claim")


def ran_queue(closed: str) -> FakeQueue:
    """The queue's answers for an inspect tick whose one inspection ran.

    Args:
        closed: The status it closes with.

    Returns:
        The give-back's list, the claim, the claim finding the lane empty,
        the start report and the closing report.
    """
    return FakeQueue(
        [
            NOTHING_HELD,
            dump_json_str({"claimed": inspect_row()}),
            NOTHING_CLAIMED,
            dump_json_str({"job": inspect_row(status="running", node=HUB_HOST)}),
            dump_json_str({"job": inspect_row(status=closed, node=HUB_HOST)}),
        ]
    )


def refused_queue(*, drained: bool, **claimed: JSONValue) -> FakeQueue:
    """The queue's answers for an inspection refused before it ran.

    Args:
        drained: Whether the tick claims again after it, as an inspect tick
            does; a hub tick claims one job.
        **claimed: Fields to vary on the claimed row.

    Returns:
        The give-back's list, the claim, the claim finding the lane empty
        when ``drained``, and the refusal report.
    """
    return FakeQueue(
        [
            NOTHING_HELD,
            dump_json_str({"claimed": inspect_row(**claimed)}),
            *([NOTHING_CLAIMED] if drained else []),
            dump_json_str({"job": inspect_row(status="refused")}),
        ]
    )


def inspect_argv(
    config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
) -> list[str]:
    """One inspect tick's command line with the planted place.

    Args:
        config_path: The workspace document.
        repo: The monorepo root.
        tmp_path: Where :func:`place` lays the release and workspace out.

    Returns:
        The argument list.
    """
    return placed_argv(DispatchLane.INSPECT, config_path, repo, place(tmp_path))


class TestTheInspectLane:
    def test_an_answered_probe_closes_the_job_with_its_inspection(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        paths = place(tmp_path)
        release = paths[agent_lanes.INSPECT_RELEASE_FLAG]
        runner = FakeRun([verify_reply(release), ok(f"{ANSWER}\n")])
        _test_hooks.run = runner
        endpoint = ran_queue("passed")
        _test_hooks.http_post = endpoint

        argv = placed_argv(DispatchLane.INSPECT, config_path, repo, paths)
        assert agent.main(argv) == 0

        assert endpoint.tools == [*INSPECT_CLAIMED, "dispatch_report", "dispatch_report"]
        assert endpoint.arguments[0]["claimedBy"] == f"fleet-inspect-{HUB_HOST}"
        # Every inspection, whatever machine it names: the machine is the target.
        assert endpoint.arguments[1]["lane"] == "inspect"
        assert "node" not in endpoint.arguments[1]
        assert endpoint.arguments[2] == endpoint.arguments[1]
        # The release's own verifier, then its own CLI, and no hub pass after.
        assert runner.calls == [
            sealed_release.verify_argv(release, "fleet-audit"),
            expected_inspection(paths),
        ]
        assert runner.timeouts == [300, fleet_inspect.INSPECT_TIMEOUT_SECONDS]
        assert runner.set_env == [(), ()]
        # Nothing from the job but its machine and its probe reaches the CLI,
        # after the -- that ends node's own options (test claim d225677f,
        # upheld).
        assert runner.calls[1][4:] == (
            "--",
            "--workspace",
            str(paths[agent_lanes.WORKSPACE_FLAG]),
            "--node",
            "pendragon",
            "--probe",
            "services",
        )
        started = endpoint.arguments[3]
        assert (started["action"], started["node"], started["runId"]) == (
            "start",
            HUB_HOST,
            tick_run_id(),
        )
        # Exactly these keys, so no status rides along and the claim it is
        # about is named (MCPs board task 6f26aeb5).
        assert started["claimGeneration"] == 1
        assert endpoint.arguments[4] == {
            "action": "inspected",
            "jobId": started["jobId"],
            "claimGeneration": 1,
            "inspection": load_json_str(ANSWER),
            "agent": started["agent"],
            "sessionId": started["sessionId"],
            "cwd": started["cwd"],
        }

    def test_the_cli_s_refusal_closes_the_job_refused_in_its_own_words(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        paths = place(tmp_path)
        refusal = "INSPECT_NODE_DISABLED: pendragon is disabled in the fleet registry"
        _test_hooks.run = FakeRun(
            [verify_reply(paths[agent_lanes.INSPECT_RELEASE_FLAG]), failed(2, f"{refusal}\n")]
        )
        endpoint = ran_queue("refused")
        _test_hooks.http_post = endpoint

        assert agent.main(placed_argv(DispatchLane.INSPECT, config_path, repo, paths)) == 0

        closed = endpoint.arguments[4]
        assert (closed["action"], closed["status"]) == ("close", "refused")
        assert "exitCode" not in closed
        assert closed["detail"] == (
            f"fleet-inspect services of pendragon from sealed release {RELEASE_ID} "
            f"(revision {REVISION}) refused: {refusal}"
        )

    def test_a_run_that_never_answered_closes_the_job_failed(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        paths = place(tmp_path)
        _test_hooks.run = FakeRun(
            [
                verify_reply(paths[agent_lanes.INSPECT_RELEASE_FLAG]),
                failed(1, "INSPECT_RUN_UNANSWERED: pendragon: copy exited 255\n"),
            ]
        )
        endpoint = ran_queue("failed")
        _test_hooks.http_post = endpoint

        assert agent.main(placed_argv(DispatchLane.INSPECT, config_path, repo, paths)) == 0

        closed = endpoint.arguments[4]
        assert (closed["action"], closed["status"], closed["exitCode"]) == ("close", "failed", 1)

    def test_a_job_naming_no_machine_is_refused_before_the_release_is_read(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        runner = FakeRun([])
        _test_hooks.run = runner
        endpoint = refused_queue(drained=True, requestedNode=None)
        _test_hooks.http_post = endpoint

        assert agent.main(inspect_argv(config_path, repo, tmp_path)) == 0

        assert runner.calls == []
        refused = endpoint.arguments[3]
        assert refused["status"] == "refused"
        assert str(refused["detail"]).startswith(f"{fleet_inspect.JOB_MALFORMED_CODE}: ")

    def test_a_release_failing_its_seal_refuses_the_job_with_nothing_run(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        runner = FakeRun([failed(1, "SEAL BROKEN\n")])
        _test_hooks.run = runner
        endpoint = refused_queue(drained=True)
        _test_hooks.http_post = endpoint

        assert agent.main(inspect_argv(config_path, repo, tmp_path)) == 0

        assert len(runner.calls) == 1
        assert endpoint.tools == [*INSPECT_CLAIMED, "dispatch_report"]
        assert endpoint.arguments[3]["status"] == "refused"

    def test_a_hub_runner_that_claims_an_inspection_refuses_it_naming_the_flags(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """A job is run by its command, whichever lane gave it, so a runner
        started without a fleet-audit release refuses an inspection rather
        than guess one."""
        runner = FakeRun([*UNROLLED_TICK])
        _test_hooks.run = runner
        endpoint = refused_queue(drained=False)
        _test_hooks.http_post = endpoint

        assert agent.main(agent_argv(config_path, repo)) == 0

        assert runner.calls == [*unrolled_calls(repo)]
        assert endpoint.arguments[2]["detail"] == (
            f"{fleet_inspect.NO_RELEASE_CODE}: this runner was started without "
            "--inspect-release, --nodejs, --workspace, so it has no fleet-audit release to "
            "inspect from; the control duty's fleet-inspect runner claims the inspect lane"
        )


class TestTheInspectCommandLine:
    @pytest.mark.parametrize(
        ("extra", "named", "why"),
        [
            (
                ["--node", "pendragon"],
                "--node",
                "it claims every inspection, and the machine an inspection names is its target",
            ),
            (["--served-root", "/srv/corvis-netboot"], "--served-root", "only a netboot tick arms"),
            (
                ["--mcps-root", "/home/corvis/PROJECTS/MCPs"],
                "--mcps-root",
                "only a hub tick rebuilds the bases",
            ),
        ],
    )
    def test_an_inspect_tick_refuses_another_lanes_flags(
        self,
        config_path: pathlib.Path,
        repo: pathlib.Path,
        tmp_path: pathlib.Path,
        extra: list[str],
        named: str,
        why: str,
    ) -> None:
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint
        argv = inspect_argv(config_path, repo, tmp_path)

        with pytest.raises(ValueError) as refused:
            agent.main([*argv, *extra])

        assert str(refused.value) == f"FLEET_AGENT_USAGE: the inspect lane takes no {named}; {why}"
        assert endpoint.tools == []

    def test_a_netboot_tick_refuses_the_inspect_flags_it_does_not_read(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        argv = placed_argv(DispatchLane.NETBOOT, config_path, repo, {})

        with pytest.raises(ValueError) as refused:
            agent.main([*argv, "--workspace", str(tmp_path)])

        assert str(refused.value) == (
            "FLEET_AGENT_USAGE: the netboot lane takes no --workspace; "
            "only an inspect tick inspects"
        )

    def test_an_inspect_tick_without_its_release_is_refused_before_any_claim(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        paths = place(tmp_path)
        del paths[agent_lanes.INSPECT_RELEASE_FLAG]
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint

        with pytest.raises(ValueError, match="--inspect-release"):
            agent.main(placed_argv(DispatchLane.INSPECT, config_path, repo, paths))

        assert endpoint.tools == []


class InspectionsAtOnce:
    """A command seam whose inspections answer only once all of them have started.

    Satisfies :class:`~fleet.core._test_hooks.RunProtocol`. The release's
    verifier answers at once; each inspection then waits at a barrier of
    every inspection the case queued, so they answer only when they run at
    the same time, and a tick running them one after another breaks the
    barrier after :data:`tests._thread_fakes.WAIT_SECONDS` instead.

    Attributes:
        inspected: The probe each inspection was asked, in the order they
            reached the barrier.
    """

    inspected: list[str]

    def __init__(self, release: pathlib.Path, inspections: int) -> None:
        """Hold the release's verifier and a barrier of every inspection.

        Args:
            release: The planted release's checkout.
            inspections: How many inspections the case queued.
        """
        self._verify = sealed_release.verify_argv(release, "fleet-audit")
        self._release = release
        self._barrier = threading.Barrier(inspections, timeout=WAIT_SECONDS)
        self._lock = threading.Lock()
        self.inspected = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: int,
        stdin_bytes: bytes | None = None,
        unset_env: Sequence[str] = (),
        set_env: Sequence[tuple[str, str]] = (),
    ) -> _test_hooks.CommandResult:
        """Answer the verifier at once and an inspection once all have started.

        Args:
            argv: The command.
            timeout_seconds: Its deadline, unread.
            stdin_bytes: Unread.
            unset_env: Unread.
            set_env: Unread.

        Returns:
            The verifier's seal line, or the inspection's one JSON line.

        Raises:
            threading.BrokenBarrierError: When the other inspections did not
                start within the wait.
        """
        if tuple(argv) == self._verify:
            return verify_reply(self._release)
        with self._lock:
            self.inspected.append(argv[-1])
        self._barrier.wait()
        return ok(f"{ANSWER}\n")


class TestAnInspectTickDrainsItsLane:
    """MCPs board task afbb3df1: an inspection is a read-only probe, so an
    inspect tick claims every one queued, up to its bound, before it runs any,
    and runs them at once."""

    def test_the_inspections_queued_are_all_claimed_and_run_at_once(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        paths = place(tmp_path)
        jobs = {
            "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa": "services",
            "bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb": "os",
        }
        runner = InspectionsAtOnce(paths[agent_lanes.INSPECT_RELEASE_FLAG], len(jobs))
        _test_hooks.run = runner
        # The real pool: the barrier holds only when the inspections run together.
        _test_hooks.executor = _test_hooks._default_executor
        endpoint = FakeQueue(
            [
                NOTHING_HELD,
                *(
                    dump_json_str({"claimed": inspect_row(id=job, project=f"probes/{probe}")})
                    for job, probe in jobs.items()
                ),
                NOTHING_CLAIMED,
                *(dump_json_str({"job": inspect_row(status="running")}) for _ in jobs),
                *(dump_json_str({"job": inspect_row(status="passed")}) for _ in jobs),
            ]
        )
        _test_hooks.http_post = endpoint

        assert agent.main(placed_argv(DispatchLane.INSPECT, config_path, repo, paths)) == 0

        # Every claim before any run, then every start before any answer:
        # both waited at the barrier together.
        assert endpoint.tools == [
            "dispatch_list",
            *(["dispatch_claim"] * (len(jobs) + 1)),
            *(["dispatch_report"] * (2 * len(jobs))),
        ]
        started = endpoint.arguments[len(jobs) + 2 : 2 * len(jobs) + 2]
        answered = endpoint.arguments[2 * len(jobs) + 2 :]
        assert {str(each["action"]) for each in started} == {"start"}
        assert {str(each["action"]) for each in answered} == {"inspected"}
        assert {str(each["jobId"]) for each in started} == set(jobs)
        assert {str(each["jobId"]) for each in answered} == set(jobs)
        assert sorted(runner.inspected) == sorted(jobs.values())

    def test_a_tick_claims_no_more_than_its_bound(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        # Decision 298e27ce's bound: the catalog's nine probes of one machine,
        # as the served dispatch_inspect case asks them, and three to spare.
        bound = 12
        runner = FakeRun([])
        _test_hooks.run = runner
        # Each names no machine, so each is refused before anything runs.
        unplaced = dump_json_str({"claimed": inspect_row(requestedNode=None)})
        endpoint = FakeQueue(
            [
                NOTHING_HELD,
                *([unplaced] * bound),
                *(dump_json_str({"job": inspect_row(status="refused")}) for _ in range(bound)),
            ]
        )
        _test_hooks.http_post = endpoint

        assert agent.main(inspect_argv(config_path, repo, tmp_path)) == 0

        assert endpoint.tools == [
            "dispatch_list",
            *(["dispatch_claim"] * bound),
            *(["dispatch_report"] * bound),
        ]
        assert runner.calls == []

    def test_a_queue_error_on_one_inspection_leaves_its_sibling_run_and_is_raised(
        self, config_path: pathlib.Path, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        # Codex's review (board message 9850): one job's queue error must not
        # abandon the others claimed beside it, and must not be swallowed.
        paths = place(tmp_path)
        release = paths[agent_lanes.INSPECT_RELEASE_FLAG]
        runner = FakeRun([verify_reply(release), verify_reply(release), ok(f"{ANSWER}\n")])
        _test_hooks.run = runner
        refused = "DISPATCH_REPORT_STALE: the job's claim generation moved on"
        endpoint = FakeQueue(
            [
                NOTHING_HELD,
                dump_json_str({"claimed": inspect_row(id="aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa")}),
                dump_json_str({"claimed": inspect_row(id="bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb")}),
                NOTHING_CLAIMED,
                ToolRefusal(refused),
                dump_json_str({"job": inspect_row(status="running", node=HUB_HOST)}),
                dump_json_str({"job": inspect_row(status="passed", node=HUB_HOST)}),
            ]
        )
        _test_hooks.http_post = endpoint

        with pytest.raises(AppError) as raised:
            agent.main(placed_argv(DispatchLane.INSPECT, config_path, repo, paths))

        assert refused in str(raised.value)
        assert endpoint.tools == [*INSPECT_CLAIMED, "dispatch_claim", *(["dispatch_report"] * 3)]
        reports = [(str(each["jobId"]), str(each["action"])) for each in endpoint.arguments[4:]]
        assert reports == [
            ("aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa", "start"),
            ("bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb", "start"),
            ("bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb", "inspected"),
        ]
        assert len(runner.calls) == 3
