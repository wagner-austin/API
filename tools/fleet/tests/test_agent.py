"""One tick of the hub runner, against a faked queue and a faked fleet.

The queue speaks the real JSON-RPC-over-SSE shape and the node speaks through
the same command hook every other dispatch test uses, so what is exercised is
the real engine with only the two boundaries this machine cannot cross in a
test faked.

WHAT THIS RUNNER IS NOW. Since MCPs board task fd5cabfa the hub runner claims
the queue's HUB lane only: the rebuild and the session verbs, each run on the
hub and closed in the tick that claimed it (``test_agent_rebuild.py`` and
``test_agent_restart.py`` carry those). The make targets are the node lane,
one :mod:`fleet.cli.node_agent` per enabled node (``test_node_agent.py``).
What is asserted here is the shape of the hub tick itself: that it claims
from the hub lane with no tags, collects nothing because it starts nothing,
refuses to run without the queue's credentials, and observes the fleet's
sessions after the queue work.
"""

from __future__ import annotations

import pathlib
import runpy
import sys

import pytest
from board_watch import _test_hooks as board_watch_hooks
from board_watch import config as board_config
from platform_core.error_codes_tooling import BoardWatchErrorCode
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject, JSONTypeError, dump_json_str
from platform_core.mcp_testing import DECLARED_TASKBOARD_URL

from fleet.cli import agent, hub_jobs
from fleet.contracts.dispatch import DispatchLane
from fleet.core import _test_hooks, queue
from tests._agent_cli import NOTHING_HELD, agent_argv, bind_hub_tick, sessions_argv
from tests._hub_tick import UNROLLED, UNROLLED_TICK, unrolled_calls
from tests._queue_fakes import FakeEnv, FakeQueue
from tests._registry import write_registry
from tests._roster_fixtures import machine_document, machine_of, machines_of
from tests.conftest import FakeRun, failed, ok, workspace_document

#: The board's variables for the observe pass, with the url overridden so
#: no test reads the MCPs checkout's endpoint declaration.
BOARD_ENV = {
    board_config.API_KEY_VARIABLE: "board-key",
    board_config.TENANT_ID_VARIABLE: "tenant",
    board_config.URL_VARIABLE: DECLARED_TASKBOARD_URL,
}


@pytest.fixture(name="credentials_in_env", autouse=True)
def _credentials_in_env() -> None:
    """Give every test the two variables the agent refuses to run without,
    and the machine and unit a hub runner's tick runs in."""
    bind_hub_tick()


class TestAnEmptyHubLane:
    def test_a_tick_with_nothing_to_do_succeeds(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """The outcome of most ticks, and it must be exit 0 -- a scheduling
        loop that stopped on an empty lane would stop immediately."""
        endpoint = FakeQueue([NOTHING_HELD, dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        assert agent.main(agent_argv(config_path, repo)) == 0
        assert endpoint.tools == ["dispatch_list", "dispatch_claim"]

    def test_the_claim_is_the_hub_lane_with_no_tags_and_nothing_is_collected(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """The partition that keeps a revive out of a queue of checks (board
        task fd5cabfa, A5): this runner asks for hub verbs only. Every hub
        verb closes in its own tick, so the jobs it holds are asked for first
        only to give back those whose run a restart ended (MCPs board task
        05dd6588), and the claim holds the short pre-start lease."""
        endpoint = FakeQueue([NOTHING_HELD, dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        agent.main(agent_argv(config_path, repo))

        assert endpoint.tools == ["dispatch_list", "dispatch_claim"]
        assert endpoint.arguments[0]["claimedBy"] == "fleet-hub-diphtheria"
        assert endpoint.arguments[0]["status"] == "live"
        assert endpoint.arguments[1]["lane"] == "hub"
        assert endpoint.arguments[1]["tags"] == []
        assert endpoint.arguments[1]["leaseSeconds"] == hub_jobs.PRESTART_LEASE_SECONDS
        assert "node" not in endpoint.arguments[1]


class TestTheSessionsLane:
    """The sessions duty's runner (MCPs board task c39ee056): it claims the
    session verbs for its own machine and runs neither hub pass."""

    def test_a_sessions_tick_claims_its_lane_for_its_node_and_nothing_else(
        self, config_path: pathlib.Path, repo: pathlib.Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = FakeRun([])
        _test_hooks.run = run
        endpoint = FakeQueue([NOTHING_HELD, dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        with caplog.at_level("INFO"):
            assert agent.main(sessions_argv(config_path, repo, "ziggurat")) == 0

        assert endpoint.tools == ["dispatch_list", "dispatch_claim"]
        assert endpoint.arguments[0]["claimedBy"] == "fleet-sessions-ziggurat"
        assert endpoint.arguments[1]["lane"] == "sessions"
        assert endpoint.arguments[1]["node"] == "ziggurat"
        assert endpoint.arguments[1]["tags"] == []
        # No publish pass read the rolled ref, and no observe pass ran.
        assert run.calls == []
        messages = [record.getMessage() for record in caplog.records]
        assert "sessions lane empty" in messages
        assert not any("observation" in message for message in messages)

    def test_a_sessions_tick_names_its_machine(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint
        argv = sessions_argv(config_path, repo, "ziggurat")[:-2]

        with pytest.raises(ValueError, match="--node"):
            agent.main(argv)

        assert endpoint.tools == []

    def test_a_sessions_tick_refuses_the_hub_passes_flag(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint

        with pytest.raises(ValueError) as refused:
            agent.main(
                [*sessions_argv(config_path, repo, "ziggurat"), agent.MCPS_ROOT_FLAG, "MCPs"]
            )

        assert str(refused.value) == (
            "FLEET_AGENT_USAGE: the sessions lane takes no --mcps-root; only a hub tick "
            "rebuilds the bases"
        )
        assert endpoint.tools == []

    def test_the_identity_registry_flag_is_gone(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """The machines are the registry's own (MCPs board task e447de72), so
        a tick naming MCPs' old roster is refused as unknown, not ignored."""
        _test_hooks.http_post = FakeQueue([])

        with pytest.raises(ValueError, match="unknown argument '--registry'"):
            agent.main([*agent_argv(config_path, repo), "--registry", "fleet-nodes.json"])

    @pytest.mark.parametrize("word", ["node", "hub-announce", ""])
    def test_a_lane_this_runner_does_not_claim_is_refused(self, word: str) -> None:
        with pytest.raises(ValueError) as refused:
            agent.require_runner_lane(word)

        assert str(refused.value) == (
            "FLEET_AGENT_USAGE: --lane is one of ['hub', 'sessions', 'netboot', 'inspect'], "
            f"not {word!r}"
        )

    def test_each_lane_word_names_its_lane(self) -> None:
        assert agent.require_runner_lane("hub") is DispatchLane.HUB
        assert agent.require_runner_lane("sessions") is DispatchLane.SESSIONS
        assert agent.require_runner_lane("netboot") is DispatchLane.NETBOOT
        assert agent.require_runner_lane("inspect") is DispatchLane.INSPECT

    def test_a_tick_without_a_lane_is_refused_before_any_call(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint

        with pytest.raises(ValueError, match="--lane"):
            agent.main(agent_argv(config_path, repo)[:-2])

        assert endpoint.tools == []


class TestCredentialsAndEntryPoint:
    def test_a_missing_credential_stops_the_tick_before_any_call(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        _test_hooks.env = FakeEnv({})
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint

        with pytest.raises(AppError) as raised:
            agent.main(agent_argv(config_path, repo))

        assert raised.value.code is FleetErrorCode.QUEUE_CREDENTIALS_MISSING
        assert endpoint.tools == []

    def test_a_malformed_workspace_stops_the_tick_before_any_call(
        self, tmp_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """The hub lane dispatches nothing to a node, and the workspace is
        still read: a runner whose registry does not decode has no business
        claiming, and the node runners beside it read the same registry."""
        document = workspace_document()
        machine_of(document, "lavender")["dispatch"] = "never dispatched to"
        broken = write_registry(tmp_path / "registry", document)
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint

        with pytest.raises(JSONTypeError, match="no machine declares what dispatch may take"):
            agent.main(agent_argv(broken, repo))

        assert endpoint.tools == []

    def test_a_node_scoped_agent_passes_its_node_to_the_claim(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        endpoint = FakeQueue([NOTHING_HELD, dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        agent.main([*agent_argv(config_path, repo), agent.NODE_FLAG, "diphtheria"])

        assert endpoint.arguments[1]["node"] == "diphtheria"

    def test_the_console_entry_point_exits_zero(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        _test_hooks.http_post = FakeQueue([NOTHING_HELD, dump_json_str({"claimed": None})])
        saved = sys.argv
        sys.argv = ["fleet-agent", *agent_argv(config_path, repo)]
        try:
            with pytest.raises(SystemExit) as raised:
                agent.entrypoint()
        finally:
            sys.argv = saved

        assert raised.value.code == 0

    def test_running_as_a_module_actually_runs(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """The half that silently goes missing without an `if __name__` block:
        `python -m` would import the module, run nothing, and exit 0 -- which
        reads as a tick that found an empty queue, on a runner that never
        asked."""
        _test_hooks.http_post = FakeQueue([NOTHING_HELD, dump_json_str({"claimed": None})])
        saved_argv = sys.argv
        saved_module = sys.modules.pop("fleet.cli.agent", None)
        sys.argv = ["x", *agent_argv(config_path, repo)]
        try:
            with pytest.raises(SystemExit) as raised:
                runpy.run_module("fleet.cli.agent", run_name="__main__", alter_sys=False)
        finally:
            sys.argv = saved_argv
            if saved_module is not None:
                sys.modules["fleet.cli.agent"] = saved_module

        assert raised.value.code == 0


class TestAnnounce:
    """The hub runner's one-time check-in (MCPs board task 2fecad69).

    The queue's close writer posts a task-naming job's outcome under the
    closing runner's label, and the board admits a post only from a session
    on its ledger, so the hub runner registers itself as each node runner
    does."""

    def test_announce_registers_the_hub_runner_and_claims_nothing(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        board_watch_hooks.env = FakeEnv(BOARD_ENV)
        _test_hooks.env = FakeEnv({})
        _test_hooks.hostname = lambda: "diphtheria"
        endpoint = FakeQueue(["checked in"])
        _test_hooks.http_post = endpoint

        assert agent.main([*agent_argv(config_path, repo), queue.ANNOUNCE_FLAG]) == 0

        # The queue's credentials are unset and nothing asked for them: an
        # announce touches the board alone.
        assert endpoint.tools == ["task_post"]
        checkin = endpoint.arguments[0]
        assert checkin["kind"] == "checkin"
        assert checkin["harness"] == "fleet-agent"
        assert checkin["machine"] == f"{sys.platform}:diphtheria"
        # MCPs board task 70155f6b: the reserved room MCPs
        # packages/board-registry/src/rooms.json keeps for standing services.
        assert checkin["room"] == "events"
        assert checkin["agent"] == "fleet-hub-diphtheria"
        assert checkin["sessionId"] == "33333333-cccc-4ccc-8ccc-333333333333"
        assert checkin["body"] == (
            "fleet-hub-diphtheria: claims the queue's hub lane (build-bases) and closes each "
            "job it claims, which posts the outcome to the job's task thread under this label"
        )

    def test_announce_registers_the_sessions_runner_under_its_own_label(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        board_watch_hooks.env = FakeEnv(BOARD_ENV)
        _test_hooks.env = FakeEnv({})
        _test_hooks.hostname = lambda: "ziggurat"
        endpoint = FakeQueue(["checked in"])
        _test_hooks.http_post = endpoint

        argv = [*sessions_argv(config_path, repo, "ziggurat"), queue.ANNOUNCE_FLAG]
        assert agent.main(argv) == 0

        assert endpoint.tools == ["task_post"]
        checkin = endpoint.arguments[0]
        assert checkin["machine"] == f"{sys.platform}:ziggurat"
        assert checkin["agent"] == "fleet-sessions-ziggurat"
        assert checkin["sessionId"] == "44444444-dddd-4ddd-8ddd-444444444444"
        assert checkin["body"] == (
            "fleet-sessions-ziggurat: claims the queue's sessions lane (the session verbs) and "
            "closes each job it claims, which posts the outcome to the job's task thread under "
            "this label"
        )

    def test_announce_without_the_boards_key_is_refused_before_any_call(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        board_watch_hooks.env = FakeEnv({})
        endpoint = FakeQueue([])
        _test_hooks.http_post = endpoint

        with pytest.raises(AppError) as raised:
            agent.main([*agent_argv(config_path, repo), queue.ANNOUNCE_FLAG])

        assert raised.value.code is BoardWatchErrorCode.API_KEY_MISSING
        assert endpoint.tools == []


def _registry(tmp_path: pathlib.Path) -> pathlib.Path:
    """Write a registry whose roster holds a hub, a worker that sleeps, and one to observe.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        The registry's directory.
    """
    document = workspace_document()
    machines = machines_of(document)
    machines["diphtheria"] = machine_document(
        role="hub", ledger_observer="pcsession", dispatch="the hub"
    )
    machines["serendipity"] = machine_document(
        role="worker", ledger_observer="fleet-arm", dispatch="observed only"
    )
    machine_of(document, "lavender")["enabled"] = False
    return write_registry(tmp_path / "observed", document)


class TestObservingSessions:
    """The second pass: the fleet's Claude Code sessions into the board's ledger."""

    def test_the_tick_walks_the_rosters_workers_after_the_queue_work(
        self,
        repo: pathlib.Path,
        tmp_path: pathlib.Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        board_watch_hooks.env = FakeEnv(BOARD_ENV)
        _test_hooks.run = FakeRun([UNROLLED, failed(255, "ssh: serendipity is asleep"), UNROLLED])
        endpoint = FakeQueue(
            [
                NOTHING_HELD,
                dump_json_str({"claimed": None}),
                "not observed: linux:serendipity refused at t",
            ]
        )
        _test_hooks.http_post = endpoint

        with caplog.at_level("INFO"):
            assert agent.main(agent_argv(_registry(tmp_path), repo)) == 0

        # The queue pass ran, the hub was skipped, the one worker was asked,
        # and its silence was recorded on the board as its refusal and logged
        # as an outcome rather than raised (MCPs board task 56fee128).
        assert endpoint.tools == ["dispatch_list", "dispatch_claim", "task_session_observe"]
        refusal: JSONObject = {
            "code": "NODE_UNREACHABLE",
            "detail": "ssh to serendipity failed while sending "
            "/home/corvis/.fleet/observe-sessions.sh: ssh: serendipity is asleep",
        }
        assert endpoint.arguments[2]["machine"] == "linux:serendipity"
        assert endpoint.arguments[2]["refusal"] == refusal
        # By the node's own prefix, not by the word anywhere in the line: on
        # serendipity the run's stage path carries it too, so the publish and
        # reap passes' lines naming the test repo matched (fleet job
        # cda230e4, MCPs board task cf2e4802).
        lines = [
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("serendipity: ")
        ]
        assert lines == [
            "serendipity: not observed -- not observed: linux:serendipity refused at t"
        ]

    def test_a_worker_that_answers_is_recorded_on_the_board(
        self, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        board_watch_hooks.env = FakeEnv(BOARD_ENV)
        _test_hooks.run = FakeRun(
            [
                UNROLLED,
                ok(""),
                ok(
                    dump_json_str(
                        {
                            "platform": "win32",
                            "hostname": "serendipity",
                            "pidDomain": "win32:serendipity",
                            "records": [],
                        }
                    )
                ),
                UNROLLED,
            ]
        )
        endpoint = FakeQueue(
            [
                NOTHING_HELD,
                dump_json_str({"claimed": None}),
                dump_json_str(
                    {"rows": [], "pagination": {"offset": 0, "limit": 200, "hasMore": False}}
                ),
                "observed 0 session(s) for win32:serendipity (0 new row(s)) at t",
            ]
        )
        _test_hooks.http_post = endpoint

        agent.main(agent_argv(_registry(tmp_path), repo))

        assert endpoint.tools == [
            "dispatch_list",
            "dispatch_claim",
            "task_sessions_list",
            "task_session_observe",
        ]
        assert endpoint.arguments[2]["machine"] == "win32:serendipity"
        assert endpoint.arguments[2]["agent"] == "fleet-hub-diphtheria"

    def test_a_roster_with_nothing_to_observe_says_so_and_touches_no_node(
        self, config_path: pathlib.Path, repo: pathlib.Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The shared roster's one machine declares no fleet-arm observer,
        so no node is asked and the board's key, unset here, is never
        read."""
        run = FakeRun([*UNROLLED_TICK])
        _test_hooks.run = run
        endpoint = FakeQueue([NOTHING_HELD, dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        with caplog.at_level("INFO"):
            agent.main(agent_argv(config_path, repo))

        # The two commands are the publish and reap passes' reads of the
        # rolled ref, which resolved nothing, so the queue was sent no
        # registry and no host was read.
        assert run.calls == [*unrolled_calls(repo)]
        assert endpoint.tools == ["dispatch_list", "dispatch_claim"]
        messages = [record.getMessage() for record in caplog.records]
        assert (
            "observed no session: none of the roster's 1 machine(s) is enabled and declares "
            "ledger_observer fleet-arm"
        ) in messages
        assert "hub lane empty" in messages
        assert any(
            message.startswith("published nothing: FLEET_ROLL_REF_UNRESOLVED: ")
            for message in messages
        )
        assert any(
            message.startswith("reaped nothing: FLEET_ROLL_REF_UNRESOLVED: ")
            for message in messages
        )

    def test_the_board_key_is_required_only_once_the_queue_work_is_done(
        self, repo: pathlib.Path, tmp_path: pathlib.Path
    ) -> None:
        """The two secrets are different containers' keys. A tick refused
        for the board's before the queue pass ran would stall dispatch on a
        credential dispatch does not use."""
        board_watch_hooks.env = FakeEnv({})
        endpoint = FakeQueue([NOTHING_HELD, dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        with pytest.raises(AppError) as raised:
            agent.main(agent_argv(_registry(tmp_path), repo))

        assert raised.value.code is BoardWatchErrorCode.API_KEY_MISSING
        assert endpoint.tools == ["dispatch_list", "dispatch_claim"]
