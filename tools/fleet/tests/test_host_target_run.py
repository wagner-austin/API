"""Running a project's host target on its node, for real (MCPs board task 57791f39, criterion A1).

Each case drives ``python -m fleet.cli.host_target``'s own ``main`` over a
real registry, real git and real ``sh``: the remote is a real repository
whose head renders the project's row, as osrs-lab's renders manual-desktop's
(MCPs board task bdb69009; git's ``url.<path>.insteadOf`` points the
registry's ``rendered_remotes`` https remote at it, so the hub's real fetch
reads it), the hub's mirror and bundle are real, and
every ssh the stage, the run and the retire send is carried out on this
machine by :func:`tests._on_this_machine.on_this_machine`, so the node's
scripts are the ones a node runs. The remote's Makefile has a target that
passes, one that fails and one that outlives its deadline.

Every expected value is read from outside the code under test: the commit
from the test's own ``git rev-parse``, the lines from the Makefile the case
wrote, the statuses from the Makefile's ``exit`` and GNU ``timeout``'s
documented 124.
"""

from __future__ import annotations

import pathlib
import runpy
import sys
import time

import pytest
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject, dump_json_str

from fleet.cli import _config
from fleet.cli import host_target as host_target_cli
from fleet.contracts.feed import FeedKind
from fleet.contracts.host_target import HostTarget
from fleet.contracts.project import ProjectConfig
from fleet.contracts.retire_record import RetireState
from fleet.core import (
    _test_hooks,
    export,
    host_target,
    leases,
    names,
    records,
    rendered,
    retire_owed,
    run_lease,
    spec_plans,
)
from tests._git_fixtures import git
from tests._hub_and_node import HubAndNode
from tests._make_interrupted import make_interrupted
from tests._registry import write_registry
from tests._roster_fixtures import machine_document, machines_of
from tests._toolchain_fixtures import node
from tests.conftest import (
    DEMO_NOW,
    FakeRun,
    FakeTempRoot,
    ok,
    pin_clock,
    workspace_document,
)

#: The project the cases run, and the remote of the repository rendering it,
#: whose name is the key's first segment (MCPs board task bdb69009).
PROJECT = "games/desk"
REMOTE = "https://github.com/example/games.git"

#: The identity the lease names.
AGENT = "opus-mcps-1127-cd54"
SESSION = "cd544177-8b37-4879-86bd-fc61e1fb0ae3"

#: The run every case's lease names: the project, its node and the pinned
#: second (run_lease.run_id_for), worked by hand.
RUN_ID = f"games-desk-lavender-{DEMO_NOW}"

#: The remote's Makefile at its second commit. ``pass`` prints the workers
#: it was given and a line on standard error; ``fail`` exits 3; ``slow``
#: sleeps past any deadline a case gives it.
MAKEFILE = (
    "pass:\n"
    "\t@printf 'built with %s workers\\n' \"$$CORVIS_TEST_MAX_WORKERS\"\n"
    "\t@cat version.txt\n"
    "\t@echo 'a warning' >&2\n"
    "fail:\n"
    "\t@echo 'about to fail'\n"
    "\t@exit 3\n"
    "slow:\n"
    "\t@echo started\n"
    "\t@sleep 300\n"
    "\t@echo finished\n"
)


def _remote(tmp_path: pathlib.Path) -> pathlib.Path:
    """A real repository whose default branch's first commit holds version one.

    Args:
        tmp_path: The case's directory.

    Returns:
        The repository.
    """
    repo = tmp_path / "remote"
    (repo / "desk").mkdir(parents=True)
    git(repo, "init", "--quiet", "-b", "main")
    (repo / "desk" / "Makefile").write_text(MAKEFILE, encoding="utf-8")
    (repo / "desk" / "version.txt").write_text("version one\n", encoding="utf-8")
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", "one")
    return repo


def _registry(
    tmp_path: pathlib.Path,
    repo: pathlib.Path,
    *,
    host_target_entry: JSONObject | None,
    enabled: bool = True,
    source_remote: str = REMOTE,
) -> tuple[pathlib.Path, str]:
    """Commit the project's row in the remote's render, and write a registry naming the remote.

    The second commit holds version two and ``scripts/fleet/fleet-projects.json``
    declaring the one project on lavender, as osrs-lab's render declares
    manual-desktop on loki; the registry holds no file for it.

    Args:
        tmp_path: The case's directory, under which lavender stages.
        repo: The remote's repository.
        host_target_entry: The project's ``host_target``, or None to leave
            the key out.
        enabled: Whether lavender is enabled.
        source_remote: The remote the row's source names.

    Returns:
        The registry directory, which ``--config`` names, and the remote's
        head, read by the test's own git.
    """
    project: JSONObject = {
        "worker_ram_gb": 1.1,
        "minimum_workers": 1,
        "expected_minutes": 5,
        "required_tags": [],
        "source": {"remote": source_remote, "path": "desk", "install": [], "companions": []},
    }
    if host_target_entry is not None:
        project["host_target"] = host_target_entry
    render = repo / rendered.RENDERED_PROJECTS
    render.parent.mkdir(parents=True)
    render.write_text(dump_json_str({"projects": {PROJECT: project}}), encoding="utf-8")
    (repo / "desk" / "version.txt").write_text("version two\n", encoding="utf-8")
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", "two")
    document = workspace_document()
    lavender = machine_document(enabled=enabled)
    machines_of(document)["lavender"] = lavender
    dispatch = lavender["dispatch"]
    assert isinstance(dispatch, dict)
    dispatch["stage_root"] = (tmp_path / "stage").as_posix()
    document["projects"] = {}
    document["rendered_remotes"] = [REMOTE]
    return write_registry(tmp_path / "registry", document), git(repo, "rev-parse", "HEAD")


def _fetched(loaded: _config.LoadedWorkspace) -> tuple[export.DefaultBranch, ProjectConfig]:
    """Fetch the remote's head as the verb does, and read the project's row there.

    Args:
        loaded: The case's workspace.

    Returns:
        The fetched branch and the row its render declares.
    """
    branch = export.prepare_default_branch(loaded.mirrors, remote=REMOTE)
    plan = spec_plans.rendered_plan(
        loaded.workspace, branch["mirror"], head=branch["head"], project=PROJECT
    )
    return branch, plan


def _entry(target: str) -> JSONObject:
    """A host target on lavender with three workers.

    Args:
        target: The make target.

    Returns:
        Its registry object.
    """
    return {"target": target, "node": "lavender", "workers": 3, "deadline_seconds": 60}


def _argv(registry: pathlib.Path) -> list[str]:
    """The command line every case runs.

    Args:
        registry: The registry directory.

    Returns:
        The flags.
    """
    return [
        _config.CONFIG_FLAG,
        str(registry),
        "--project",
        PROJECT,
        "--agent",
        AGENT,
        "--session",
        SESSION,
    ]


@pytest.fixture(name="hub")
def _hub(tmp_path: pathlib.Path) -> pathlib.Path:
    """Point the rendering remote at a real repository and carry ssh out here.

    Args:
        tmp_path: The case's directory.

    Returns:
        The repository.
    """
    repo = _remote(tmp_path)
    pin_clock(DEMO_NOW)
    _test_hooks.temp_root = FakeTempRoot(tmp_path / "scratch")
    _test_hooks.run = HubAndNode(repo, remote=REMOTE, reachable=True)
    return repo


def _kinds(registry: pathlib.Path) -> list[FeedKind]:
    """The feed's kinds for the case's run, in order.

    Args:
        registry: The registry directory, beside whose ``runs`` the feed is.

    Returns:
        Each event's kind.
    """
    feed = registry.parent / "runs" / "feed.jsonl"
    return [event["kind"] for event in records.read_feed(feed) if event["run_id"] == RUN_ID]


class TestARealRun:
    def test_a_passing_target_prints_its_lines_with_the_head_and_exits_zero(
        self,
        tmp_path: pathlib.Path,
        hub: pathlib.Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        registry, head = _registry(tmp_path, hub, host_target_entry=_entry("pass"))

        status = host_target_cli.main(_argv(registry))

        printed = capsys.readouterr().out.splitlines()
        assert status == 0
        # Standard error is merged; version two is the head's, not the first commit's.
        assert printed[:3] == [
            f"{head} built with 3 workers",
            f"{head} version two",
            f"{head} a warning",
        ]
        assert printed[3] == (
            f"host target pass of {PROJECT} at {head} on lavender, run {RUN_ID}: "
            "make pass exited 0; retire ended"
        )
        assert len(printed) == 4
        assert _kinds(registry) == [FeedKind.LEASED, FeedKind.STAGED, FeedKind.PASSED]

    def test_a_passing_run_gives_its_lease_back_and_retires_its_tree_keeping_the_transcript(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, _ = _registry(tmp_path, hub, host_target_entry=_entry("pass"))
        stage = (tmp_path / "stage").as_posix()
        runs = registry.parent / "runs"

        host_target_cli.main(_argv(registry))

        assert leases.read_leases(runs / "leases.json") == ()
        assert not pathlib.Path(names.run_enclosure(stage, RUN_ID)).exists()
        kept = pathlib.Path(names.retained_log_path(stage, RUN_ID)).read_text(encoding="utf-8")
        assert kept == "built with 3 workers\nversion two\na warning\n"
        states = [
            record["state"] for record in records.read_retires(runs / retire_owed.RETIRES_FILE)
        ]
        assert states == [RetireState.OWED, RetireState.RETIRED]

    def test_a_failing_target_exits_with_make_s_status_and_is_retired(
        self,
        tmp_path: pathlib.Path,
        hub: pathlib.Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        registry, head = _registry(tmp_path, hub, host_target_entry=_entry("fail"))

        status = host_target_cli.main(_argv(registry))

        printed = capsys.readouterr().out.splitlines()
        # The recipe's exit 3 ends make with its own status 2 and its error
        # line, as GNU make printed them for this Makefile on 2026-11-27.
        assert status == 2
        assert printed == [
            f"{head} about to fail",
            f"{head} make: *** [Makefile:7: fail] Error 3",
            f"host target fail of {PROJECT} at {head} on lavender, run {RUN_ID}: "
            "make fail exited 2; retire ended",
        ]
        assert _kinds(registry) == [FeedKind.LEASED, FeedKind.STAGED, FeedKind.FAILED]
        stage = (tmp_path / "stage").as_posix()
        assert not pathlib.Path(names.run_enclosure(stage, RUN_ID)).exists()

    def test_running_as_a_module_runs_the_target(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        """The half that goes missing without an ``if __name__`` block.

        The passing target, so the exit 0 is make's and never the boundary's
        refusal status 2.
        """
        registry, _ = _registry(tmp_path, hub, host_target_entry=_entry("pass"))
        saved_argv = sys.argv
        saved_module = sys.modules.pop("fleet.cli.host_target", None)
        sys.argv = ["host_target", *_argv(registry)]
        try:
            with pytest.raises(SystemExit) as raised:
                runpy.run_module("fleet.cli.host_target", run_name="__main__", alter_sys=False)
        finally:
            sys.argv = saved_argv
            if saved_module is not None:
                sys.modules["fleet.cli.host_target"] = saved_module

        assert raised.value.code == 0
        assert _kinds(registry) == [FeedKind.LEASED, FeedKind.STAGED, FeedKind.PASSED]

    def test_run_under_any_other_name_it_runs_nothing(self) -> None:
        """Only ``__main__`` starts it: under ``__a__``, a name sorting before
        it, the module's body runs and nothing else, so no command is run and
        no ``SystemExit`` comes from a parse of pytest's own argv."""
        nothing = FakeRun([])
        _test_hooks.run = nothing
        saved_module = sys.modules.pop("fleet.cli.host_target", None)
        try:
            runpy.run_module("fleet.cli.host_target", run_name="__a__", alter_sys=False)
        finally:
            if saved_module is not None:
                sys.modules["fleet.cli.host_target"] = saved_module

        assert nothing.calls == []


def _with_deadline(plan: ProjectConfig, seconds: int) -> ProjectConfig:
    """The project's row with its host target stopped after ``seconds``.

    The decoder refuses a deadline under a minute, which guards a deadline
    written in minutes; a case that waits out a real deadline would then
    take a minute, so it shortens the declared one after decoding and runs
    everything else exactly as read.

    Args:
        plan: The row the head's render declares.
        seconds: The deadline the case runs under.

    Returns:
        The same row, its host target given that deadline.
    """
    assert plan["host_target"] == HostTarget(
        target="slow", node="lavender", workers=3, deadline_seconds=60
    )
    short = HostTarget(target="slow", node="lavender", workers=3, deadline_seconds=seconds)
    return {**plan, "host_target": short}


class TestTheDeadline:
    def test_a_target_outliving_its_deadline_is_stopped_with_timeout_s_status(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        """The verb's run, lease, commit staging, run and retire, on a real staged tree."""
        registry, head = _registry(tmp_path, hub, host_target_entry=_entry("slow"))
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(registry)})
        branch, plan = _fetched(loaded)
        printed: list[str] = []

        began = time.monotonic()
        status = host_target_cli.run_plan(
            loaded,
            project=PROJECT,
            plan=_with_deadline(plan, 1),
            branch=branch,
            remote=REMOTE,
            agent=AGENT,
            session_id=SESSION,
            emit=printed.append,
        )
        took = time.monotonic() - began

        # GNU timeout's 124 for a command it stopped with TERM. Its TERM
        # reaches make and the recipe's sleep together, so make's report
        # races its own reap, so it prints one of its measured whole reports
        # (tests/_make_interrupted.py); ``finished`` never ran. The failing
        # target's case pins the verbatim pass-through.
        assert status == 124
        assert printed[0] == f"{head} started"
        assert printed[-1] == (
            f"host target slow of {PROJECT} at {head} on lavender, run {RUN_ID}: "
            "stopped at its deadline of 1 s (timeout exited 124); retire ended"
        )
        assert tuple(printed[1:-1]) in make_interrupted(head)
        assert took < host_target.KILL_AFTER_SECONDS
        assert _kinds(registry) == [FeedKind.LEASED, FeedKind.STAGED, FeedKind.FAILED]
        stage = (tmp_path / "stage").as_posix()
        assert not pathlib.Path(names.run_enclosure(stage, RUN_ID)).exists()

    def test_the_transport_waits_out_the_deadline_the_kill_and_its_own_bound(self) -> None:
        nodes = FakeRun([ok(""), ok(f"{host_target.STATUS_WORD} 0\n")])
        _test_hooks.run = nodes
        declared = HostTarget(target="pass", node="lavender", workers=1, deadline_seconds=60)

        host_target.run_on_node(
            node(), run_id=RUN_ID, target="/stage/run", path="desk", host_target=declared
        )

        # The script's send, then its run: 60 s of deadline, timeout's 30 s
        # kill and ssh's own 120 s bound, worked by hand.
        assert len(nodes.calls) == 2
        assert nodes.timeouts[1] == 210

    def test_a_target_that_outlives_term_is_described_by_kill_s_status(self) -> None:
        declared = HostTarget(target="slow", node="lavender", workers=1, deadline_seconds=60)
        ran = host_target.HostTargetRun(lines=(), status=137)

        assert host_target.describe(ran, declared) == (
            "stopped at its deadline of 60 s (timeout exited 137)"
        )


class TestAFailureAfterTheLease:
    def test_an_unreachable_node_gives_the_lease_back_and_leaves_the_retire_owed(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, _ = _registry(tmp_path, hub, host_target_entry=_entry("pass"))
        runs = registry.parent / "runs"
        _test_hooks.run = HubAndNode(hub, remote=REMOTE, reachable=False)

        with pytest.raises(AppError) as raised:
            host_target_cli.main(_argv(registry))

        assert raised.value.code is FleetErrorCode.NODE_UNREACHABLE
        assert leases.read_leases(runs / "leases.json") == ()
        assert _kinds(registry) == [FeedKind.LEASED, FeedKind.REFUSED]
        assert retire_owed.owed_on(runs / retire_owed.RETIRES_FILE, alias="lavender") == (RUN_ID,)

    def test_a_lease_another_run_holds_refuses_before_anything_is_staged(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, _ = _registry(tmp_path, hub, host_target_entry=_entry("pass"))
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(registry)})
        _, plan = _fetched(loaded)
        leases.acquire(
            loaded.leases,
            run_lease.open_lease(
                node="lavender",
                project=PROJECT,
                run_id="games-desk-lavender-1756999000",
                agent="opus-other-1127",
                session_id="11111111-aaaa-4aaa-8aaa-111111111111",
                plan=plan,
                window_seconds=run_lease.check_window(plan),
                node_local=(),
                now_unix=DEMO_NOW - 60,
            ),
            now_unix=DEMO_NOW - 60,
        )
        _test_hooks.run = HubAndNode(hub, remote=REMOTE, reachable=False)

        with pytest.raises(AppError) as raised:
            host_target_cli.main(_argv(registry))

        assert raised.value.code is FleetErrorCode.LEASE_HELD
        assert not (tmp_path / "stage").exists()


def _refused(
    tmp_path: pathlib.Path, hub: pathlib.Path, argv: list[str]
) -> AppError[FleetErrorCode]:
    """Run the verb with the node unreachable, and answer its refusal.

    A refusal from before the lease contacts no node, so the unreachable
    node, which would refuse ``NODE_UNREACHABLE``, is never asked, and
    nothing is staged.

    Args:
        tmp_path: The case's directory.
        hub: The remote's repository.
        argv: The command line.

    Returns:
        The refusal.
    """
    _test_hooks.run = HubAndNode(hub, remote=REMOTE, reachable=False)
    with pytest.raises(AppError) as raised:
        host_target_cli.main(argv)
    assert not (tmp_path / "stage").exists()
    return raised.value


class TestARefusalBeforeAnythingRuns:
    def test_a_project_of_no_rendering_repository_is_refused_before_any_fetch(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, _ = _registry(tmp_path, hub, host_target_entry=_entry("pass"))
        nothing = FakeRun([])
        _test_hooks.run = nothing
        argv = [*_argv(registry)[:2], "--project", "desks/desk", *_argv(registry)[4:]]

        with pytest.raises(AppError) as raised:
            host_target_cli.main(argv)

        assert raised.value.code is FleetErrorCode.WORKSPACE_PROJECT_UNKNOWN
        assert raised.value.message == (
            f"desks/desk is of no repository rendered_remotes names ({REMOTE}), "
            "so no render declares it"
        )
        assert nothing.calls == []

    def test_a_project_the_head_does_not_render_is_refused_by_name(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, head = _registry(tmp_path, hub, host_target_entry=_entry("pass"))
        argv = [*_argv(registry)[:2], "--project", "games/chair", *_argv(registry)[4:]]

        refused = _refused(tmp_path, hub, argv)

        assert refused.code is FleetErrorCode.WORKSPACE_PROJECT_UNKNOWN
        assert refused.message == (
            f"{rendered.RENDERED_PROJECTS} at {head[:12]} renders no project 'games/chair'"
        )

    def test_a_render_holding_no_object_of_projects_is_refused_naming_the_commit(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, _ = _registry(tmp_path, hub, host_target_entry=_entry("pass"))
        (hub / rendered.RENDERED_PROJECTS).write_text('{"projects": []}', encoding="utf-8")
        git(hub, "commit", "--quiet", "--all", "-m", "three")
        head = git(hub, "rev-parse", "HEAD")

        refused = _refused(tmp_path, hub, _argv(registry))

        assert refused.code is FleetErrorCode.PROJECT_SPEC_INVALID
        assert refused.message.startswith(
            f"{rendered.RENDERED_PROJECTS} at {head[:12]} is not an object of projects "
            "under 'projects': "
        )

    def test_a_project_declaring_no_host_target_is_refused_by_name(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, _ = _registry(tmp_path, hub, host_target_entry=None)

        refused = _refused(tmp_path, hub, _argv(registry))

        assert refused.code is FleetErrorCode.HOST_TARGET_UNDECLARED
        assert f"project {PROJECT!r} declares no host_target" in refused.message

    def test_a_node_the_registry_holds_disabled_is_asked_nothing(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, _ = _registry(tmp_path, hub, host_target_entry=_entry("pass"), enabled=False)

        refused = _refused(tmp_path, hub, _argv(registry))

        assert refused.code is FleetErrorCode.NODE_DISABLED
        assert refused.message.startswith("lavender is declared disabled")

    def test_a_node_the_registry_does_not_hold_refuses_the_row_by_name(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        registry, _ = _registry(tmp_path, hub, host_target_entry={**_entry("pass"), "node": "loki"})

        refused = _refused(tmp_path, hub, _argv(registry))

        assert refused.code is FleetErrorCode.PROJECT_SPEC_INVALID
        assert "runs its host target on node 'loki'" in refused.message

    def test_a_row_sourced_from_another_remote_is_refused_naming_both(
        self, tmp_path: pathlib.Path, hub: pathlib.Path
    ) -> None:
        elsewhere = "https://github.com/example/elsewhere.git"
        registry, head = _registry(
            tmp_path, hub, host_target_entry=_entry("pass"), source_remote=elsewhere
        )

        refused = _refused(tmp_path, hub, _argv(registry))

        assert refused.code is FleetErrorCode.PROJECT_SPEC_INVALID
        assert refused.message == (
            f"{PROJECT} at {head[:12]} of {REMOTE} declares its source at {elsewhere}, "
            "so its commit is not the one fetched"
        )


class TestTheNodeAnswer:
    def test_an_answer_without_its_status_line_is_refused_naming_the_line(self) -> None:
        with pytest.raises(AppError) as raised:
            host_target.read_run("lavender", "built\nKilled\n")

        assert raised.value.code is FleetErrorCode.DISPATCH_FAILED
        assert "the last line was 'Killed'" in raised.value.message

    def test_an_empty_answer_is_refused(self) -> None:
        with pytest.raises(AppError, match="the last line was ''"):
            host_target.read_run("lavender", "")

    def test_the_status_line_is_read_off_and_the_rest_kept(self) -> None:
        ran = host_target.read_run("lavender", f"one\ntwo\n{host_target.STATUS_WORD} 0\n")

        assert ran == host_target.HostTargetRun(lines=("one", "two"), status=0)
