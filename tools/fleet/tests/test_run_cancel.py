"""The two commands that start and stop a run, end to end.

THE TEST THAT MATTERS MOST is
:meth:`TestRun.test_a_second_dispatch_into_one_project_is_refused_before_anything_is_copied`.
It is the 2026-09-04 incident as a regression: two dispatches into one
project's environment, where the second must be turned away BEFORE it stages,
because staging into a tree another run holds is the corruption itself.

Only the ssh boundary is faked; the records are real files on a real path, so
the ledger, feed and lease interactions are the ones production performs.
"""

from __future__ import annotations

import pathlib
import runpy
import sys

import pytest
from platform_core.errors import AppError, FleetErrorCode

from fleet.cli import _config, cancel, run
from fleet.contracts.feed import FeedKind
from fleet.contracts.ledger import LedgerOutcome, decode_ledger_entry
from fleet.contracts.project import ProjectConfig
from fleet.core import (
    _test_hooks,
    dialect,
    dispatch,
    leases,
    names,
    records,
    retire,
    retire_script,
    run_lease,
    staging,
)
from tests.conftest import (
    CALM,
    DEMO_NOW,
    DEMO_PROJECT,
    DEMO_RUN_ID,
    PROBE_OK,
    FakeClock,
    FakeRun,
    dispatch_replies,
    failed,
    ok,
    prebuilt_archive,
    retire_replies,
)


def _plan() -> ProjectConfig:
    """The demo project's declaration.

    Returns:
        The project.
    """
    return ProjectConfig(
        worker_ram_gb=1.1,
        minimum_workers=2,
        expected_minutes=5,
        exclusive_resources=(),
        external_paths=(),
        required_tags=(),
        source=None,
        node=None,
        loopback_only=False,
        shared_venv=False,
        worker_cores=1,
        worker_cores_measurement=None,
        release_artifact=None,
        mutation=None,
        host_target=None,
        reads_host=False,
        probe_target=None,
        docker_stages=(),
        nix_check_environment=None,
    )


class TestRunIdentity:
    def test_a_run_id_names_its_project_node_and_time(self) -> None:
        minted = run_lease.run_id_for(DEMO_PROJECT, node="lavender", started_unix=DEMO_NOW)
        assert minted == DEMO_RUN_ID

    def test_two_nodes_starting_one_project_in_one_second_get_two_ids(self) -> None:
        # Board task 97c2adad: lavender and serendipity both minted
        # MCPs-mcp-shared-1790638395, and the shared ledger kept one row.
        lavender = run_lease.run_id_for(DEMO_PROJECT, node="lavender", started_unix=DEMO_NOW)
        serendipity = run_lease.run_id_for(DEMO_PROJECT, node="serendipity", started_unix=DEMO_NOW)
        assert lavender == "libs-demo-lavender-1757000000"
        assert serendipity == "libs-demo-serendipity-1757000000"

    def test_the_lease_is_sized_at_twice_the_estimate(self) -> None:
        lease = run_lease.open_lease(
            node="lavender",
            project=DEMO_PROJECT,
            run_id=DEMO_RUN_ID,
            agent="opus-fleet-0904",
            session_id="s",
            plan=_plan(),
            window_seconds=run_lease.check_window(_plan()),
            node_local=(),
            now_unix=DEMO_NOW,
        )

        assert lease["expires_unix"] - lease["acquired_unix"] == 600


class TestRun:
    def test_the_archive_is_built_outside_the_repository(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """An archive is scratch, and one left inside the tree being staged is
        carried by the next dispatch: measured 2026-09-04, a 20.7 MB archive
        beside fleet.json made the following dispatch 42.5 MB. Excluding the
        directory it sat in was the second wrong answer -- it hid 294 committed
        run documents that tools/hpc3's suite reads."""
        # The archive is placed where the workspace says archives go. tar is
        # faked, so if run.py used any OTHER directory the dispatch would fail
        # reading its own archive back -- which is what makes exit 0 here an
        # assertion about the path and not merely about the file existing.
        payload = prebuilt_archive(config_path, repo)
        _test_hooks.run = FakeRun(dispatch_replies(staging.digest(payload), config_path))
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})

        code = run.main(
            [
                _config.CONFIG_FLAG,
                str(config_path),
                run.PROJECT_FLAG,
                DEMO_PROJECT,
                run.AGENT_FLAG,
                "opus-fleet-0904",
                run.SESSION_FLAG,
                "s",
                run.ROOT_FLAG,
                str(repo),
            ]
        )

        assert code == 0
        # Read back from there, then removed once the node had verified and
        # unpacked it: one left per run filled the hub's temp directory (MCPs
        # board task bfca20e6).
        assert not (loaded.archives / f"{DEMO_RUN_ID}-lavender.tgz").exists()
        # The invariant that matters: not inside the tree being staged, so it
        # cannot be picked up by the next dispatch of it.
        assert repo not in loaded.archives.parents
        assert not (loaded.directory / f"{DEMO_RUN_ID}-lavender.tgz").exists()

    def test_a_dispatch_leases_stages_launches_and_records(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
        payload = prebuilt_archive(config_path, repo)
        _test_hooks.run = FakeRun(dispatch_replies(staging.digest(payload), config_path))

        code = run.main(
            [
                _config.CONFIG_FLAG,
                str(config_path),
                run.PROJECT_FLAG,
                DEMO_PROJECT,
                run.AGENT_FLAG,
                "opus-fleet-0904",
                run.SESSION_FLAG,
                "acc774c0-3bc3-4cce-9dda-c7a12fb99519",
                run.ROOT_FLAG,
                str(repo),
            ]
        )

        assert code == 0
        rows = records.read_ledger(loaded.ledger)
        assert [row["outcome"] for row in rows] == ["running"]
        assert rows[0]["run_id"] == DEMO_RUN_ID
        assert rows[0]["agent"] == "opus-fleet-0904"
        assert [event["kind"] for event in records.read_feed(loaded.feed)] == [
            "leased",
            "staged",
            "started",
        ]
        held = leases.find_by_run(loaded.leases, run_id=DEMO_RUN_ID, now_unix=DEMO_NOW)
        assert held == {
            "node": "lavender",
            "project": DEMO_PROJECT,
            "run_id": DEMO_RUN_ID,
            "agent": "opus-fleet-0904",
            "session_id": "acc774c0-3bc3-4cce-9dda-c7a12fb99519",
            "acquired_unix": DEMO_NOW,
            "expires_unix": DEMO_NOW + 600,
            "resources": (),
        }

    def test_a_second_dispatch_into_one_project_is_refused_before_anything_is_copied(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """THE 2026-09-04 INCIDENT, AS A REGRESSION TEST.

        Two sessions in one project's environment: the second's `poetry sync`
        deleted the first's interpreter mid-run. Here the second dispatch is
        refused at the lease, BEFORE it stages -- because staging into a tree
        another run holds is the corruption, not a step towards it.
        """
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
        payload = prebuilt_archive(config_path, repo)
        _test_hooks.run = FakeRun(dispatch_replies(staging.digest(payload), config_path))
        argv = [
            _config.CONFIG_FLAG,
            str(config_path),
            run.PROJECT_FLAG,
            DEMO_PROJECT,
            run.AGENT_FLAG,
            "opus-fleet-0904",
            run.SESSION_FLAG,
            "acc774c0-3bc3-4cce-9dda-c7a12fb99519",
            run.ROOT_FLAG,
            str(repo),
        ]
        run.main(argv)

        # A fresh runner that would ANSWER a probe but has nothing scripted
        # for a stage: reaching one is the failure this test is about.
        _test_hooks.run = FakeRun([ok(""), ok(PROBE_OK)])
        with pytest.raises(AppError) as excinfo:
            run.main(argv)

        assert excinfo.value.code is FleetErrorCode.LEASE_HELD
        assert "opus-fleet-0904" in excinfo.value.message
        assert len(records.read_ledger(loaded.ledger)) == 1

    def test_a_node_that_refuses_stops_the_dispatch(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        _test_hooks.run = FakeRun(
            [ok(""), ok(f"free_ram_gb=4.5\nfree_disk_gb=860.0\nreserved_cores=0\n{CALM}")]
        )

        with pytest.raises(AppError) as excinfo:
            run.main(
                [
                    _config.CONFIG_FLAG,
                    str(config_path),
                    run.PROJECT_FLAG,
                    DEMO_PROJECT,
                    run.AGENT_FLAG,
                    "opus-fleet-0904",
                    run.SESSION_FLAG,
                    "s",
                    run.ROOT_FLAG,
                    str(repo),
                ]
            )

        assert excinfo.value.code is FleetErrorCode.NODE_MEMORY_EXHAUSTED

    def test_a_named_node_is_used_directly(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
        payload = prebuilt_archive(config_path, repo)
        _test_hooks.run = FakeRun(dispatch_replies(staging.digest(payload), config_path))

        assert (
            run.main(
                [
                    _config.CONFIG_FLAG,
                    str(config_path),
                    run.PROJECT_FLAG,
                    DEMO_PROJECT,
                    run.NODE_FLAG,
                    "lavender",
                    run.AGENT_FLAG,
                    "opus-fleet-0904",
                    run.SESSION_FLAG,
                    "s",
                    run.ROOT_FLAG,
                    str(repo),
                ]
            )
            == 0
        )
        assert len(records.read_ledger(loaded.ledger)) == 1

    def test_the_agent_flag_is_required(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """A default label would be one label shared by every session."""
        with pytest.raises(ValueError, match="--agent"):
            run.main(
                [
                    _config.CONFIG_FLAG,
                    str(config_path),
                    run.PROJECT_FLAG,
                    DEMO_PROJECT,
                    run.ROOT_FLAG,
                    str(repo),
                ]
            )


class TestCancel:
    def _dispatch(self, config_path: pathlib.Path, repo: pathlib.Path) -> None:
        """Start one run so there is something to cancel.

        Args:
            config_path: The workspace document.
            repo: The monorepo root.
        """
        payload = prebuilt_archive(config_path, repo)
        _test_hooks.run = FakeRun(dispatch_replies(staging.digest(payload), config_path))
        run.main(
            [
                _config.CONFIG_FLAG,
                str(config_path),
                run.PROJECT_FLAG,
                DEMO_PROJECT,
                run.AGENT_FLAG,
                "opus-fleet-0904",
                run.SESSION_FLAG,
                "s",
                run.ROOT_FLAG,
                str(repo),
            ]
        )

    def test_it_closes_the_row_emits_and_releases_the_lease(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
        self._dispatch(config_path, repo)
        runner = FakeRun([ok(""), ok("stopped"), *retire_replies()])
        _test_hooks.run = runner

        assert (
            cancel.main([_config.CONFIG_FLAG, str(config_path), cancel.RUN_FLAG, DEMO_RUN_ID]) == 0
        )

        node = loaded.workspace["nodes"][records.read_ledger(loaded.ledger)[0]["node"]]
        assert runner.stdin[0] == dialect.stop_script(DEMO_RUN_ID).encode("utf-8")
        stage_root = node["stage_root"]
        retire_body = retire_script.retire_script(
            stage_root=stage_root,
            run_id=DEMO_RUN_ID,
            retained=names.retained_log_path(stage_root, DEMO_RUN_ID),
            scripts=tuple(
                dialect.script_path(stage_root, stem)
                for stem in names.root_script_stems(DEMO_RUN_ID)
            ),
            isolated=retire.runs_isolated(node),
        )
        assert runner.stdin[2] == retire_body.encode("utf-8")
        rows = records.read_ledger(loaded.ledger)
        assert [row["outcome"] for row in rows] == ["running", "cancelled"]
        assert rows[-1]["detail"] == "cancelled by fleet-cancel; was dispatched by opus-fleet-0904"
        assert records.read_feed(loaded.feed)[-1]["kind"] == "cancelled"
        assert leases.find_by_run(loaded.leases, run_id=DEMO_RUN_ID, now_unix=DEMO_NOW) is None

    def test_an_unknown_run_is_refused(self, config_path: pathlib.Path) -> None:
        with pytest.raises(AppError) as excinfo:
            cancel.main([_config.CONFIG_FLAG, str(config_path), cancel.RUN_FLAG, "nope"])

        assert excinfo.value.code is FleetErrorCode.RUN_UNKNOWN

    def test_a_finished_run_cannot_be_cancelled_twice(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """The LAST row wins, because a closing row supersedes its running one."""
        self._dispatch(config_path, repo)
        _test_hooks.run = FakeRun([ok(""), ok("stopped"), *retire_replies()])
        cancel.main([_config.CONFIG_FLAG, str(config_path), cancel.RUN_FLAG, DEMO_RUN_ID])

        with pytest.raises(AppError) as excinfo:
            cancel.main([_config.CONFIG_FLAG, str(config_path), cancel.RUN_FLAG, DEMO_RUN_ID])

        assert excinfo.value.code is FleetErrorCode.RUN_UNKNOWN
        assert "already ended" in excinfo.value.message

    def test_a_wedged_run_whose_lease_lapsed_is_still_cancellable(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """THE CASE THE ONLY KILL TOOL MUST NOT REFUSE.

        A run whose lease expired while it was still going IS the wedge, and
        refusing to stop it because the lease is gone would leave nothing able
        to.
        """
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
        self._dispatch(config_path, repo)
        later = FakeClock(DEMO_NOW + 100_000)
        _test_hooks.now = later
        _test_hooks.run = FakeRun([ok(""), ok("stopped"), *retire_replies()])

        assert (
            cancel.main([_config.CONFIG_FLAG, str(config_path), cancel.RUN_FLAG, DEMO_RUN_ID]) == 0
        )
        assert records.read_ledger(loaded.ledger)[-1]["outcome"] == "cancelled"


class TestFinish:
    def test_it_records_emits_and_releases(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
        lease = run_lease.open_lease(
            node="lavender",
            project=DEMO_PROJECT,
            run_id=DEMO_RUN_ID,
            agent="opus-fleet-0904",
            session_id="s",
            plan=_plan(),
            window_seconds=run_lease.check_window(_plan()),
            node_local=(),
            now_unix=DEMO_NOW,
        )
        leases.acquire(loaded.leases, lease, now_unix=DEMO_NOW)
        row = dispatch.started_row(lease=lease, host="lavender", workers=6, detail="")
        records.append_ledger(loaded.ledger, row)

        closing = dispatch.finish(
            loaded.leases,
            loaded.ledger,
            loaded.feed,
            row=row,
            outcome=LedgerOutcome.PASSED,
            exit_code=0,
            detail="156 passed",
        )

        assert closing["outcome"] is LedgerOutcome.PASSED
        assert closing["exit_code"] == 0
        assert records.read_feed(loaded.feed)[-1]["kind"] is FeedKind.PASSED
        assert leases.find_by_run(loaded.leases, run_id=DEMO_RUN_ID, now_unix=DEMO_NOW) is None
        assert [row["outcome"] for row in records.read_ledger(loaded.ledger)] == [
            LedgerOutcome.RUNNING,
            LedgerOutcome.PASSED,
        ]

    def test_a_closing_row_keeps_the_identity_of_its_running_one(self) -> None:
        row = decode_ledger_entry(
            {
                "run_id": DEMO_RUN_ID,
                "node": "lavender",
                "host": "lavender",
                "project": DEMO_PROJECT,
                "agent": "opus-fleet-0904",
                "session_id": "s",
                "started_unix": DEMO_NOW,
                "ended_unix": DEMO_NOW,
                "outcome": "running",
                "exit_code": -1,
                "workers": 6,
                "detail": "",
            }
        )

        closing = dispatch.closed_row(
            row,
            outcome=LedgerOutcome.FAILED,
            exit_code=2,
            ended_unix=DEMO_NOW + 60,
            detail="make check failed",
        )

        assert closing["run_id"] == row["run_id"]
        assert closing["started_unix"] == row["started_unix"]
        assert closing["workers"] == row["workers"]
        assert closing["ended_unix"] == DEMO_NOW + 60


class TestInvocationForms:
    def test_run_entrypoint_exits_zero(self, config_path: pathlib.Path, repo: pathlib.Path) -> None:
        payload = prebuilt_archive(config_path, repo)
        _test_hooks.run = FakeRun(dispatch_replies(staging.digest(payload), config_path))
        saved = sys.argv
        sys.argv = [
            "fleet-run",
            _config.CONFIG_FLAG,
            str(config_path),
            run.PROJECT_FLAG,
            DEMO_PROJECT,
            run.AGENT_FLAG,
            "opus-fleet-0904",
            run.SESSION_FLAG,
            "s",
            run.ROOT_FLAG,
            str(repo),
        ]
        try:
            with pytest.raises(SystemExit) as excinfo:
                run.entrypoint()
        finally:
            sys.argv = saved

        assert excinfo.value.code == 0

    def test_cancel_entrypoint_exits_zero(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        TestCancel()._dispatch(config_path, repo)
        _test_hooks.run = FakeRun([ok(""), ok("stopped"), *retire_replies()])
        saved = sys.argv
        sys.argv = [
            "fleet-cancel",
            _config.CONFIG_FLAG,
            str(config_path),
            cancel.RUN_FLAG,
            DEMO_RUN_ID,
        ]
        try:
            with pytest.raises(SystemExit) as excinfo:
                cancel.entrypoint()
        finally:
            sys.argv = saved

        assert excinfo.value.code == 0

    def test_an_unreachable_node_fails_the_dispatch(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        _test_hooks.run = FakeRun([failed(255, "timed out")])

        with pytest.raises(AppError) as excinfo:
            run.main(
                [
                    _config.CONFIG_FLAG,
                    str(config_path),
                    run.PROJECT_FLAG,
                    DEMO_PROJECT,
                    run.AGENT_FLAG,
                    "opus-fleet-0904",
                    run.SESSION_FLAG,
                    "s",
                    run.ROOT_FLAG,
                    str(repo),
                ]
            )

        assert excinfo.value.code is FleetErrorCode.NODE_UNREACHABLE

    def test_running_run_as_a_module_actually_dispatches(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """The half that silently goes missing without an `if __name__` block.

        A module under `cli/` that defines `entrypoint` and carries no such
        block imports, runs nothing and exits 0 -- which for this command
        reads as a successful dispatch that never happened.
        """
        payload = prebuilt_archive(config_path, repo)
        _test_hooks.run = FakeRun(dispatch_replies(staging.digest(payload), config_path))
        saved_argv = sys.argv
        saved_module = sys.modules.pop("fleet.cli.run", None)
        sys.argv = [
            "x",
            _config.CONFIG_FLAG,
            str(config_path),
            run.PROJECT_FLAG,
            DEMO_PROJECT,
            run.AGENT_FLAG,
            "opus-fleet-0904",
            run.SESSION_FLAG,
            "s",
            run.ROOT_FLAG,
            str(repo),
        ]
        try:
            with pytest.raises(SystemExit) as raised:
                runpy.run_module("fleet.cli.run", run_name="__main__", alter_sys=False)
        finally:
            sys.argv = saved_argv
            if saved_module is not None:
                sys.modules["fleet.cli.run"] = saved_module

        assert raised.value.code == 0

    def test_running_cancel_as_a_module_actually_cancels(
        self, config_path: pathlib.Path, repo: pathlib.Path
    ) -> None:
        """Same hazard, worse consequence: a cancellation that never happened
        leaves a suite running that somebody believes they stopped."""
        loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
        TestCancel()._dispatch(config_path, repo)
        _test_hooks.run = FakeRun([ok(""), ok("stopped"), *retire_replies()])
        saved_argv = sys.argv
        saved_module = sys.modules.pop("fleet.cli.cancel", None)
        sys.argv = ["x", _config.CONFIG_FLAG, str(config_path), cancel.RUN_FLAG, DEMO_RUN_ID]
        try:
            with pytest.raises(SystemExit) as raised:
                runpy.run_module("fleet.cli.cancel", run_name="__main__", alter_sys=False)
        finally:
            sys.argv = saved_argv
            if saved_module is not None:
                sys.modules["fleet.cli.cancel"] = saved_module

        assert raised.value.code == 0
        assert records.read_ledger(loaded.ledger)[-1]["outcome"] == "cancelled"
