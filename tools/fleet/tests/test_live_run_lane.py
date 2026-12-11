"""Bounded FIFO-1 live-run lane on loki osrs-manual-desktop-1 (board task 7cd68d35).

Covers :mod:`fleet.contracts.live_run`, :mod:`fleet.core.live_run_scripts`,
:mod:`fleet.core.live_run_execute`, :mod:`fleet.cli.node_live_run`, and
``registry/machines/loki.json``'s ``live_run_desktop`` declaration.
"""

from __future__ import annotations

import pathlib
import threading
from collections.abc import Sequence
from concurrent.futures import Executor, ThreadPoolExecutor

import pytest
from platform_core.errors import AppError
from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    dump_json_str,
    load_json_str,
    require_dict,
)
from platform_core.mcp_client import McpHttpResponse

from fleet.cli import _config
from fleet.cli.node_live_run import LiveRunWorker, drain_live_runs, run_one_live_run
from fleet.cli.node_roll import RollGuard
from fleet.contracts.dispatch import (
    ClosingStatus,
    DispatchCommand,
    DispatchLane,
    encode_job_line,
)
from fleet.contracts.live_run import (
    LiveRunDesktopConfig,
    LiveRunRequest,
    decode_live_run_desktop,
    decode_live_run_request,
    encode_live_run_desktop,
)
from fleet.contracts.node import decode_node_config, encode_node_config
from fleet.contracts.workspace import FleetWorkspace
from fleet.core import _test_hooks
from fleet.core._test_hooks import CommandResult
from fleet.core.live_run_execute import execute_live_run
from fleet.core.live_run_scripts import (
    TEARDOWN_OK_MARKER,
    parse_live_run_summary,
    render_live_run_script,
    render_teardown_script,
)
from fleet.core.queue_transport import answering
from tests._contract_fixtures import node
from tests._queue_fakes import (
    DEFAULT_SHA,
    QUEUE_CREDENTIALS,
    RUNNER_IDENTITY,
    FakeQueue,
    Unanswered,
    claimed_job,
    queue_job,
    wire_spec,
)
from tests._registry import shipped_workspace
from tests._specs import spec_of
from tests._thread_fakes import in_order_executor
from tests.conftest import FakeRun, failed, ok

LOKI_DESKTOP = LiveRunDesktopConfig(
    container="osrs-manual-desktop-1",
    host_home="/home/corvis/osrs-desktop/home",
    desktop_home="/home/lab",
    tree_dir="/home/corvis/osrs-desktop/home/osrs-lab-fleet-live-run",
    desktop_user="lab",
    pulse_server="unix:/state/pulse-native",
)

WIRE_REQUEST: JSONObject = {
    "desktop": "osrs-manual-desktop-1",
    "runFile": "smithing-15",
    "character": "aeroplane009",
    "objective": "PROGRESSION",
    "standSeconds": 300,
    "record": "controller",
    "profile": [
        "runelite.gpuplugin=true",
        "osrslabtutorial.fetch=reach:PRAYER:9",
    ],
    "world": 301,
    "runs": 1,
}

REQUEST = LiveRunRequest(
    desktop="osrs-manual-desktop-1",
    run_file="smithing-15",
    character="aeroplane009",
    objective="PROGRESSION",
    stand_seconds=300,
    record="controller",
    profile=("runelite.gpuplugin=true", "osrslabtutorial.fetch=reach:PRAYER:9"),
    world=301,
    runs=1,
)

JOB_1 = "11111111-2222-4333-8444-555555555551"
JOB_2 = "11111111-2222-4333-8444-555555555552"
EMPTY = dump_json_str({"claimed": None})


#: The live run's project as osrs-lab renders it from ``quick-run/fleet.json``
#: (MCPs board task bdb69009): the job carries it, and no registry row exists.
QUICK_RUN: JSONObject = {
    "worker_ram_gb": 1.5,
    "minimum_workers": 4,
    "expected_minutes": 25,
    "required_tags": ["linux"],
    "source": {
        "remote": "https://github.com/wagner-austin/osrs-lab.git",
        "path": "quick-run",
        "install": [],
        "companions": [],
    },
}


def _loaded(tmp_path: pathlib.Path) -> _config.LoadedWorkspace:
    """Shipped hardware with loki's desktop, registering no project."""
    loki = node(host="loki", gpu=None, models=None)
    loki["live_run_desktop"] = LOKI_DESKTOP
    workspace: FleetWorkspace = {
        **shipped_workspace(),
        "mirrors": str(tmp_path / "mirrors"),
        "nodes": {"loki": loki},
        "projects": {},
    }
    return _config.LoadedWorkspace(workspace, tmp_path / "registry", tmp_path)


def _live_run_wire(
    job_id: str,
    status: str,
    *,
    sha: str | None = DEFAULT_SHA,
    project: JSONObject | None = QUICK_RUN,
) -> JSONObject:
    """A live-run job's wire row, carrying ``project`` as its spec unless None."""
    return queue_job(
        id=job_id,
        command="live-run",
        project="osrs-lab/quick-run",
        status=status,
        requestedNode="loki",
        sha=sha,
        liveRunRequest=WIRE_REQUEST,
        projectSpec=None if project is None else wire_spec(spec_of(project)),
    )


class _ArchiveRun:
    """Wrap :class:`FakeRun` so successful ``git archive -o <path>`` writes tar bytes."""

    def __init__(self, responses: Sequence[CommandResult]) -> None:
        self._inner = FakeRun(list(responses))
        self.calls: list[tuple[tuple[str, ...], bytes | None]] = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: int,
        stdin_bytes: bytes | None = None,
        unset_env: Sequence[str] = (),
        set_env: Sequence[tuple[str, str]] = (),
    ) -> CommandResult:
        self.calls.append((tuple(argv), stdin_bytes))
        result = self._inner(
            argv,
            timeout_seconds=timeout_seconds,
            stdin_bytes=stdin_bytes,
            unset_env=unset_env,
            set_env=set_env,
        )
        if result["returncode"] == 0 and "archive" in argv and "-o" in argv:
            dest = pathlib.Path(argv[argv.index("-o") + 1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"tar")
        return result


def _threaded_executor(*, workers: int, name: str) -> Executor:
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)


def test_loki_registry_declares_live_run_desktop_and_round_trips() -> None:
    loki_path = pathlib.Path(__file__).resolve().parents[1] / "registry" / "machines" / "loki.json"
    raw = load_json_str(loki_path.read_text(encoding="utf-8"))
    raw_obj = require_dict({"root": raw}, "root")
    dispatch_raw = require_dict(raw_obj, "dispatch")
    decoded = decode_node_config(dispatch_raw, host="loki", enabled=True)
    assert decoded["live_run_desktop"] == LOKI_DESKTOP
    encoded = encode_node_config(decoded)
    assert encoded["live_run_desktop"] == encode_live_run_desktop(LOKI_DESKTOP)

    assert decode_live_run_desktop(None) is None
    with pytest.raises(JSONTypeError, match="null or a JSON object"):
        decode_live_run_desktop("bad")
    with pytest.raises(JSONTypeError, match="shell-safe absolute path"):
        decode_live_run_desktop({**encode_live_run_desktop(LOKI_DESKTOP), "host_home": "rel/path"})
    with pytest.raises(JSONTypeError, match="must live inside host_home"):
        decode_live_run_desktop(
            {**encode_live_run_desktop(LOKI_DESKTOP), "tree_dir": "/tmp/outside"}
        )
    with pytest.raises(JSONTypeError, match="unix:/"):
        decode_live_run_desktop({**encode_live_run_desktop(LOKI_DESKTOP), "pulse_server": "tcp:1"})
    with pytest.raises(JSONTypeError, match="safe identifier"):
        decode_live_run_desktop({**encode_live_run_desktop(LOKI_DESKTOP), "container": "bad;id"})


def test_decode_live_run_request_and_job_line() -> None:
    decoded = decode_live_run_request(WIRE_REQUEST, answer="ans")
    assert decoded == REQUEST

    minimal_wire: JSONObject = {
        "desktop": "osrs-manual-desktop-1",
        "runFile": None,
        "character": "aeroplane009",
        "objective": None,
        "standSeconds": 60,
        "record": None,
        "profile": [],
        "world": None,
        "runs": None,
    }
    assert decode_live_run_request(minimal_wire, answer="ans") == LiveRunRequest(
        desktop="osrs-manual-desktop-1",
        run_file=None,
        character="aeroplane009",
        objective=None,
        stand_seconds=60,
        record=None,
        profile=(),
        world=None,
        runs=None,
    )

    job = claimed_job(dump_json_str({"claimed": _live_run_wire(JOB_1, "claimed")}))
    assert job["command"] is DispatchCommand.LIVE_RUN
    assert job["live_run_request"] == REQUEST
    assert f"live-run osrs-lab/quick-run at {DEFAULT_SHA[:12]}" in encode_job_line(job)

    bad_payloads: tuple[tuple[JSONValue, str], ...] = (
        ("not-dict", "not an object"),
        ({**WIRE_REQUEST, "desktop": "other"}, "is not 'osrs-manual-desktop-1'"),
        ({**WIRE_REQUEST, "runFile": None, "character": None}, "must specify runFile or character"),
        ({**WIRE_REQUEST, "runFile": "../x"}, "liveRunRequest.runFile"),
        ({**WIRE_REQUEST, "standSeconds": 1801}, "exceeds 1800"),
        ({**WIRE_REQUEST, "record": "mp4"}, "liveRunRequest.record"),
        ({**WIRE_REQUEST, "profile": "bad"}, "must be an array"),
        ({**WIRE_REQUEST, "profile": ["bad token=1"]}, "safe profile grammar"),
        ({**WIRE_REQUEST, "world": 601}, "exceeds maximum 600"),
        ({**WIRE_REQUEST, "runs": 11}, "exceeds maximum 10"),
    )
    for bad, pattern in bad_payloads:
        with pytest.raises(AppError, match=pattern):
            decode_live_run_request(bad, answer="ans")


def test_scripts_and_summary_parsing() -> None:
    run_script = render_live_run_script(
        LOKI_DESKTOP, REQUEST, archive_path="/home/corvis/fleet/stage/a.tar", sha=DEFAULT_SHA
    )
    assert (
        "rsync --archive --delete --delete-excluded --filter='P build/' --filter='P .gradle/'"
        in run_script
    )
    assert (
        "make -s -C /home/corvis/osrs-desktop/home/osrs-lab-fleet-live-run/quick-run "
        "settings RUN=smithing-15" in run_script
    )
    assert "export CHARACTER=aeroplane009" in run_script
    assert "export OBJECTIVE=PROGRESSION" in run_script
    assert "export STAND=300" in run_script
    assert "export RECORD=controller" in run_script
    assert "export WORLD=301" in run_script
    assert "export RUNS=1" in run_script
    assert "timeout --signal=TERM --kill-after=30 900 bash" in run_script

    minimal = LiveRunRequest(
        desktop="osrs-manual-desktop-1",
        run_file=None,
        character=None,
        objective=None,
        stand_seconds=60,
        record=None,
        profile=(),
        world=None,
        runs=None,
    )
    min_script = render_live_run_script(
        LOKI_DESKTOP, minimal, archive_path="/tmp/a.tar", sha=DEFAULT_SHA
    )
    assert "settings RUN=" not in min_script
    assert "export CHARACTER=" not in min_script
    assert "export STAND=60" in min_script

    teardown = render_teardown_script(LOKI_DESKTOP)
    assert "osrs-manual-desktop-1" in teardown
    assert "watched-run.sh restore" in teardown
    assert TEARDOWN_OK_MARKER in teardown

    sample_out = "\n".join(
        (
            "OSRS_LOGIN_OBJECTIVE_ENDED DONE ",
            "TRACE /home/lab/osrs-tutorial-traces/d2b0aefd-88d8-4052-b256-0c0f2b7a6577.ndjson",
            "FAILURE /home/lab/osrs-failures/20261208-test",
            "STAGE gate 12000 ms",
            "STAGE run 45000 ms",
        )
    )
    summary = parse_live_run_summary(
        sample_out, job_id=JOB_1, sha=DEFAULT_SHA, exit_code=0, teardown_ok=True
    )
    assert summary["trace_id"] == "d2b0aefd-88d8-4052-b256-0c0f2b7a6577"
    assert summary["objective_ended"] == "DONE"
    assert summary["failure_path"] == "/home/lab/osrs-failures/20261208-test"
    assert summary["gate_ms"] == 12000
    assert summary["run_ms"] == 45000
    assert "teardown=verified" in summary["detail"]

    empty_summary = parse_live_run_summary(
        "", job_id=JOB_1, sha=DEFAULT_SHA, exit_code=1, teardown_ok=False
    )
    assert empty_summary["trace_id"] is None
    assert "trace=none" in empty_summary["detail"]
    assert "teardown=FAILED" in empty_summary["detail"]


def test_execute_live_run_guarantees_teardown_on_pass_failure_and_refusal(
    tmp_path: pathlib.Path,
) -> None:
    loki = node(host="loki", gpu=None, models=None)
    loki["live_run_desktop"] = LOKI_DESKTOP
    job = claimed_job(dump_json_str({"claimed": _live_run_wire(JOB_1, "claimed")}))

    # 1. Passing run invokes git archive, send_file, run_script, and teardown_script.
    run_out = (
        "TRACE /home/lab/osrs-tutorial-traces/aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee.ndjson\n"
        "OSRS_LOGIN_OBJECTIVE_ENDED DONE\n"
        "STAGE gate 5000 ms\nSTAGE run 30000 ms\n"
    )
    mirror_dir = tmp_path / "mirrors" / "wagner-austin-osrs-lab.git"
    mirror_dir.mkdir(parents=True)
    pass_runner = _ArchiveRun(
        [
            ok(""),  # git cat-file -e (mirror already has sha)
            ok(""),  # git archive
            ok(""),  # send_file (scp)
            ok(""),  # send run script (ssh write)
            ok(run_out),  # run script exec
            ok(""),  # send teardown script
            ok(TEARDOWN_OK_MARKER + "\n"),  # teardown script exec
        ]
    )
    _test_hooks.run = pass_runner
    tar_path = tmp_path / "archives" / f"live-run-{JOB_1[:8]}-{DEFAULT_SHA[:12]}.tar"

    outcome = execute_live_run(
        mirrors_root=tmp_path / "mirrors",
        archives_root=tmp_path / "archives",
        remote_url="https://github.com/wagner-austin/osrs-lab.git",
        node=loki,
        desktop=LOKI_DESKTOP,
        job=job,
        request=REQUEST,
        sha=DEFAULT_SHA,
    )
    assert outcome["status"] is ClosingStatus.PASSED
    assert outcome["exit_code"] == 0
    assert outcome["teardown_ok"] is True
    assert "trace=aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee" in outcome["detail"]
    assert "teardown=verified" in outcome["detail"]
    assert not tar_path.exists()
    run_send_argv, run_send_stdin = pass_runner.calls[3]
    run_bytes = run_send_stdin or b""
    assert f"live-run-{JOB_1[:8]}.sh" in " ".join(run_send_argv)
    assert run_bytes.startswith(b"#!/usr/bin/env bash\n")
    assert b"host.sh all" in run_bytes
    td_send_argv, td_send_stdin = pass_runner.calls[5]
    td_bytes = td_send_stdin or b""
    assert f"live-run-teardown-{JOB_1[:8]}.sh" in " ".join(td_send_argv)
    assert td_bytes.startswith(b"#!/usr/bin/env bash\n")
    assert b"watched-run.sh restore" in td_bytes

    # 2. Failed run (e.g. stand timeout / exit 124) STILL executes teardown_script.
    _test_hooks.run = _ArchiveRun(
        [
            ok(""),  # git cat-file
            ok(""),  # git archive
            ok(""),  # scp
            ok(""),  # write run script
            failed(124, "timed out"),  # run script fails
            ok(""),  # write teardown script
            ok(TEARDOWN_OK_MARKER + "\n"),  # teardown still runs and succeeds
        ]
    )
    failed_outcome = execute_live_run(
        mirrors_root=tmp_path / "mirrors",
        archives_root=tmp_path / "archives",
        remote_url="https://github.com/wagner-austin/osrs-lab.git",
        node=loki,
        desktop=LOKI_DESKTOP,
        job=job,
        request=REQUEST,
        sha=DEFAULT_SHA,
    )
    assert failed_outcome["status"] is ClosingStatus.FAILED
    assert failed_outcome["exit_code"] == 1
    assert failed_outcome["teardown_ok"] is True
    assert "teardown=verified" in failed_outcome["detail"]

    # 3. Run exits 0 but teardown fails -> job fails and flags teardown=FAILED.
    _test_hooks.run = _ArchiveRun(
        [
            ok(""),  # git cat-file
            ok(""),  # git archive
            ok(""),  # scp
            ok(""),  # write run script
            ok(run_out),  # run script passes
            ok(""),  # write teardown script
            failed(1, "java pids still alive"),  # teardown fails
        ]
    )
    bad_teardown = execute_live_run(
        mirrors_root=tmp_path / "mirrors",
        archives_root=tmp_path / "archives",
        remote_url="https://github.com/wagner-austin/osrs-lab.git",
        node=loki,
        desktop=LOKI_DESKTOP,
        job=job,
        request=REQUEST,
        sha=DEFAULT_SHA,
    )
    assert bad_teardown["status"] is ClosingStatus.FAILED
    assert bad_teardown["teardown_ok"] is False
    assert "teardown=FAILED" in bad_teardown["detail"]

    # 4. Archive failure refuses before touching loki desktop (no local tar created).
    _test_hooks.run = FakeRun([ok(""), failed(1, "bad object")])
    refused_outcome = execute_live_run(
        mirrors_root=tmp_path / "mirrors",
        archives_root=tmp_path / "archives",
        remote_url="https://github.com/wagner-austin/osrs-lab.git",
        node=loki,
        desktop=LOKI_DESKTOP,
        job=job,
        request=REQUEST,
        sha=DEFAULT_SHA,
    )
    assert refused_outcome["status"] is ClosingStatus.REFUSED
    assert refused_outcome["exit_code"] is None
    assert "EXPORT_FAILED" in refused_outcome["detail"]


def test_drain_live_runs_executes_back_to_back_fifo_and_handles_edge_cases(
    tmp_path: pathlib.Path,
) -> None:
    loaded = _loaded(tmp_path)
    loki = loaded.workspace["nodes"]["loki"]
    mirror_dir = loaded.mirrors / "wagner-austin-osrs-lab.git"
    mirror_dir.mkdir(parents=True)
    roll = RollGuard(runs="a" * 40, rolled=lambda: "a" * 40)

    # Node without live_run_desktop does not poll the lane.
    plain = node(host="sedona", gpu=None, models=None)
    assert (
        drain_live_runs(
            loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="sedona", node=plain, roll=roll
        )
        == ()
    )

    # Moved roll stops draining before claiming.
    moved_roll = RollGuard(runs="a" * 40, rolled=lambda: "b" * 40)
    assert (
        drain_live_runs(
            loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="loki", node=loki, roll=moved_roll
        )
        == ()
    )

    # Two queued jobs drain back-to-back in FIFO order without sleeping between them.
    endpoint = FakeQueue(
        [
            dump_json_str({"claimed": _live_run_wire(JOB_1, "claimed")}),
            dump_json_str({"job": _live_run_wire(JOB_1, "running")}),
            dump_json_str({"job": _live_run_wire(JOB_1, "passed")}),
            dump_json_str({"claimed": _live_run_wire(JOB_2, "claimed")}),
            dump_json_str({"job": _live_run_wire(JOB_2, "running")}),
            dump_json_str({"job": _live_run_wire(JOB_2, "passed")}),
            EMPTY,
        ]
    )
    _test_hooks.http_post = endpoint
    one_run_cmds = [
        ok(""),
        ok(""),
        ok(""),
        ok(""),
        ok("TRACE /home/lab/osrs-tutorial-traces/11111111-1111-4111-8111-111111111111.ndjson\n"),
        ok(""),
        ok(TEARDOWN_OK_MARKER + "\n"),
    ]
    _test_hooks.run = _ArchiveRun(one_run_cmds + one_run_cmds)

    handled = drain_live_runs(
        loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="loki", node=loki, roll=roll
    )
    assert handled == (JOB_1, JOB_2)
    claim_lanes = [
        args["lane"]
        for tool, args in zip(endpoint.tools, endpoint.arguments, strict=True)
        if tool == "dispatch_claim"
    ]
    assert claim_lanes == [DispatchLane.LIVE_RUN.value] * 3

    # Unanswered claim stops drain gracefully; malformed claim raises.
    _test_hooks.http_post = answering(FakeQueue([Unanswered()]))
    assert (
        drain_live_runs(
            loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="loki", node=loki, roll=roll
        )
        == ()
    )
    _test_hooks.http_post = FakeQueue(["{}"])
    with pytest.raises(AppError):
        drain_live_runs(
            loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="loki", node=loki, roll=roll
        )

    # Missing sha raises QUEUE_ANSWER_MALFORMED; a job carrying no spec of an
    # unregistered project, and a spec with no source, refuse cleanly.
    no_sha = claimed_job(dump_json_str({"claimed": _live_run_wire(JOB_1, "claimed", sha=None)}))
    with pytest.raises(AppError, match="missing liveRunRequest or sha"):
        run_one_live_run(
            loaded,
            QUEUE_CREDENTIALS,
            RUNNER_IDENTITY,
            alias="loki",
            node=loki,
            desktop=LOKI_DESKTOP,
            job=no_sha,
        )

    unspecified = _live_run_wire(JOB_1, "claimed", project=None)
    refuse_q = FakeQueue([dump_json_str({"job": _live_run_wire(JOB_1, "refused")})])
    _test_hooks.http_post = refuse_q
    run_one_live_run(
        loaded,
        QUEUE_CREDENTIALS,
        RUNNER_IDENTITY,
        alias="loki",
        node=loki,
        desktop=LOKI_DESKTOP,
        job=claimed_job(dump_json_str({"claimed": unspecified})),
    )
    assert refuse_q.arguments[0]["status"] == "refused"
    assert str(refuse_q.arguments[0]["detail"]).startswith("WORKSPACE_PROJECT_UNKNOWN")

    sourceless = {key: value for key, value in QUICK_RUN.items() if key != "source"}
    refuse_src_q = FakeQueue([dump_json_str({"job": _live_run_wire(JOB_1, "refused")})])
    _test_hooks.http_post = refuse_src_q
    run_one_live_run(
        loaded,
        QUEUE_CREDENTIALS,
        RUNNER_IDENTITY,
        alias="loki",
        node=loki,
        desktop=LOKI_DESKTOP,
        job=claimed_job(
            dump_json_str({"claimed": _live_run_wire(JOB_1, "claimed", project=sourceless)})
        ),
    )
    assert refuse_src_q.arguments[0]["status"] == "refused"
    assert str(refuse_src_q.arguments[0]["detail"]).startswith("PROJECT_REMOTE_MISSING")


def test_live_run_worker_concurrency_one_and_failure_propagation(
    tmp_path: pathlib.Path,
) -> None:
    loaded = _loaded(tmp_path)
    loki = loaded.workspace["nodes"]["loki"]
    plain = node(host="sedona", gpu=None, models=None)
    roll = RollGuard(runs="a" * 40, rolled=lambda: "a" * 40)

    # No-op worker on non-desktop nodes.
    with LiveRunWorker(
        loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="sedona", node=plain, roll=roll
    ) as noop:
        assert noop.busy() is False
        noop.poke()
        noop.raise_failed()

    # Busy guard prevents overlapping drain passes when poked twice.
    entered = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    inner = FakeQueue([EMPTY])

    def blocking_post(
        url: str,
        *,
        headers: dict[str, str],
        body: bytes,
        timeout_seconds: int,
    ) -> McpHttpResponse:
        calls.append("claim")
        entered.set()
        release.wait(timeout=5.0)
        return inner(url, headers=headers, body=body, timeout_seconds=timeout_seconds)

    _test_hooks.http_post = blocking_post
    _test_hooks.executor = _threaded_executor
    with LiveRunWorker(
        loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="loki", node=loki, roll=roll
    ) as worker:
        worker.poke()
        assert entered.wait(timeout=5.0)
        assert worker.busy() is True
        worker.poke()  # ignored while active
        release.set()
    assert calls == ["claim"]
    _test_hooks.executor = in_order_executor

    # Unhandled worker exception surfaces via __exit__ / raise_failed, and does not mask body err.
    _test_hooks.http_post = FakeQueue(["{}", "{}"])
    with (
        pytest.raises(AppError),
        LiveRunWorker(
            loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="loki", node=loki, roll=roll
        ) as failing,
    ):
        failing.poke()
        failing.poke()

    _test_hooks.http_post = FakeQueue([EMPTY])
    with (
        pytest.raises(RuntimeError, match="body boom"),
        LiveRunWorker(
            loaded, QUEUE_CREDENTIALS, RUNNER_IDENTITY, alias="loki", node=loki, roll=roll
        ) as body_err,
    ):
        body_err.poke()
        raise RuntimeError("body boom")
