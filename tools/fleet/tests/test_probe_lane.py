"""Diagnostic quick-probe lane contract, runner claim, build and settle (board task fbda6232).

Covers :mod:`fleet.contracts.probe`, :mod:`fleet.core.probe_verdict`,
:mod:`fleet.contracts.dispatch` (``probe`` command/lane + ``testFilter``),
:mod:`fleet.contracts.project` (``probe_target``), :mod:`fleet.core.dialect`
(plain, loopback-only, and isolated-docker probe recipes), and the node runner
claim/admit/launch/settle lifecycle for diagnostic probes.
"""

from __future__ import annotations

import pathlib

import pytest
from platform_core.json_utils import (
    JSONTypeError,
    dump_json_str,
    narrow_json_to_str,
)

from fleet.cli import _config, node_agent, node_prepare
from fleet.cli.node_ready import Ready
from fleet.contracts.dispatch import (
    DispatchCommand,
    DispatchLane,
    decode_job,
    encode_job_line,
)
from fleet.contracts.probe import (
    PROBE_FILTER_INVALID_CODE,
    PROBE_TARGET_UNDECLARED_CODE,
    TEST_FILTER_MAX_CHARS,
    decode_probe_target,
    is_valid_test_filter,
    make_invocation,
    probe_refusal,
)
from fleet.contracts.project import (
    ProjectConfig,
    decode_project_config,
    encode_project_config,
)
from fleet.core import _test_hooks, dialect, linux_loopback, recipe, staging
from fleet.core.probe_verdict import PROBE_VERDICT_PREFIX, render_probe_verdict
from fleet.core.verdict import Verdict
from tests._node_agent_fixtures import (
    NO_UNIT_MEMORY,
    PASSING_TAIL,
    PROBED,
    VERDICT_TASK,
    _credentials_in_env,
    _sourced_config,
    asked,
    claim_replies,
    held_answer,
    launch,
    node_argv,
    prebuilt_export,
)
from tests._queue_fakes import FakeQueue, queue_job
from tests._registry import idle_state
from tests.conftest import DEMO_PROJECT, DEMO_RUN_ID, FakeRun, ok, retire_replies

__all__ = ["_credentials_in_env", "_sourced_config"]

READ_AND_TAIL = (ok(""), ok("0 1757000060"), ok(""), ok(PASSING_TAIL + NO_UNIT_MEMORY))


def _set_probe_target(config_path: pathlib.Path, target: str | None) -> ProjectConfig:
    """Write ``probe_target`` onto the fixture's demo project file.

    Args:
        config_path: Fixture registry directory.
        target: Target name to declare, or None to clear it.

    Returns:
        The updated project configuration.
    """
    loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
    project = loaded.workspace["projects"][DEMO_PROJECT]
    project["probe_target"] = target
    (config_path / "projects" / f"{DEMO_PROJECT}.json").write_text(
        dump_json_str(encode_project_config(project)), encoding="utf-8"
    )
    return project


def test_probe_contract_decodes_validates_and_renders_make_invocation() -> None:
    assert decode_probe_target(None) is None
    assert decode_probe_target("probe") == "probe"
    assert decode_probe_target("probe-fast") == "probe-fast"
    with pytest.raises(JSONTypeError, match="probe_target"):
        decode_probe_target("BAD_TARGET")
    with pytest.raises(JSONTypeError, match="probe_target"):
        decode_probe_target(42)

    assert is_valid_test_filter("tests/browser/antenna-actions.test.ts") is True
    assert is_valid_test_filter("tests/test_probe.py::TestA::test_b") is True
    assert is_valid_test_filter("com.osrslab.RouteTest,com.osrslab.WalkTest") is True
    assert is_valid_test_filter("") is False
    assert is_valid_test_filter("../escape.test.ts") is False
    assert is_valid_test_filter("tests//a.test.ts") is False
    assert is_valid_test_filter("tests/a.test.ts;id") is False
    assert is_valid_test_filter("a" * (TEST_FILTER_MAX_CHARS + 1)) is False

    assert make_invocation("check", None) == "make check"
    assert (
        make_invocation("probe", "tests/browser/antenna-actions.test.ts")
        == "make probe TESTS=tests/browser/antenna-actions.test.ts"
    )
    with pytest.raises(ValueError, match="make_target"):
        make_invocation("BAD", None)
    with pytest.raises(ValueError, match="test_filter"):
        make_invocation("probe", "tests/a.test.ts;id")

    undeclared = probe_refusal(
        project="centipede", probe_target=None, test_filter="tests/a.test.ts"
    )
    assert undeclared is not None and undeclared.startswith(f"{PROBE_TARGET_UNDECLARED_CODE}:")
    bad_filter = probe_refusal(project="centipede", probe_target="probe", test_filter=None)
    assert bad_filter is not None and bad_filter.startswith(f"{PROBE_FILTER_INVALID_CODE}:")
    traversal = probe_refusal(project="centipede", probe_target="probe", test_filter="../a.test.ts")
    assert traversal is not None and traversal.startswith(f"{PROBE_FILTER_INVALID_CODE}:")
    assert (
        probe_refusal(project="centipede", probe_target="probe", test_filter="tests/a.test.ts")
        is None
    )


def test_dispatch_project_and_verdict_contracts_carry_probe_fields() -> None:
    row = queue_job(
        command="probe",
        testFilter="tests/browser/antenna-actions.test.ts",
    )
    job = decode_job(row, answer="{}")
    assert job["command"] is DispatchCommand.PROBE
    assert job["test_filter"] == "tests/browser/antenna-actions.test.ts"
    assert DispatchLane.PROBE.value == "probe"
    line = encode_job_line(job)
    assert "make probe" in line
    assert "TESTS=tests/browser/antenna-actions.test.ts" in line

    decoded_project = decode_project_config(
        {
            "worker_ram_gb": 1.0,
            "minimum_workers": 2,
            "expected_minutes": 5,
            "required_tags": [],
            "source": None,
            "probe_target": "probe",
        }
    )
    assert decoded_project["probe_target"] == "probe"
    assert encode_project_config(decoded_project)["probe_target"] == "probe"

    verdict_row = Verdict(
        job_id="12345678-aaaa-4aaa-8aaa-111111111111",
        project="centipede",
        sha="a" * 40,
        node="sedona",
        exit_code=0,
        banner=False,
        tests="3p/0f",
        coverage="unread",
        budget="within:8s/300s",
        ended="2026-12-08T12:00:00Z",
        log_path="/home/corvis/fleet/stage/logs/run.log",
        results_path="/home/corvis/fleet/stage/logs/run.results",
        run_id="run-1",
        workers=7,
        slowest="unread",
        ci="unread",
        dispatch="unread",
        vmtests="unread",
        drivers="unread",
        generation="1",
        began="no",
        phases="probe:8s",
        stores="unread",
        steps="unread",
        registry="b" * 40,
        artifact="unread",
        mutation="unread",
        stalls="unread",
        containers="unread",
    )
    rendered = render_probe_verdict(
        verdict_row, test_filter="tests/browser/antenna-actions.test.ts"
    )
    assert rendered.startswith(f"{PROBE_VERDICT_PREFIX} 12345678 centipede ")
    assert "diagnostic=yes" in rendered
    assert "tests=tests/browser/antenna-actions.test.ts" in rendered
    assert "FLEET-CHECK" not in rendered


def test_build_scripts_render_probe_target_and_filter_across_all_modes() -> None:
    target = "/home/corvis/fleet/stage/r1"
    test_filter = "tests/browser/antenna-actions.test.ts"
    plain_cmd = linux_loopback.recipe_command(None, make_target="probe", test_filter=test_filter)
    assert plain_cmd == f"make probe TESTS={test_filter}"
    loop_cmd = linux_loopback.recipe_command(
        "fleet-r1", make_target="probe", test_filter=test_filter
    )
    assert loop_cmd.endswith(f"make probe TESTS={test_filter}")

    plain_script = dialect.build_script(
        target=target,
        path="",
        workers=4,
        ram_gb=2.0,
        install=(),
        cache_root="/home/corvis/fleet/cache",
        isolated_docker=False,
        agent="gemini-lol-markets-1205-25e4",
        loopback_unit="fleet-r1",
        shared_venv=False,
        artifact=None,
        make_target="probe",
        test_filter=test_filter,
    )
    phase_end = "printf 'fleet-phase %s ended %s after %s s, exit %s\\n' 'probe'"
    assert f"make probe TESTS={test_filter}" in plain_script
    assert phase_end in plain_script

    docker_script = dialect.build_script(
        target=target,
        path="",
        workers=4,
        ram_gb=2.0,
        install=(),
        cache_root="/home/corvis/fleet/cache",
        isolated_docker=True,
        agent="gemini-lol-markets-1205-25e4",
        loopback_unit=None,
        shared_venv=False,
        artifact=None,
        make_target="probe",
        test_filter=test_filter,
    )
    assert f"make probe TESTS={test_filter}" in docker_script
    assert phase_end in docker_script


def test_admit_refuses_undeclared_or_invalid_probe_and_accepts_valid_probe(
    sourced_config: pathlib.Path,
) -> None:
    loaded = _config.load_workspace({_config.CONFIG_FLAG: str(sourced_config)})
    node = loaded.workspace["nodes"]["lavender"]
    ready = Ready(
        state=idle_state(node),
        tags=frozenset(),
        fits=(DEMO_PROJECT,),
        specs={},
        plans={DEMO_PROJECT: loaded.workspace["projects"][DEMO_PROJECT]},
        widths=(),
        waiting=0,
    )
    probe_job = decode_job(
        queue_job(command="probe", testFilter="tests/a.test.ts"),
        answer="{}",
    )
    refused = node_prepare.admit(loaded, probe_job, node=node, ready=ready)
    assert isinstance(refused, str) and refused.startswith(f"{PROBE_TARGET_UNDECLARED_CODE}:")

    _set_probe_target(sourced_config, "probe")
    loaded_with_probe = _config.load_workspace({_config.CONFIG_FLAG: str(sourced_config)})
    bad_job = decode_job(queue_job(command="probe", testFilter="../escape"), answer="{}")
    bad_refused = node_prepare.admit(loaded_with_probe, bad_job, node=node, ready=ready)
    assert isinstance(bad_refused, str) and bad_refused.startswith(f"{PROBE_FILTER_INVALID_CODE}:")

    admitted = node_prepare.admit(loaded_with_probe, probe_job, node=node, ready=ready)
    assert not isinstance(admitted, str)
    assert admitted["plan"]["probe_target"] == "probe"


def test_node_runner_claims_probe_lane_first_and_launches_probe_recipe(
    sourced_config: pathlib.Path,
) -> None:
    _set_probe_target(sourced_config, "probe")
    payload = prebuilt_export(sourced_config)
    runner = FakeRun(
        claim_replies(staging.digest(payload), registry=sourced_config, commit_present=True)
    )
    _test_hooks.run = runner
    probe_row = queue_job(
        command="probe",
        status="claimed",
        testFilter="tests/test_probe.py::test_one",
    )
    endpoint = FakeQueue(
        [
            dump_json_str({"jobs": []}),
            dump_json_str({"claimed": probe_row}),
            dump_json_str(
                {
                    "job": queue_job(
                        command="probe",
                        status="running",
                        node="lavender",
                        testFilter="tests/test_probe.py::test_one",
                    )
                }
            ),
        ]
    )
    _test_hooks.http_post = endpoint

    assert node_agent.main(node_argv(sourced_config)) == 0

    assert endpoint.tools == ["dispatch_list", "dispatch_claim", "dispatch_report"]
    assert endpoint.arguments[1]["lane"] == "probe"
    assert endpoint.arguments[1]["projects"] == [DEMO_PROJECT]
    assert "widths" not in endpoint.arguments[1]
    script = runner.stdin[-3 - len(PROBED)]
    if script is None:
        raise AssertionError("expected build script bytes on stdin")
    assert "make probe TESTS=tests/test_probe.py::test_one" in script.decode("utf-8")


def test_node_runner_falls_back_to_node_lane_when_probe_lane_is_empty(
    sourced_config: pathlib.Path,
) -> None:
    _set_probe_target(sourced_config, "probe")
    _test_hooks.run = FakeRun(asked(sourced_config))
    endpoint = FakeQueue(
        [
            dump_json_str({"jobs": []}),
            dump_json_str({"claimed": None}),
            dump_json_str({"claimed": None}),
        ]
    )
    _test_hooks.http_post = endpoint

    assert node_agent.main(node_argv(sourced_config)) == 0

    assert endpoint.tools == ["dispatch_list", "dispatch_claim", "dispatch_claim"]
    assert endpoint.arguments[1]["lane"] == "probe"
    assert endpoint.arguments[2]["lane"] == "node"


def test_probe_settle_emits_diagnostic_verdict_and_skips_results_and_memory(
    sourced_config: pathlib.Path,
) -> None:
    _set_probe_target(sourced_config, "probe")
    launch(sourced_config)
    _test_hooks.run = FakeRun(
        [*READ_AND_TAIL, *retire_replies(), *asked(sourced_config, fetch=True)]
    )
    endpoint = FakeQueue(
        [
            held_answer(
                command="probe",
                testFilter="tests/browser/antenna-actions.test.ts",
                taskId=VERDICT_TASK,
            ),
            dump_json_str(
                {
                    "job": queue_job(
                        command="probe",
                        status="passed",
                        testFilter="tests/browser/antenna-actions.test.ts",
                    )
                }
            ),
            dump_json_str({"claimed": None}),
            dump_json_str({"claimed": None}),
        ]
    )
    _test_hooks.http_post = endpoint

    assert node_agent.main(node_argv(sourced_config)) == 0

    assert endpoint.tools == [
        "dispatch_list",
        "dispatch_report",
        "dispatch_claim",
        "dispatch_claim",
    ]
    close_args = endpoint.arguments[1]
    assert close_args["action"] == "close"
    assert "result" not in close_args or close_args["result"] is None
    detail = narrow_json_to_str(close_args["detail"])
    assert detail.startswith(f"{PROBE_VERDICT_PREFIX} ")
    assert "diagnostic=yes" in detail
    assert "tests=tests/browser/antenna-actions.test.ts" in detail
    assert f"run={DEMO_RUN_ID}" in detail
    assert "FLEET-CHECK" not in detail
    plan = _set_probe_target(sourced_config, "probe")
    assert recipe.working_tree_recipe(DEMO_PROJECT, plan)["make_target"] == "check"
