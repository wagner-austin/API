"""Node host environment identity probe, run recorder and tick/result wiring (97d8a313).

Verifies A1 (each result of a host-reading project records the node and each
host fact its manifest declares, read on the node at run time, failing when a
declared fact is not recorded) and A2 (each node runner reports its current
values of those facts to the queue, proven by running the real shell reader).
"""

from __future__ import annotations

import pathlib
import subprocess

import pytest
from platform_core.json_utils import JSONObject, JSONTypeError, dump_json_str

from fleet.contracts.build_store import TickPrepare
from fleet.contracts.host_environment import (
    DEFAULT_HOST_FACTS,
    DOCKER_ENGINE_FACT,
    HOST_ENVIRONMENT_MAX_FACTS,
    HOST_FACT_VALUE_MAX_CHARS,
    SYSTEM_GENERATION_FACT,
    decode_host_environment,
    encode_host_environment,
    require_declared_host_facts,
)
from fleet.contracts.project import (
    decode_project_config,
    decode_reads_host,
    encode_project_config,
)
from fleet.contracts.runner_tick import (
    RunnerTick,
    TickLoad,
    decode_runner_tick,
    encode_runner_tick,
)
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import decode_fleet_workspace
from fleet.core import probe, run_registry
from fleet.core.check_result import encode_check_result
from fleet.core.dialect import PROLOGUE, SH_INVOCATION
from fleet.core.linux_host_env_probe import (
    DOCKER_CMD_LINE,
    DOCKER_ENGINE_FIELD,
    HOST_ENV_MARKER,
    HOST_ENV_PROBE_PART,
    SYSTEM_GENERATION_FIELD,
    SYSTEM_LINK_LINE,
    host_environment_path,
    manifest_declared_host_facts,
    read_host_environment,
    read_run_host_environment,
    sh_host_environment_tail_line,
    sh_record_host_environment,
)
from tests._registry import shipped_document
from tests.conftest import IDLE, PROBE_OK
from tests.test_dialect_linux import fields_of

GEN1 = "/nix/store/aaaa-nixos-system-colossus-25.05"
ENV1: dict[str, str] = {
    DOCKER_ENGINE_FACT: "27.5.1",
    SYSTEM_GENERATION_FACT: GEN1,
}


def test_encode_and_decode_host_environment_and_reject_malformed() -> None:
    assert encode_host_environment(None) is None
    assert encode_host_environment({"z-key": "2", "a-key": "1"}) == {"a-key": "1", "z-key": "2"}
    assert decode_host_environment(None) is None
    assert decode_host_environment({"z-key": "2", "a-key": "1"}) == {"a-key": "1", "z-key": "2"}

    with pytest.raises(JSONTypeError, match="JSON object or null"):
        decode_host_environment("bad")
    with pytest.raises(JSONTypeError, match="1 to 32"):
        decode_host_environment({})
    too_many: JSONObject = {f"fact-{i}": "v" for i in range(HOST_ENVIRONMENT_MAX_FACTS + 1)}
    with pytest.raises(JSONTypeError, match="1 to 32"):
        decode_host_environment(too_many)
    with pytest.raises(JSONTypeError, match="key"):
        decode_host_environment({"BAD_KEY": "v"})
    with pytest.raises(JSONTypeError, match="must be a string"):
        decode_host_environment({"docker-engine": 27})
    with pytest.raises(JSONTypeError, match="non-blank single line"):
        decode_host_environment({"docker-engine": "   "})
    with pytest.raises(JSONTypeError, match="non-blank single line"):
        decode_host_environment({"docker-engine": "x" * (HOST_FACT_VALUE_MAX_CHARS + 1)})


def test_require_declared_host_facts_fails_when_any_declared_fact_is_missing() -> None:
    assert (
        require_declared_host_facts(
            {**ENV1, "extra-fact": "ignored"},
            (SYSTEM_GENERATION_FACT, DOCKER_ENGINE_FACT),
            context="MCPs/execution-deploy",
        )
        == ENV1
    )

    with pytest.raises(ValueError, match=r"MISSING_HOST_FACT.*declared no host facts"):
        require_declared_host_facts(ENV1, (), context="MCPs/execution-deploy")
    with pytest.raises(ValueError, match=r"MISSING_HOST_FACT.*docker-engine"):
        require_declared_host_facts(
            {SYSTEM_GENERATION_FACT: GEN1},
            (SYSTEM_GENERATION_FACT, DOCKER_ENGINE_FACT),
            context="MCPs/execution-deploy",
        )
    with pytest.raises(ValueError, match=r"MISSING_HOST_FACT.*docker-engine, system-generation"):
        require_declared_host_facts(
            None,
            (SYSTEM_GENERATION_FACT, DOCKER_ENGINE_FACT),
            context="MCPs/execution-deploy",
        )


def test_manifest_declared_host_facts_reads_reads_host_and_host_facts(
    tmp_path: pathlib.Path,
) -> None:
    missing = tmp_path / "missing" / "package.json"
    assert manifest_declared_host_facts(missing) == ()

    non_obj = tmp_path / "list.json"
    non_obj.write_text("[]", encoding="utf-8")
    assert manifest_declared_host_facts(non_obj) == ()

    plain = tmp_path / "plain.json"
    plain.write_text(dump_json_str({"name": "plain", "corvis": {"ci": "matrix"}}), encoding="utf-8")
    assert manifest_declared_host_facts(plain) == ()

    defaulted = tmp_path / "defaulted.json"
    defaulted.write_text(
        dump_json_str({"name": "exec", "corvis": {"readsHost": "reads host"}}),
        encoding="utf-8",
    )
    assert manifest_declared_host_facts(defaulted) == DEFAULT_HOST_FACTS

    explicit = tmp_path / "explicit.json"
    explicit.write_text(
        dump_json_str(
            {
                "name": "exec",
                "corvis": {"readsHost": "reads host", "hostFacts": [SYSTEM_GENERATION_FACT]},
            }
        ),
        encoding="utf-8",
    )
    assert manifest_declared_host_facts(explicit) == (SYSTEM_GENERATION_FACT,)

    empty_facts = tmp_path / "empty.json"
    empty_facts.write_text(
        dump_json_str({"name": "exec", "corvis": {"readsHost": "reads host", "hostFacts": []}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty list"):
        manifest_declared_host_facts(empty_facts)

    unknown = tmp_path / "unknown.json"
    unknown.write_text(
        dump_json_str(
            {"name": "exec", "corvis": {"readsHost": "reads host", "hostFacts": ["bogus-fact"]}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown host fact"):
        manifest_declared_host_facts(unknown)


def test_real_host_env_probe_runs_on_this_node_and_reads_live_facts(
    tmp_path: pathlib.Path,
) -> None:
    """A2 integration test: run the unaltered HOST_ENV_PROBE_PART under sh on this node."""
    script = tmp_path / "probe.sh"
    script.write_text(PROLOGUE + HOST_ENV_PROBE_PART, encoding="utf-8")
    completed = subprocess.run(
        [*SH_INVOCATION, str(script)], capture_output=True, text=True, check=False, timeout=30
    )
    assert (completed.returncode, completed.stderr) == (0, "")
    fields = fields_of(completed.stdout)
    expected: dict[str, str] = {SYSTEM_GENERATION_FACT: fields[SYSTEM_GENERATION_FIELD]}
    if DOCKER_ENGINE_FIELD in fields:
        expected[DOCKER_ENGINE_FACT] = fields[DOCKER_ENGINE_FIELD]
    facts, problem = read_host_environment("this-node", fields)
    assert (facts, problem) == (expected, "")
    current_system = pathlib.Path("/run/current-system")
    if current_system.exists():
        assert expected[SYSTEM_GENERATION_FACT] == str(current_system.resolve())


def test_host_env_probe_with_fake_roots_and_probe_read_state(tmp_path: pathlib.Path) -> None:
    target_gen = tmp_path / "nixos-gen-42"
    target_gen.mkdir()
    link = tmp_path / "current-system"
    link.symlink_to(target_gen)

    body = HOST_ENV_PROBE_PART.replace(
        SYSTEM_LINK_LINE, f"host_env_system_link='{link}'\n", 1
    ).replace(DOCKER_CMD_LINE, "host_env_docker_cmd='printf 27.5.1'\n", 1)
    script = tmp_path / "probe_fake.sh"
    script.write_text(PROLOGUE + body, encoding="utf-8")
    completed = subprocess.run(
        [*SH_INVOCATION, str(script)], capture_output=True, text=True, check=False, timeout=30
    )
    assert (completed.returncode, completed.stderr) == (0, "")
    fields = fields_of(completed.stdout)
    expected_env = {
        DOCKER_ENGINE_FACT: "27.5.1",
        SYSTEM_GENERATION_FACT: str(target_gen.resolve()),
    }
    assert fields == {
        SYSTEM_GENERATION_FIELD: str(target_gen.resolve()),
        DOCKER_ENGINE_FIELD: "27.5.1",
    }

    outcome = probe.read_state("colossus", PROBE_OK + completed.stdout, live=IDLE)
    state = outcome["state"]
    if state is None:
        pytest.fail(f"expected parsed state, got reason={outcome['reason']!r}")
    assert (outcome["reason"], state["host_environment"]) == ("", expected_env)

    # Malformed host_env value fails probe.read_state by name.
    bad = probe.read_state("colossus", PROBE_OK + f"{SYSTEM_GENERATION_FIELD}=   \n", live=IDLE)
    assert bad["state"] is None
    assert "unreadable host environment" in bad["reason"]


def test_runner_tick_round_trips_host_environment() -> None:
    tick = RunnerTick(
        node="colossus",
        tags=(NodeTag.LINUX, NodeTag.DOCKER),
        fits=("MCPs/execution-deploy",),
        load=TickLoad(
            runs=0,
            workers=0,
            free_ram_gb=24.0,
            free_disk_gb=300.0,
            action_cache=None,
            gpus=(),
            on_battery=False,
            prepare=TickPrepare(observed=1796368242, inventory=None),
            host_environment=ENV1,
        ),
        claiming=True,
        verdict="claiming",
    )
    encoded = encode_runner_tick(tick)
    assert encoded == {
        "node": "colossus",
        "tags": ["linux", "docker"],
        "fits": ["MCPs/execution-deploy"],
        "load": {
            "runs": 0,
            "workers": 0,
            "freeRamGb": 24.0,
            "freeDiskGb": 300.0,
            "actionCache": None,
            "gpus": [],
            "onBattery": False,
            "prepare": {"observed": 1796368242, "inventory": None},
            "hostEnvironment": ENV1,
        },
        "claiming": True,
        "verdict": "claiming",
    }
    assert decode_runner_tick(encoded) == tick


def test_run_host_environment_recorder_records_declared_facts_and_fails_when_missing(
    tmp_path: pathlib.Path,
) -> None:
    """A1 integration test: record declared facts into host-environment.json and emit on tail."""
    target = tmp_path / "run-1"
    exec_dir = target / "execution"
    exec_dir.mkdir(parents=True)
    (exec_dir / "package.json").write_text(
        dump_json_str(
            {
                "name": "mcps-execution",
                "corvis": {
                    "readsHost": "starts docker and host checks",
                    "hostFacts": [SYSTEM_GENERATION_FACT, DOCKER_ENGINE_FACT],
                },
            }
        ),
        encoding="utf-8",
    )
    fake_gen = tmp_path / "gen-100"
    fake_gen.mkdir()
    link = tmp_path / "current-system"
    link.symlink_to(fake_gen)

    # Passing case: both declared facts present.
    record_sh = (
        sh_record_host_environment(str(target), "execution")
        .replace(SYSTEM_LINK_LINE, f"host_env_system_link='{link}'\n", 1)
        .replace(DOCKER_CMD_LINE, "host_env_docker_cmd='printf 27.5.1'\n", 1)
    )
    tail_sh = sh_host_environment_tail_line(str(target))
    script = tmp_path / "record_ok.sh"
    script.write_text(PROLOGUE + record_sh + tail_sh + "\n", encoding="utf-8")
    ok = subprocess.run(
        [*SH_INVOCATION, str(script)], capture_output=True, text=True, check=False, timeout=30
    )
    assert (ok.returncode, ok.stderr) == (0, "")
    assert pathlib.Path(host_environment_path(str(target))).is_file()
    tail = f"=== ALL CHECKS PASSED ===\n{ok.stdout}"
    recorded = read_run_host_environment(tail)
    expected = {
        DOCKER_ENGINE_FACT: "27.5.1",
        SYSTEM_GENERATION_FACT: str(fake_gen.resolve()),
    }
    assert recorded == expected
    result = encode_check_result(
        tail=tail,
        run_id="MCPs-execution-deploy-colossus-1",
        node="colossus",
        started_unix=1757000000,
        ended_unix=1757000060,
        results_path="/home/corvis/fleet/stage/logs/run.results",
        transcript_path="/home/corvis/fleet/stage/logs/run.log",
    )
    assert (result["node"], result["hostEnvironment"]) == ("colossus", expected)

    # Failing case: declared docker-engine fact unavailable -> fails with MISSING_HOST_FACT.
    fail_sh = (
        sh_record_host_environment(str(target), "execution")
        .replace(SYSTEM_LINK_LINE, f"host_env_system_link='{link}'\n", 1)
        .replace(DOCKER_CMD_LINE, "host_env_docker_cmd='true'\n", 1)
    )
    fail_script = tmp_path / "record_fail.sh"
    fail_script.write_text(PROLOGUE + fail_sh, encoding="utf-8")
    failed = subprocess.run(
        [*SH_INVOCATION, str(fail_script)], capture_output=True, text=True, check=False, timeout=30
    )
    assert (failed.returncode, failed.stderr.strip()) == (1, "MISSING_HOST_FACT: docker-engine")

    # Launch script and log_tail_script wire both helpers cleanly.
    launch = run_registry.launch_script(
        target=str(target),
        run_id="MCPs-execution-deploy-colossus-1",
        registry_commit="a" * 40,
        project_path="execution",
    )
    assert "host-environment.json" in launch
    assert HOST_ENV_MARKER in run_registry.log_tail_script(str(target), 50)

    # Corrupt FLEET_HOST_ENV tail line raises ValueError.
    with pytest.raises(ValueError, match=f"unreadable {HOST_ENV_MARKER} line"):
        read_run_host_environment(f"{HOST_ENV_MARKER}: {{not-json}}\n")


def test_project_reads_host_flag_and_shipped_execution_projects() -> None:
    """ProjectConfig decodes reads_host and all shipped MCPs execution lanes declare it."""
    base: JSONObject = {
        "worker_ram_gb": 1.0,
        "minimum_workers": 1,
        "expected_minutes": 10,
        "required_tags": ["linux"],
        "source": None,
    }
    assert decode_reads_host(None) is False
    assert decode_reads_host(True) is True
    assert decode_reads_host(False) is False
    with pytest.raises(JSONTypeError, match=r"project\.reads_host must be true, false or absent"):
        decode_reads_host("yes")

    defaulted = decode_project_config(base)
    assert defaulted["reads_host"] is False
    assert encode_project_config(defaulted)["reads_host"] is False

    flagged = decode_project_config({**base, "reads_host": True})
    assert flagged["reads_host"] is True
    assert encode_project_config(flagged)["reads_host"] is True

    loaded = decode_fleet_workspace(shipped_document())
    # The twins are a workspace of their own since MCPs board task 013ee47e.
    execution_projects = sorted(
        name
        for name, cfg in loaded["projects"].items()
        if cfg["source"] is not None
        and cfg["source"]["path"] in {"execution", "execution-twin"}
        and name.startswith("MCPs/")
    )
    assert execution_projects == [
        "MCPs/execution-deploy",
        "MCPs/execution-deployed-demure",
        "MCPs/execution-egress-demure",
        "MCPs/execution-lead-lacrymal",
        "MCPs/execution-linux",
        "MCPs/execution-netboot-lacrymal",
        "MCPs/execution-served-demure",
        "MCPs/execution-served-diphtheria",
        "MCPs/execution-served-lacrymal",
        "MCPs/execution-twin",
    ]
    assert [name for name, cfg in sorted(loaded["projects"].items()) if cfg["reads_host"]] == (
        execution_projects
    )
