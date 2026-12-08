"""The actual system manager calls the generated budget callbacks on normal exit and timeout."""

from __future__ import annotations

import re
import shlex
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from fleet.contracts.check_unit import CHECK_UNIT_HELPER
from fleet.core import _test_hooks, names
from fleet.core.build_steps import PREBUILD_LOG_RELATIVE, read_build_steps
from fleet.core.dialect import PROLOGUE, SH_INVOCATION
from fleet.core.lane_budget import receipt_path, stopped_path, stopping_script, timeout_path
from fleet.core.linux_isolated_build import EXEC_LANE_CGROUP
from fleet.core.linux_unit_end import unit_end_script
from fleet.core.phase_markers import sh_phase_lines
from fleet.core.run_registry import log_tail_script
from fleet.core.run_summary import STOP_PHASES_MARKER, UNREAD, phase_seconds, read_run_summary
from fleet.core.slice_load import (
    CGROUP_ROOT,
    CHECK_CGROUP,
    MEASURED_SLICES,
    pressure_state_path,
    pressure_stopped_path,
    read_run_pressure,
    sh_slice_load_start_lines,
)
from fleet.core.verdict import ANSI, LOG_TAIL_LINES

#: BuildKit --progress plain excerpt written to prebuild.log during a stopped run.
PREBUILD_STEPS_LOG = (
    "#1 [internal] load build definition from Dockerfile\n"
    "#1 DONE 0.1s\n"
    "#20 [runtime-base 5/9] RUN pip install --no-cache-dir -r requirements.txt\n"
    "#20 12.34 Collecting packages\n"
    "#20 DONE 33.0s\n"
    "#25 exporting to image\n"
    "#25 exporting layers 52.1s done\n"
    "#25 DONE 65.7s\n"
)

#: Fleet job 0bd525e6's store lines, verbatim from lines 7 and 39 of
#: pendragon:/home/corvis/fleet/stage/logs/MCPs-execution-deploy-pendragon-1796425498.log,
#: the stopped build whose stop step lost them (MCPs board task 61dd2bd4).
STORE_LINES = (
    "fleet-prepare: fleet-store install built key 75c2a2b68766\n"
    "fleet-prepare: fleet-store build seeded key 164fc4f9d937"
)


def _stamp_seconds(transcript: str, phase: str) -> int:
    """The epoch second a phase's started line names, read with datetime.

    Args:
        transcript: The settle's tail read.
        phase: The phase whose ``fleet-phase <phase> started <UTC stamp>`` line is read.

    Returns:
        That stamp's whole seconds since the epoch.
    """
    started = re.search(rf"^fleet-phase {phase} started (\S+)$", transcript, re.M)
    assert started is not None, f"no {phase} started line"
    stamp = datetime.strptime(started.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    return int(stamp.timestamp())


def _require_check_unit_helper() -> None:
    """Skip only on hosted GitHub CI runners, which do not carry the node helper.

    Every fleet node running ``tools/fleet`` carries :data:`CHECK_UNIT_HELPER`,
    so both cases run with the real helper there (and still fail loudly if the
    helper goes missing on a fleet node, where ``GITHUB_ACTIONS`` is unset;
    board task 99af04c7).
    """
    if Path(CHECK_UNIT_HELPER).is_file():
        return
    if _test_hooks.env("GITHUB_ACTIONS") == "true":
        pytest.skip(
            f"not applicable on GitHub hosted runner: {CHECK_UNIT_HELPER} is a fleet-node "
            "helper; every fleet node's make check runs both cases with it"
        )


# The ordinary fleet suite runs as the fleet account. The host_linux lane
# runs as execdocker, which deliberately cannot invoke this sudo helper.
@pytest.mark.parametrize("timeout", [False, True])
def test_native_manager_retains_whole_elapsed_and_timeout_before_cleanup(
    tmp_path: Path, timeout: bool
) -> None:
    _require_check_unit_helper()
    unit = f"fleet-budget-{uuid4()}"
    stopping = tmp_path / "stopping.sh"
    ended = tmp_path / "ended.sh"
    target = str(tmp_path)
    stopping.write_text(
        stopping_script(target=target, unit=unit, prologue=PROLOGUE), encoding="utf-8"
    )
    ended.write_text(
        unit_end_script(target=target, unit=unit, prologue=PROLOGUE),
        encoding="utf-8",
    )
    log = names.log_path(target)
    # A stopped check is still inside its suite: the locked check's own test
    # phase is running in it, as fleet job 3ebeb953's was (board task ea0b4bdf).
    suite = tmp_path / "suite.sh"
    suite.write_text(
        "\n".join(["set -eu", *sh_phase_lines(phase="test", command="sleep 30", log=log)]) + "\n",
        encoding="utf-8",
    )
    build = tmp_path / "build.sh"
    if timeout:
        prebuild_log = tmp_path / PREBUILD_LOG_RELATIVE
        prebuild_log.parent.mkdir(parents=True, exist_ok=True)
        prebuild_log.write_text(PREBUILD_STEPS_LOG, encoding="utf-8")
    build.write_text(
        "\n".join(
            [
                "set -eu",
                *sh_phase_lines(phase="install", command="sleep 0.1", log=log),
                *([f"printf '%s\\n' {shlex.quote(STORE_LINES)} >> '{log}'"] if timeout else []),
                *sh_slice_load_start_lines(
                    MEASURED_SLICES,
                    CGROUP_ROOT,
                    CHECK_CGROUP,
                    state_file=pressure_state_path(target),
                ),
                *(["trap '' TERM"] if timeout else []),
                *sh_phase_lines(
                    phase="check", command=f"sh '{suite}'" if timeout else "sleep 0.1", log=log
                ),
                f"printf '0\\n' > '{tmp_path / names.RESULT_NAME}'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    run = subprocess.run(
        [
            "sudo",
            "-n",
            CHECK_UNIT_HELPER,
            "start",
            unit,
            target,
            str(build),
            str(ended),
            "1",
            str(stopping),
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert run.returncode == 0, run.stderr
    try:
        deadline = time.monotonic() + 15
        while True:
            state = subprocess.run(
                ["systemctl", "show", unit, "--property=ActiveState", "--value"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout.strip()
            if state in {"inactive", "failed"}:
                break
            assert time.monotonic() < deadline, "native unit did not finish its callbacks"
            time.sleep(0.02)
    finally:
        stopped = subprocess.run(
            ["sudo", "-n", CHECK_UNIT_HELPER, "stop", unit],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert stopped.returncode == 0, stopped.stderr
    assert (tmp_path / names.RESULT_NAME).read_text(encoding="utf-8") == (
        "3\n" if timeout else "0\n"
    )
    fields = Path(receipt_path(target)).read_text(encoding="utf-8").split()
    assert fields[1] == "300"
    elapsed = int(fields[0]) / 1_000_000
    assert (1 <= elapsed < 2) if timeout else (0.2 <= elapsed < 1)
    if timeout:
        assert Path(timeout_path(target)).read_text(encoding="utf-8") == "timeout\n"
        assert "CHECK STOPPED AT ITS BUDGET" in Path(names.log_path(target)).read_text(
            encoding="utf-8"
        )
        # The initial receipt precedes the grace spent on the TERM-ignoring child.
        assert (tmp_path / names.RESULT_NAME).stat().st_mtime - Path(
            timeout_path(target)
        ).stat().st_mtime >= 0.8
        # The stop ran inside the unit's stop grace, which a loaded node can
        # spend before a transcript is read (fleet job 0bd525e6, MCPs board
        # task 61dd2bd4), so it wrote no stop line into the transcript.
        assert STOP_PHASES_MARKER not in Path(log).read_text(encoding="utf-8")
        # Its phases are read off its own phase lines: install by its ended
        # line, and check, still running, from its started line's instant to
        # the stop's, both whole seconds of wall clock (`date +%s`,
        # phase_markers.sh_phase_lines and lane_budget.stopping_script). Those
        # floors are not the receipt's microseconds: a lane of 1.004 s read
        # 0 + 0 in fleet job a9d25a40 (board task c2d2b096), so each phase is
        # held to its own stamps, worked here with datetime, not to elapsed.
        # The settle's tail read prints them, after the unit is gone.
        tail_script = tmp_path / "tail.sh"
        tail_script.write_text(log_tail_script(target, LOG_TAIL_LINES), encoding="utf-8")
        read = subprocess.run(
            [*SH_INVOCATION, str(tail_script)],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert read.returncode == 0, read.stderr
        transcript = read.stdout
        summary = read_run_summary(transcript)
        assert summary["stores"] == "install:built,build:seeded"
        phases = phase_seconds(summary)
        install_ended = re.compile(r"^fleet-phase install ended \S+ after (\d+) s", re.M)
        installed = [f"{line.group(1)}" for line in install_ended.finditer(transcript)]
        assert (summary["generation"], summary["began"]) == (UNREAD, UNREAD)
        assert [entry["phase"] for entry in phases] == ["install", "check"]
        assert [phases[0]["seconds"]] == [int(seconds) for seconds in installed]
        stopped_at = int(Path(stopped_path(target)).read_text(encoding="utf-8"))
        assert phases[1]["seconds"] == stopped_at - _stamp_seconds(transcript, "check")
        # The two phases lie inside the lane's wall clock, from install's start
        # to the stop, which began after the unit left active by less than its
        # 1 s stop grace; each floor adds under a second, so neither the span
        # nor the phases in it can pass elapsed by 2 s or more.
        span = stopped_at - _stamp_seconds(transcript, "install")
        assert phases[0]["seconds"] + phases[1]["seconds"] <= span < elapsed + 2
        # A1: ExecStop captured cgroup pressure stalls before the unit cgroup went.
        stalls = read_run_pressure(transcript, (CHECK_CGROUP, EXEC_LANE_CGROUP))
        assert re.sub(r"\d+", "N", stalls) == "check:Ns-cpu/Ns-io/Ns-memory", stalls
        # A2: tail_line read prebuild.log before retire removed the stage.
        assert read_build_steps(ANSI.sub("", transcript)) == (
            "exporting-to-image:66s,runtime-base-5/9-RUN-pip:33s,internal-load-build:0s"
        )
    else:
        assert not Path(timeout_path(target)).exists()
        assert not Path(pressure_stopped_path(target)).exists()
        # A run that ended normally gains no line from its stop, so its
        # phases are read from its own summary line exactly as before.
        written = Path(log).read_text(encoding="utf-8").splitlines()
        assert [line.split(" ")[:3] for line in written] == [
            ["fleet-phase", "install", "started"],
            ["fleet-phase", "install", "ended"],
            ["fleet-phase", "check", "started"],
            ["fleet-phase", "check", "ended"],
        ]
