"""The actual system manager calls the generated budget callbacks on normal exit and timeout."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pytest

from fleet.contracts.check_unit import CHECK_UNIT_HELPER
from fleet.core import names
from fleet.core.dialect import PROLOGUE
from fleet.core.lane_budget import receipt_path, stopping_script, timeout_path
from fleet.core.linux_unit_end import unit_end_script
from fleet.core.phase_markers import sh_phase_lines
from fleet.core.run_summary import UNREAD, phase_seconds, read_run_summary


# The ordinary fleet suite runs as the fleet account. The host_linux lane
# runs as execdocker, which deliberately cannot invoke this sudo helper.
@pytest.mark.parametrize("timeout", [False, True])
def test_native_manager_retains_whole_elapsed_and_timeout_before_cleanup(
    tmp_path: Path, timeout: bool
) -> None:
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
    build.write_text(
        "\n".join(
            [
                "set -eu",
                *sh_phase_lines(phase="install", command="sleep 0.1", log=log),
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
        # Its phases are read off its own phase lines: install by its ended
        # line, and check, still running, up to the stop; together they are
        # the lane the manager charged, to the whole second either rounds to.
        transcript = Path(log).read_text(encoding="utf-8")
        summary = read_run_summary(transcript)
        phases = phase_seconds(summary)
        install_ended = re.compile(r"^fleet-phase install ended \S+ after (\d+) s", re.M)
        installed = [f"{line.group(1)}" for line in install_ended.finditer(transcript)]
        assert (summary["generation"], summary["began"]) == (UNREAD, UNREAD)
        assert [entry["phase"] for entry in phases] == ["install", "check"]
        assert [phases[0]["seconds"]] == [int(seconds) for seconds in installed]
        assert abs(phases[0]["seconds"] + phases[1]["seconds"] - elapsed) <= 1
    else:
        assert not Path(timeout_path(target)).exists()
        # A run that ended normally gains no line from its stop, so its
        # phases are read from its own summary line exactly as before.
        transcript = Path(log).read_text(encoding="utf-8").splitlines()
        assert [line.split(" ")[:3] for line in transcript] == [
            ["fleet-phase", "install", "started"],
            ["fleet-phase", "install", "ended"],
            ["fleet-phase", "check", "started"],
            ["fleet-phase", "check", "ended"],
        ]
