"""The actual system manager calls the generated budget callbacks on normal exit and timeout."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from uuid import uuid4

import pytest

from fleet.core import names
from fleet.core.dialect import PROLOGUE
from fleet.core.lane_budget import receipt_path, stopping_script, timeout_path
from fleet.core.linux_unit_end import unit_end_script


@pytest.mark.host_linux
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
    build = tmp_path / "build.sh"
    build.write_text(
        "set -eu\nsleep 0.1\n"
        + ("trap '' TERM\nsleep 30\n" if timeout else "sleep 0.1\n")
        + f"printf '0\\n' > '{tmp_path / names.RESULT_NAME}'\n",
        encoding="utf-8",
    )
    run = subprocess.run(
        [
            "sudo",
            "-n",
            "systemd-run",
            "--quiet",
            "--wait",
            "--collect",
            f"--unit={unit}",
            f"--uid={os.getuid()}",
            f"--gid={os.getgid()}",
            "--property=RuntimeMaxSec=1",
            "--property=TimeoutStopSec=1",
            f"--property=ExecStop=/bin/sh {stopping}",
            f"--property=ExecStopPost=/bin/sh {ended}",
            "--",
            "/bin/sh",
            str(build),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert run.returncode == (1 if timeout else 0), run.stderr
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
    else:
        assert not Path(timeout_path(target)).exists()
