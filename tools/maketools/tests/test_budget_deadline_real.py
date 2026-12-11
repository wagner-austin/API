"""The API check's live deadline owns its real process tree (board task e7066006).

Only the timer's duration is shortened: make, the launcher, detached descendants,
signals and receipt are real. The pre-deadline implementation ignores that timer
seam and returns success after the late marker has been written.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from corvis_stdlib.check_budget import OVER_BUDGET_EXIT_CODE, WHOLE_CHECK_SPLIT
from maketools import _test_hooks

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]
RECEIPT = (
    "CHECK STOPPED AT ITS BUDGET: deadline-fixture was still running when its 300s "
    "budget was spent, so it fails and every process it started is being stopped."
)

RUNNER = """
import sys
import threading
from pathlib import Path
from maketools import _test_hooks
from maketools.budget_run import run_check_budget

def short_timer(seconds, action):
    assert seconds == 300
    timer = threading.Timer(1.0, action)
    timer.start()
    return timer

_test_hooks.arm_timer = short_timer
sys.exit(run_check_budget(Path.cwd(), "deadline-fixture"))
"""

CHILD = """
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

if len(sys.argv) > 1:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path("detached.pid").write_text(str(os.getpid()))
    time.sleep(20)
else:
    subprocess.Popen(
        [sys.executable, __file__, "detached"],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(3)
    Path("late.txt").write_text("missed deadline")
"""


def live(pid: int) -> bool:
    """Read whether this exact fixture pid still runs rather than awaiting reaping."""
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    return stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0] != "Z"


def run_fixture(root: Path, recipe: str) -> subprocess.CompletedProcess[str]:
    """Run the real API budget runner in an isolated interpreter and real make target."""
    (root / "Makefile").write_text("_check-unbudgeted:\n\t@" + recipe + "\n", encoding="utf-8")
    env = _test_hooks.environ()
    env["MAKEFLAGS"] = "--no-print-directory"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "libs/platform_core/src")]
    )
    return subprocess.run(
        [sys.executable, "-c", RUNNER],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )


def test_deadline_receipt_fails_and_stops_a_detached_term_ignoring_descendant(
    tmp_path: Path,
) -> None:
    (tmp_path / "child.py").write_text(CHILD, encoding="utf-8")
    pid_file = tmp_path / "detached.pid"
    try:
        done = run_fixture(tmp_path, f"{sys.executable} child.py")
        assert pid_file.is_file(), done.stdout + done.stderr
        pid = int(pid_file.read_text(encoding="utf-8"))
        assert done.returncode == OVER_BUDGET_EXIT_CODE, done.stdout + done.stderr
        assert RECEIPT in done.stdout.splitlines()
        assert not (tmp_path / "late.txt").exists()
        assert not live(pid)
        assert list((tmp_path / "runs").iterdir()) == []
    finally:
        if pid_file.is_file():
            pid = int(pid_file.read_text(encoding="utf-8"))
            if live(pid):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize(("recipe", "code"), [("true", 0), ("exit 17", 2)])
def test_real_checks_ending_before_deadline_keep_their_make_outcome(
    tmp_path: Path, recipe: str, code: int
) -> None:
    done = run_fixture(tmp_path, recipe)
    assert done.returncode == code, done.stdout + done.stderr
    seconds = int(
        done.stdout.removeprefix("CHECK BUDGET: deadline-fixture took ").split("s of ", 1)[0]
    )
    assert done.stdout == (
        f"CHECK BUDGET: deadline-fixture took {seconds}s of 300s ({WHOLE_CHECK_SPLIT}).\n"
    )
    assert "CHECK STOPPED" not in done.stdout
    assert list((tmp_path / "runs").iterdir()) == []
