"""A check's command run as the reaper of its own tree (MCPs board task 02d73619).

Fleet job e1af615e (lavender, MCPs 224639f7) failed two session-audit cases
once the check's process was the subreaper: a detached process a case killed
stayed in the process table as that process's unreaped zombie. The failure
is reproduced first with nothing but a real subreaper and a real orphan,
then the same command run reaped through the real launcher sees its orphan
gone. The rest runs :func:`run_reaped` in this process, as the launcher
does: its exit, a signal's death, SIGINT and SIGTERM left to the command,
and the refusals; then the launcher itself, in this process and as
``__main__``, and the source root it puts on the path.
"""

from __future__ import annotations

import os
import runpy
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import reaped
from _subreaper import REAPED
from process_stop.child_reaper import (
    REAPER_FILE,
    SHELL_SIGNAL_BASE,
    ReapedUsageError,
    exit_code_of,
    reaped_argv,
    run_reaped,
)

#: A command that leaves an orphan, kills it, and waits up to two seconds
#: for it to leave the process table: exit 3 when it did, exit 9 when it
#: stayed, as session-audit's case waits. It prints the orphan's pid first.
ORPHAN_KILLED = (
    'orphan=$(sh -c "sleep 60 >/dev/null 2>&1 & echo \\$!"); echo "$orphan"; kill "$orphan"; '
    "tries=0; "
    'while [ -e "/proc/$orphan" ]; do '
    'tries=$((tries + 1)); [ "$tries" -gt 40 ] && exit 9; sleep 0.05; '
    "done; exit 3"
)

#: The status codes of :func:`os.waitstatus_to_exitcode`'s encoding, from
#: wait(2): an exit code in the second byte, or the signal in the low seven
#: bits with 0x80 set when it dumped core.
CORE_DUMPED = 0x80


def test_the_argv_runs_the_launcher_beside_this_package() -> None:
    assert reaped_argv(("make", "_check-unbudgeted")) == (*REAPED, "make", "_check-unbudgeted")
    assert Path(REAPED[1]) == REAPER_FILE
    assert REAPER_FILE.is_file()


def test_an_exit_is_answered_as_itself_and_a_signal_as_a_shell_answers_it() -> None:
    for code in range(256):
        assert exit_code_of(code << 8) == code
    for number in range(1, 32):
        assert exit_code_of(number) == SHELL_SIGNAL_BASE + number
        assert exit_code_of(number | CORE_DUMPED) == SHELL_SIGNAL_BASE + number
    assert exit_code_of(signal.SIGTERM) == 143


@pytest.mark.usefixtures("subreaper")
def test_a_subreaper_s_killed_orphan_stays_a_zombie_unless_the_command_runs_reaped() -> None:
    # The failure: this process adopts the orphan and, blocked waiting for
    # its own child, never reaps it, so it never leaves the table.
    held = subprocess.run(
        ["sh", "-c", ORPHAN_KILLED], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert held.returncode == 9
    _, status = os.waitpid(int(held.stdout), 0)
    assert os.waitstatus_to_exitcode(status) == -signal.SIGTERM
    # The same command reaped, through the real launcher, with nothing of
    # this suite's path in its environment: the launcher finds the package.
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    reaped_run = subprocess.run(
        reaped_argv(["sh", "-c", ORPHAN_KILLED]),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        check=False,
    )
    assert reaped_run.returncode == 3, reaped_run.stderr
    assert not Path(f"/proc/{int(reaped_run.stdout)}").exists()
    signalled = subprocess.run(
        reaped_argv(["sh", "-c", "kill -TERM $$"]), env=environment, check=False
    )
    assert signalled.returncode == 143


@pytest.mark.usefixtures("subreaper_undone")
def test_the_command_s_orphans_are_reaped_as_they_end_and_its_exit_answered(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    code = run_reaped(
        ["sh", "-c", ORPHAN_KILLED], working_directory=tmp_path, environment=os.environ
    )
    assert code == 3
    assert not Path(f"/proc/{int(capfd.readouterr().out)}").exists()


@pytest.mark.usefixtures("subreaper_undone")
def test_sigint_and_sigterm_are_left_to_the_command_and_the_handlers_put_back(
    tmp_path: Path,
) -> None:
    interrupt = signal.getsignal(signal.SIGINT)
    terminate = signal.getsignal(signal.SIGTERM)
    code = run_reaped(
        ["sh", "-c", "kill -TERM $PPID; kill -INT $PPID; exit 4"],
        working_directory=tmp_path,
        environment=os.environ,
    )
    assert code == 4
    assert signal.getsignal(signal.SIGINT) is interrupt
    assert signal.getsignal(signal.SIGTERM) is terminate


@pytest.mark.usefixtures("subreaper_undone")
def test_a_command_a_signal_ends_starts_with_the_signal_at_its_default(tmp_path: Path) -> None:
    code = run_reaped(
        ["sh", "-c", "kill -TERM $$; exit 0"], working_directory=tmp_path, environment=os.environ
    )
    assert code == 143


def test_no_command_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ReapedUsageError, match=f"reaped: expected a command to run in {tmp_path}"):
        run_reaped([], working_directory=tmp_path, environment=os.environ)


@pytest.mark.usefixtures("subreaper_undone")
def test_a_command_on_no_path_directory_is_raised_and_the_handlers_put_back(
    tmp_path: Path,
) -> None:
    terminate = signal.getsignal(signal.SIGTERM)
    with pytest.raises(FileNotFoundError):
        run_reaped(["no-such-command-02d73619"], working_directory=tmp_path, environment=os.environ)
    assert signal.getsignal(signal.SIGTERM) is terminate


@pytest.mark.usefixtures("subreaper_undone")
def test_the_launcher_runs_the_rest_of_its_line_reaped() -> None:
    assert reaped.main(["sh", "-c", "exit 5"]) == 5


@pytest.mark.usefixtures("subreaper_undone")
def test_the_launcher_s_main_guard_exits_with_the_command_s_code() -> None:
    # Run as __main__ the launcher reads its command from sys.argv, so the
    # line it would be started with is arranged and the suite's restored.
    saved = list(sys.argv)
    sys.argv[:] = [str(REAPER_FILE), "sh", "-c", "exit 6"]
    try:
        with pytest.raises(SystemExit) as exited:
            runpy.run_path(str(REAPER_FILE), run_name="__main__")
    finally:
        sys.argv[:] = saved
    assert exited.value.code == 6


@pytest.mark.usefixtures("subreaper_undone")
def test_the_launcher_puts_the_package_source_on_the_path_when_it_is_absent() -> None:
    # The suite already has src on the path; the launcher's whole job is
    # the case where it is not, so that case is arranged and restored.
    source_root = str(reaped.SOURCE_ROOT)
    saved = list(sys.path)
    sys.path[:] = [entry for entry in sys.path if entry != source_root]
    try:
        assert reaped.main(["sh", "-c", "exit 0"]) == 0
        assert sys.path[0] == source_root
    finally:
        sys.path[:] = saved
