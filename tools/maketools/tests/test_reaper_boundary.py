"""Real API reaper command outcomes and kernel boundaries (board task e7066006)."""

from __future__ import annotations

import os
import runpy
import signal
import sys
from pathlib import Path

import pytest
from platform_core.errors import AppError

from maketools.cli import dispatch, main
from process_stop.child_reaper import REAPER_FILE, exit_code_of, reaped_argv
from process_stop.process_table_linux import PROC_ROOT, ProcRoot
from scripts import reaped


def test_wait_statuses_keep_exit_codes_and_shell_signal_codes() -> None:
    for code in range(256):
        assert exit_code_of(code << 8) == code
    assert exit_code_of(signal.SIGTERM) == 143


@pytest.mark.usefixtures("subreaper_undone")
@pytest.mark.parametrize(
    ("script", "expected"),
    [
        ("sh -c 'sleep 0.1 >/dev/null 2>&1 &' ; sleep 0.3; exit 7", 7),
        ("kill -TERM $$", 143),
        ("kill -TERM $PPID; kill -INT $PPID; exit 4", 4),
    ],
)
def test_real_cli_reaps_orphans_and_preserves_command_outcomes(script: str, expected: int) -> None:
    before = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    assert dispatch(["reaped", "sh", "-c", script]) == expected
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before
    with pytest.raises(ChildProcessError):
        os.waitpid(-1, os.WNOHANG)


def test_cli_translates_missing_command_to_its_existing_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(AppError, match="reaped: expected a command"):
        dispatch(["reaped"])
    assert main(["reaped"]) == 1
    assert capsys.readouterr().err == (
        f"MAKETOOLS_USAGE: reaped: expected a command to run in {Path.cwd()}\n"
    )


@pytest.mark.usefixtures("subreaper_undone")
def test_missing_executable_propagates_and_restores_signal_handlers() -> None:
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(FileNotFoundError):
        dispatch(["reaped", "missing-executable-e7066006"])
    assert signal.getsignal(signal.SIGTERM) is before


def test_lifted_process_table_reads_the_actual_process_directory() -> None:
    assert ProcRoot(PROC_ROOT).link(f"{os.getpid()}/cwd") == str(Path.cwd())


@pytest.mark.usefixtures("subreaper_undone")
def test_reaped_launcher_runs_command_and_inserts_source_root() -> None:
    assert reaped_argv(("make", "_check-unbudgeted")) == (
        sys.executable,
        str(REAPER_FILE),
        "make",
        "_check-unbudgeted",
    )
    assert REAPER_FILE.is_file()
    assert reaped.main(["sh", "-c", "exit 5"]) == 5
    source_root = str(reaped.SOURCE_ROOT)
    saved_path = list(sys.path)
    try:
        sys.path[:] = [entry for entry in sys.path if entry != source_root]
        assert reaped.main(["sh", "-c", "exit 8"]) == 8
        assert sys.path[0] == source_root
    finally:
        sys.path[:] = saved_path


@pytest.mark.usefixtures("subreaper_undone")
def test_reaped_launcher_main_guard_exits_with_command_code() -> None:
    saved_argv = list(sys.argv)
    sys.argv[:] = [str(REAPER_FILE), "sh", "-c", "exit 6"]
    try:
        with pytest.raises(SystemExit) as exited:
            runpy.run_path(str(REAPER_FILE), run_name="__main__")
    finally:
        sys.argv[:] = saved_argv
    assert exited.value.code == 6
