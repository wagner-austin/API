"""Each live process's parent and start, and one signal to exactly one process.

MCPs board task 02d73619. The reader runs against stat files written as the
kernel writes them, under a real directory, and against the real /proc,
where a process started here is found as this process's child. The signal
is sent to real processes: delivered to the one a row names, and refused
for a row whose start a pid no longer holds, for a pid already reaped, and
for a process reaped between the start's reading and the signal.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Final, NamedTuple

import pytest

from process_stop.process_table_linux import (
    PARENT_FIELD_AFTER_COMMAND,
    PROC_ROOT,
    START_FIELD_AFTER_COMMAND,
    STATE_FIELD_AFTER_COMMAND,
    ZOMBIE_STATE,
    ProcessLineage,
    ProcRoot,
    lineage_of,
    own_children,
    read_lineage,
    reap_ended_children,
    signal_lineage,
)

#: The seventeen fields proc(5) puts between ``ppid`` (field 4) and
#: ``starttime`` (field 22): pgrp through itrealvalue.
MIDDLE: Final[str] = " ".join(str(70 + index) for index in range(17))


def write_stat(root: Path, pid: int, command: str, state: str, parent: int, ticks: int) -> None:
    """Write one ``<pid>/stat`` as proc(5) lays it out.

    Args:
        root: The table's root.
        pid: The process.
        command: Its command, which may hold spaces and parentheses.
        state: Its state letter.
        parent: Its parent's pid.
        ticks: Its start, in clock ticks since boot.
    """
    (root / str(pid)).mkdir()
    (root / str(pid) / "stat").write_text(
        f"{pid} ({command}) {state} {parent} {MIDDLE} {ticks} 0 0 0\n", encoding="utf-8"
    )


def test_the_field_positions_are_proc_5_s() -> None:
    # proc(5): state is field 3, ppid field 4, starttime field 22, counted
    # from 1 with pid and comm first, so after comm they sit at 0, 1, 19.
    assert (STATE_FIELD_AFTER_COMMAND, PARENT_FIELD_AFTER_COMMAND) == (0, 1)
    assert START_FIELD_AFTER_COMMAND == 19
    assert ZOMBIE_STATE == "Z"


def test_a_stat_line_gives_the_parent_and_start_past_a_command_holding_parentheses(
    tmp_path: Path,
) -> None:
    write_stat(tmp_path, 41, "make) (S 9", "S", 7, 9000)
    assert lineage_of(ProcRoot(tmp_path), 41) == ProcessLineage(pid=41, parent=7, started=9000)


def test_a_zombie_and_a_pid_with_no_stat_have_no_lineage(tmp_path: Path) -> None:
    write_stat(tmp_path, 41, "sleep", ZOMBIE_STATE, 7, 9000)
    assert lineage_of(ProcRoot(tmp_path), 41) is None
    assert lineage_of(ProcRoot(tmp_path), 42) is None


def test_the_table_is_read_in_numeric_pid_order_skipping_the_dead_and_the_unnumbered(
    tmp_path: Path,
) -> None:
    write_stat(tmp_path, 12, "make", "S", 3, 200)
    write_stat(tmp_path, 3, "bash", "R", 1, 100)
    write_stat(tmp_path, 41, "sleep", ZOMBIE_STATE, 12, 300)
    (tmp_path / "55").mkdir()  # ended between the listing and its stat
    (tmp_path / "self").mkdir()
    (tmp_path / "stat").write_text("btime 1\n", encoding="utf-8")
    assert read_lineage(ProcRoot(tmp_path)) == (
        ProcessLineage(pid=3, parent=1, started=100),
        ProcessLineage(pid=12, parent=3, started=200),
    )


class ReapingTable(NamedTuple):
    """The real /proc, which reaps a child once its stat has been read.

    So the child ends exactly between :func:`signal_lineage` reading its
    start and sending its signal, the race the kernel answers with ESRCH.
    """

    child: subprocess.Popen[bytes]
    real: ProcRoot

    def names(self) -> list[str]:
        """The real table's entries."""
        return self.real.names()

    def link(self, relative: str) -> str:
        """A real link's target."""
        return self.real.link(relative)

    def text(self, relative: str) -> str:
        """A real file's text; the child's stat kills and reaps it after reading."""
        answer = self.real.text(relative)
        if relative == f"{self.child.pid}/stat":
            os.kill(self.child.pid, signal.SIGKILL)
            self.child.wait(timeout=10)
        return answer


def test_a_real_child_is_found_under_this_process_and_signalled_exactly() -> None:
    table = ProcRoot(PROC_ROOT)
    child = subprocess.Popen(["sleep", "30"])
    row = lineage_of(table, child.pid)
    assert row is not None and row.pid == child.pid and row.parent == os.getpid()
    assert row.parent == os.getpid()
    assert row in read_lineage(table)
    assert signal_lineage(table, row, signal.SIGTERM) is True
    assert child.wait(timeout=10) == -signal.SIGTERM


def test_a_real_child_s_working_directory_link_is_read_as_the_kernel_spells_it(
    tmp_path: Path,
) -> None:
    table = ProcRoot(PROC_ROOT)
    child = subprocess.Popen(["sleep", "30"], cwd=tmp_path)
    try:
        assert table.link(f"{child.pid}/cwd") == str(tmp_path.resolve())
    finally:
        child.kill()
        child.wait(timeout=10)
    with pytest.raises(FileNotFoundError):
        table.link(f"{child.pid}/cwd")


def test_a_row_whose_start_the_pid_no_longer_holds_is_not_signalled() -> None:
    table = ProcRoot(PROC_ROOT)
    child = subprocess.Popen(["sleep", "30"])
    row = lineage_of(table, child.pid)
    assert row is not None and row.pid == child.pid and row.parent == os.getpid()
    later = ProcessLineage(pid=row.pid, parent=row.parent, started=row.started + 1)
    assert signal_lineage(table, later, signal.SIGTERM) is False
    assert child.poll() is None
    os.kill(child.pid, signal.SIGKILL)
    assert child.wait(timeout=10) == -signal.SIGKILL


def test_a_reaped_pid_and_a_zombie_are_not_signalled() -> None:
    table = ProcRoot(PROC_ROOT)
    child = subprocess.Popen(["sleep", "30"])
    row = lineage_of(table, child.pid)
    assert row is not None and row.pid == child.pid and row.parent == os.getpid()
    os.kill(child.pid, signal.SIGKILL)
    os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)  # ended, not reaped
    assert signal_lineage(table, row, signal.SIGTERM) is False
    assert child.wait(timeout=10) == -signal.SIGKILL
    assert signal_lineage(table, row, signal.SIGTERM) is False


def test_a_process_reaped_between_its_reading_and_its_signal_is_not_signalled() -> None:
    child = subprocess.Popen(["sleep", "30"])
    row = lineage_of(ProcRoot(PROC_ROOT), child.pid)
    assert row is not None and row.pid == child.pid and row.parent == os.getpid()
    reaping = ReapingTable(child=child, real=ProcRoot(PROC_ROOT))
    assert signal_lineage(reaping, row, signal.SIGTERM) is False
    assert child.poll() == -signal.SIGKILL


def test_this_process_s_own_children_are_read_from_the_kernel_and_a_reaped_one_leaves() -> None:
    first = subprocess.Popen(["sleep", "30"])
    second = subprocess.Popen(["sleep", "30"])
    assert {first.pid, second.pid} <= own_children()
    os.kill(first.pid, signal.SIGKILL)
    assert first.wait(timeout=10) == -signal.SIGKILL
    assert first.pid not in own_children()
    assert second.pid in own_children()
    os.kill(second.pid, signal.SIGKILL)
    assert second.wait(timeout=10) == -signal.SIGKILL


def test_reaping_is_limited_to_owned_ended_children() -> None:
    """An existing caller's child retains its wait status; a still-live child is not waited on.

    Moved here from packages/maketools' test_publish_cancellation.py with the
    function it tests (board task 420bd766 wrote it).
    """
    with subprocess.Popen([sys.executable, "-c", "import signal; signal.pause()"]) as live:
        try:
            reap_ended_children(frozenset((live.pid, os.getpid())))
            live_before = lineage_of(ProcRoot(PROC_ROOT), live.pid)
            assert (
                live_before is not None
                and live_before.pid == live.pid
                and live_before.parent == os.getpid()
            )
            with subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"]) as ended:
                until = time.monotonic() + 10
                while (
                    lineage_of(ProcRoot(PROC_ROOT), ended.pid) is not None
                    and time.monotonic() < until
                ):
                    time.sleep(0.01)
                assert lineage_of(ProcRoot(PROC_ROOT), ended.pid) is None
                reap_ended_children(frozenset((ended.pid,)))
                with pytest.raises(ChildProcessError):
                    os.waitpid(ended.pid, os.WNOHANG)
            live_after = lineage_of(ProcRoot(PROC_ROOT), live.pid)
            assert live_after == live_before
        finally:
            live.terminate()
        assert live.wait(timeout=10) == -signal.SIGTERM
