"""A process's whole subtree, stopped (MCPs board task 02d73619).

The walk and the freeze, TERM, grace and KILL sequence run first against a
table whose processes answer signals the way processes do, so each order of
events is named: a child forked while the tree freezes, a tree that ends on
TERM, a process that ignores TERM and one that outlives KILL. Then the real
thing: this process made the subreaper, a real tree under it holding an
orphan, a process in a session of its own with a child, and a process that
ignores TERM, all stopped by the seam itself and each reaped with the
signal that ended it. Last, one child's tree stopped on its own: its
TERM-ignoring child in a session of its own still KILLed after the root
ends, its sibling left running.
"""

from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
import time
from functools import partial

import pytest

from process_stop.process_table_linux import (
    PROC_ROOT,
    ProcessLineage,
    ProcRoot,
    lineage_of,
    read_lineage,
)
from process_stop.process_tree_stop import (
    KILL_WAIT_SECONDS,
    NO_OTHERS,
    POLL_SECONDS,
    PR_GET_CHILD_SUBREAPER,
    PR_SET_CHILD_SUBREAPER,
    STOP_GRACE_SECONDS,
    TreeStop,
    freeze,
    read_process_option,
    remembering,
    set_process_option,
    stop_descendants,
    stop_process_tree,
    stop_tree,
    subtree_rows,
    tree_rows,
)

ADOPTER = 100


def row(pid: int, parent: int) -> ProcessLineage:
    """A live process, its start a function of its pid.

    Args:
        pid: The process.
        parent: Its parent.

    Returns:
        Its lineage.
    """
    return ProcessLineage(pid=pid, parent=parent, started=pid * 10)


class Processes:
    """Processes that answer signals as Linux's do, on a clock the waits advance.

    Attributes:
        rows: The live processes by pid.
        ignores_term: Pids whose handler ignores SIGTERM.
        outlives_kill: Pids in uninterruptible sleep, which SIGKILL never ends.
        forks_when_stopped: A child each pid had forked as its SIGSTOP arrived.
        sent: Each signal delivered, as (pid, name).
        now: The monotonic clock.
    """

    def __init__(
        self,
        rows: dict[int, ProcessLineage],
        ignores_term: frozenset[int] = frozenset(),
        outlives_kill: frozenset[int] = frozenset(),
        forks_when_stopped: dict[int, ProcessLineage] | None = None,
    ) -> None:
        """Bind a process table and its explicitly chosen signal behavior."""
        self.rows = rows
        self.ignores_term = ignores_term
        self.outlives_kill = outlives_kill
        self.forks_when_stopped = {} if forks_when_stopped is None else forks_when_stopped
        self.sent: list[tuple[int, str]] = []
        self.now = 0.0

    def read(self) -> list[ProcessLineage]:
        """The live processes."""
        return list(self.rows.values())

    def send(self, target: ProcessLineage, signum: signal.Signals) -> bool:
        """Deliver a signal to a live process; one that has ended gets none."""
        if target.pid not in self.rows:
            return False
        self.sent.append((target.pid, signum.name))
        forked = self.forks_when_stopped.pop(target.pid, None)
        if signum is signal.SIGSTOP and forked is not None:
            self.rows[forked.pid] = forked
        ends = (signum is signal.SIGTERM and target.pid not in self.ignores_term) or (
            signum is signal.SIGKILL and target.pid not in self.outlives_kill
        )
        if ends:
            del self.rows[target.pid]
        return True

    def sleep(self, seconds: float) -> None:
        """Let the time pass."""
        self.now += seconds

    def clock(self) -> float:
        """The time."""
        return self.now


def stopped(processes: Processes) -> TreeStop:
    """Stop the adopter's tree among simulated processes.

    Args:
        processes: The table.

    Returns:
        What the stop came to.
    """
    return stop_tree(
        partial(tree_rows, adopter=ADOPTER, others=NO_OTHERS),
        read=processes.read,
        send=processes.send,
        sleep=processes.sleep,
        clock=processes.clock,
    )


def test_the_tree_is_the_adopter_s_children_but_the_others_and_all_below_them() -> None:
    rows = [
        row(ADOPTER, 1),
        row(101, ADOPTER),
        row(102, ADOPTER),
        row(103, 101),
        row(104, 102),
        row(105, 104),
        row(200, 1),
    ]
    assert sorted(tree_rows(rows, ADOPTER, frozenset({101}))) == [102, 104, 105]
    assert sorted(tree_rows(rows, ADOPTER, frozenset())) == [101, 102, 103, 104, 105]
    assert tree_rows(rows, 200, frozenset()) == {}


def test_a_child_forked_while_the_tree_freezes_is_frozen_too() -> None:
    processes = Processes(rows={101: row(101, ADOPTER)}, forks_when_stopped={101: row(102, 101)})
    select = partial(tree_rows, adopter=ADOPTER, others=NO_OTHERS)
    tree = freeze(select, read=processes.read, send=processes.send)
    assert sorted(tree) == [101, 102]
    assert processes.sent == [(101, "SIGSTOP"), (102, "SIGSTOP")]


def test_one_process_s_tree_is_itself_and_all_below_it_never_a_sibling() -> None:
    rows = [
        row(ADOPTER, 1),
        row(101, ADOPTER),
        row(102, ADOPTER),
        row(103, 101),
        row(104, 103),
        row(105, 102),
    ]
    assert sorted(subtree_rows(rows, row(101, ADOPTER))) == [101, 103, 104]
    assert sorted(subtree_rows(rows, row(105, 102))) == [105]
    # The pid now names a later process: not the root that was read.
    reused = ProcessLineage(pid=101, parent=ADOPTER, started=1)
    assert subtree_rows(rows, reused) == {}
    assert subtree_rows([row(ADOPTER, 1)], row(101, ADOPTER)) == {}


def test_a_remembered_process_stays_in_the_tree_after_its_parent_ends() -> None:
    select = remembering(partial(subtree_rows, root=row(101, ADOPTER)))
    assert sorted(select([row(101, ADOPTER), row(103, 101), row(104, 103)])) == [101, 103, 104]
    # The root ended: its child went to init, its grandchild with it.
    orphaned = [row(103, 1), row(104, 103), row(105, 1)]
    assert sorted(select(orphaned)) == [103, 104]
    # A later process given a member's pid is not the member.
    assert select([ProcessLineage(pid=103, parent=1, started=7)]) == {}
    assert select([]) == {}


def test_a_stop_of_one_tree_ignores_term_escapes_and_never_touches_a_sibling() -> None:
    processes = Processes(
        rows={101: row(101, ADOPTER), 102: row(102, ADOPTER), 103: row(103, 101)},
        ignores_term=frozenset({103}),
    )
    stop = stop_tree(
        partial(subtree_rows, root=row(101, ADOPTER)),
        read=processes.read,
        send=processes.send,
        sleep=processes.sleep,
        clock=processes.clock,
    )
    assert stop == TreeStop(stopped=2, survivors=())
    assert [pid for pid, _ in processes.sent if pid == 102] == []
    assert processes.sent[-2:] == [(103, "SIGSTOP"), (103, "SIGKILL")]
    assert sorted(processes.rows) == [102]


def test_a_tree_that_ends_on_term_is_never_sent_kill_nor_waited_for() -> None:
    processes = Processes(rows={101: row(101, ADOPTER), 102: row(102, 101)})
    assert stopped(processes) == TreeStop(stopped=2, survivors=())
    assert processes.sent == [
        (101, "SIGSTOP"),
        (102, "SIGSTOP"),
        (101, "SIGTERM"),
        (102, "SIGTERM"),
    ]
    assert processes.now == 0.0


def test_a_process_ignoring_term_is_given_the_grace_then_frozen_and_killed() -> None:
    processes = Processes(rows={101: row(101, ADOPTER)}, ignores_term=frozenset({101}))
    assert stopped(processes) == TreeStop(stopped=1, survivors=())
    assert processes.sent == [
        (101, "SIGSTOP"),
        (101, "SIGTERM"),
        (101, "SIGCONT"),
        (101, "SIGSTOP"),
        (101, "SIGKILL"),
    ]
    assert STOP_GRACE_SECONDS <= processes.now <= STOP_GRACE_SECONDS + 2 * POLL_SECONDS


def test_a_process_outliving_kill_is_named_a_survivor_once_the_kill_wait_ends() -> None:
    processes = Processes(
        rows={101: row(101, ADOPTER), 102: row(102, ADOPTER)},
        ignores_term=frozenset({101}),
        outlives_kill=frozenset({101}),
    )
    assert stopped(processes) == TreeStop(stopped=2, survivors=(101,))
    kills = [pid for pid, name in processes.sent if name == "SIGKILL"]
    assert set(kills) == {101}
    assert len(kills) >= KILL_WAIT_SECONDS / POLL_SECONDS - 1
    assert processes.now >= STOP_GRACE_SECONDS + KILL_WAIT_SECONDS


def test_the_kernel_s_refusal_of_an_option_is_raised_with_its_errno() -> None:
    with pytest.raises(OSError, match=r"prctl\(-1, 0\): Invalid argument") as refused:
        set_process_option(-1, 0)
    assert refused.value.errno == errno.EINVAL


@pytest.mark.usefixtures("subreaper_undone")
def test_an_option_read_back_is_the_value_the_kernel_holds() -> None:
    # prctl(2): PR_GET_CHILD_SUBREAPER writes 1 for a subreaper, else 0.
    set_process_option(PR_SET_CHILD_SUBREAPER, 0)
    assert read_process_option(PR_GET_CHILD_SUBREAPER) == 0
    set_process_option(PR_SET_CHILD_SUBREAPER, 1)
    assert read_process_option(PR_GET_CHILD_SUBREAPER) == 1


def test_the_kernel_s_refusal_of_a_read_is_raised_with_its_errno() -> None:
    with pytest.raises(OSError, match=r"prctl\(-1\): Invalid argument") as refused:
        read_process_option(-1)
    assert refused.value.errno == errno.EINVAL


def read_line(descriptor: int) -> str:
    """Read one line a child writes to a pipe, waiting for it.

    Args:
        descriptor: The pipe's reading end.

    Returns:
        The line, its newline kept.
    """
    said = b""
    while not said.endswith(b"\n"):
        byte = os.read(descriptor, 1)
        assert byte != b"", f"the writer closed the pipe after {said!r}"
        said += byte
    return said.decode("utf-8")


IGNORES_TERM = (
    "import signal, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "print('ready', flush=True)\n"
    "time.sleep(60)\n"
)


@pytest.mark.usefixtures("subreaper")
def test_a_real_tree_is_stopped_whole_orphans_sessions_and_term_ignorers_included() -> None:
    table = ProcRoot(PROC_ROOT)
    assert tree_rows(read_lineage(table), os.getpid(), frozenset()) == {}
    # sh starts sleep and ends, so the sleep's parent ends under it.
    orphaning = subprocess.run(
        ["sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    orphan = int(orphaning.stdout)
    adopted = lineage_of(table, orphan)
    assert adopted is not None and adopted.pid == orphan and adopted.parent == os.getpid()
    assert adopted.parent == os.getpid()
    session_said, session_writes = os.pipe()
    ignorer_said, ignorer_writes = os.pipe()
    with (
        subprocess.Popen(
            ["setsid", "sh", "-c", "sleep 60 >/dev/null 2>&1 & echo $!; exec sleep 61"],
            stdout=session_writes,
        ) as session,
        subprocess.Popen([sys.executable, "-c", IGNORES_TERM], stdout=ignorer_writes) as ignorer,
    ):
        os.close(session_writes)
        os.close(ignorer_writes)
        grandchild = int(read_line(session_said))
        assert read_line(ignorer_said) == "ready\n"
        assert os.getsid(session.pid) == session.pid != os.getsid(0)
        began = time.monotonic()
        stop = stop_descendants()
        took = time.monotonic() - began
        assert stop == TreeStop(stopped=4, survivors=())
        assert took >= STOP_GRACE_SECONDS
        assert ignorer.wait(timeout=10) == -signal.SIGKILL
        assert session.wait(timeout=10) == -signal.SIGTERM
    os.close(session_said)
    os.close(ignorer_said)
    for pid in (orphan, grandchild):
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == -signal.SIGTERM
    assert tree_rows(read_lineage(table), os.getpid(), frozenset()) == {}


#: A root that starts a TERM-ignoring child in a session of its own, says
#: that child's pid, and waits.
ROOT_WITH_ESCAPER = (
    "import subprocess, sys, time\n"
    f"child = subprocess.Popen([sys.executable, '-c', {IGNORES_TERM!r}], start_new_session=True)\n"
    "print(child.pid, flush=True)\n"
    "time.sleep(60)\n"
)


def test_a_real_child_s_tree_is_stopped_whole_and_its_sibling_left_running() -> None:
    # This process is no subreaper, so the root's child goes to init when the
    # root ends on TERM; the stop remembers it, and its KILL still ends it.
    table = ProcRoot(PROC_ROOT)
    said, writes = os.pipe()
    with (
        subprocess.Popen([sys.executable, "-c", ROOT_WITH_ESCAPER], stdout=writes) as root,
        subprocess.Popen(["sleep", "60"]) as sibling,
    ):
        os.close(writes)
        lines = sorted([read_line(said), read_line(said)])
        assert lines[-1] == "ready\n"
        escaper = int(lines[0])
        assert os.getsid(escaper) != os.getsid(root.pid)
        began = time.monotonic()
        stop = stop_process_tree(root.pid)
        took = time.monotonic() - began
        sibling_status = sibling.poll()
        sibling.kill()
        escaper_after = lineage_of(table, escaper)
        assert stop == TreeStop(stopped=2, survivors=())
        assert took >= STOP_GRACE_SECONDS
        assert root.wait(timeout=10) == -signal.SIGTERM
        assert escaper_after is None
        assert sibling_status is None
    os.close(said)


def test_a_child_already_ended_has_no_tree_to_stop() -> None:
    with subprocess.Popen([sys.executable, "-c", "pass"]) as ended:
        assert ended.wait(timeout=10) == 0
        assert stop_process_tree(ended.pid) == TreeStop(stopped=0, survivors=())


def test_stop_process_tree_honours_a_caller_grace_seconds() -> None:
    table = ProcRoot(PROC_ROOT)
    said, writes = os.pipe()
    with subprocess.Popen([sys.executable, "-c", ROOT_WITH_ESCAPER], stdout=writes) as root:
        os.close(writes)
        lines = sorted([read_line(said), read_line(said)])
        assert lines[-1] == "ready\n"
        escaper = int(lines[0])
        began = time.monotonic()
        stop = stop_process_tree(root.pid, grace_seconds=0.3)
        took = time.monotonic() - began
        escaper_after = lineage_of(table, escaper)
        assert stop == TreeStop(stopped=2, survivors=())
        assert took < STOP_GRACE_SECONDS
        assert root.wait(timeout=10) == -signal.SIGTERM
        assert escaper_after is None
    os.close(said)
