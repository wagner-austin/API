"""A process's whole subtree, stopped: what a check left running at its budget.

MCPs board task 02d73619.

:func:`maketools._test_hooks.default_maketools_hooks` installs
:func:`become_subreaper` and :func:`stop_descendants` as seams;
:mod:`maketools.check_deadline` calls them when a required check reaches its
budget still running.

WHO IS IN THE TREE. :func:`become_subreaper` makes this process the child
subreaper (``prctl(PR_SET_CHILD_SUBREAPER)``) before the check starts any
child, so a process whose parent ends is re-parented here rather than to
init, and a descendant that left the session (``setsid``, as API's test
launcher runs its suite) keeps its parent: every process the check started,
however far down, keeps a parent chain that reaches this one. Killing make's
process group would miss both. :func:`stop_tree` stops each child of the
adopter but the ``others`` it is told to leave, and every descendant of
theirs, re-reading the table on every pass, so a process re-parented to the
adopter while it works is stopped too. :func:`stop_descendants` is the seam:
the adopter is this process and it leaves nothing out, because a check
runner runs nothing but its check while it holds one.

HOW. A stopped process cannot fork, so the tree is frozen first: SIGSTOP to
each process found, again until a pass finds none it has not stopped. Each
is then sent SIGTERM and SIGCONT, so each runs its own handler (make names
its interrupted recipe, a test runner tears down), and whatever is still
alive :data:`STOP_GRACE_SECONDS` later is frozen again and sent SIGKILL,
until none is left or :data:`KILL_WAIT_SECONDS` have passed. Every signal
goes through :func:`maketools.process_table_linux.signal_lineage`, so a pid
the kernel has given to a later process is never signalled.

WHAT IT CANNOT STOP. A process in uninterruptible sleep holds off even
SIGKILL until its I/O returns; one still alive when the wait ends is named
in :attr:`TreeStop.survivors`, never left out of the answer.
"""

from __future__ import annotations

import ctypes
import os
import signal
import time
from collections.abc import Callable, Sequence
from functools import partial
from typing import Final, NamedTuple, Protocol

from .process_table_linux import (
    PROC_ROOT,
    ProcessLineage,
    ProcRoot,
    read_lineage,
    signal_lineage,
)

#: ``prctl``'s option that makes the caller the child subreaper
#: (``linux/prctl.h``).
PR_SET_CHILD_SUBREAPER: Final[int] = 36

#: How long the tree has to end after SIGTERM before SIGKILL is sent.
STOP_GRACE_SECONDS: Final[float] = 5.0

#: How long SIGKILL is resent to what is still alive before the stop ends.
KILL_WAIT_SECONDS: Final[float] = 5.0

#: Seconds between two readings of the table while the tree ends.
POLL_SECONDS: Final[float] = 0.1


class TreeStop(NamedTuple):
    """What stopping a tree came to.

    Attributes:
        stopped: How many processes were sent a signal.
        survivors: The pids still alive when the SIGKILL wait ended, in
            pid order; empty when the whole tree ended.
    """

    stopped: int
    survivors: tuple[int, ...]


class _Prctl(Protocol):
    """libc's ``prctl``, as this module calls it."""

    def __call__(self, option: int, arg2: int, arg3: int, arg4: int, arg5: int, /) -> int:
        """Ask the kernel; 0 when it agreed, -1 with ``errno`` set when not."""


def set_process_option(option: int, value: int) -> None:
    """Set one of this process's ``prctl`` options.

    Args:
        option: The option, as ``linux/prctl.h`` numbers it.
        value: Its value.

    Raises:
        OSError: When the kernel refuses, carrying its errno and the option.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    prctl: _Prctl = libc.prctl
    if prctl(option, value, 0, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"prctl({option}, {value}): {os.strerror(code)}")


def become_subreaper() -> None:
    """Make this process the child subreaper, so the orphans of what it starts stay its own.

    Raises:
        OSError: When the kernel refuses, carrying its errno.
    """
    set_process_option(PR_SET_CHILD_SUBREAPER, 1)


def tree_rows(
    rows: Sequence[ProcessLineage], adopter: int, others: frozenset[int]
) -> dict[int, ProcessLineage]:
    """The live processes in the tree: the adopter's children but the others, and theirs.

    Args:
        rows: Every live process's lineage.
        adopter: The process whose children are stopped.
        others: Children of the adopter to leave alone, with their descendants.

    Returns:
        The tree's rows, keyed by pid.
    """
    children: dict[int, list[ProcessLineage]] = {}
    for row in rows:
        children.setdefault(row.parent, []).append(row)
    # Each row names one parent, so a process is reached by one path only.
    pending = [row for row in children.get(adopter, []) if row.pid not in others]
    found: dict[int, ProcessLineage] = {}
    while pending:
        row = pending.pop()
        found[row.pid] = row
        pending.extend(children.get(row.pid, []))
    return found


def freeze(
    adopter: int,
    others: frozenset[int],
    *,
    read: Callable[[], Sequence[ProcessLineage]],
    send: Callable[[ProcessLineage, signal.Signals], bool],
) -> dict[int, ProcessLineage]:
    """SIGSTOP the tree until a pass finds no process it has not stopped.

    Args:
        adopter: The process whose children are stopped.
        others: Children of the adopter to leave alone.
        read: Every live process's lineage.
        send: Sends one signal to exactly one process, True when it was sent.

    Returns:
        The tree as the last pass found it, every process in it stopped.
    """
    held: set[tuple[int, int]] = set()
    while True:
        tree = tree_rows(read(), adopter, others)
        fresh = [row for row in tree.values() if (row.pid, row.started) not in held]
        if not fresh:
            return tree
        for row in fresh:
            send(row, signal.SIGSTOP)
            held.add((row.pid, row.started))


def stop_tree(
    adopter: int,
    others: frozenset[int],
    *,
    read: Callable[[], Sequence[ProcessLineage]],
    send: Callable[[ProcessLineage, signal.Signals], bool],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> TreeStop:
    """Stop the tree: freeze it, TERM it, then KILL what outlives the grace.

    Args:
        adopter: The process whose children are stopped.
        others: Children of the adopter to leave alone.
        read: Every live process's lineage.
        send: Sends one signal to exactly one process, True when it was sent.
        sleep: Waits between readings.
        clock: Monotonic seconds.

    Returns:
        How many processes were signalled, and any still alive at the end.
    """
    signalled: set[tuple[int, int]] = set()
    for row in freeze(adopter, others, read=read, send=send).values():
        send(row, signal.SIGTERM)
        send(row, signal.SIGCONT)
        signalled.add((row.pid, row.started))
    graced = clock() + STOP_GRACE_SECONDS
    while tree_rows(read(), adopter, others) and clock() < graced:
        sleep(POLL_SECONDS)
    ends = clock() + KILL_WAIT_SECONDS
    alive = tree_rows(read(), adopter, others)
    while alive and clock() < ends:
        for row in freeze(adopter, others, read=read, send=send).values():
            send(row, signal.SIGKILL)
            signalled.add((row.pid, row.started))
        sleep(POLL_SECONDS)
        alive = tree_rows(read(), adopter, others)
    return TreeStop(stopped=len(signalled), survivors=tuple(sorted(alive)))


def stop_descendants() -> TreeStop:
    """Stop every process this one started, however far down: the ``stop_descendants`` seam.

    Returns:
        What the stop came to.
    """
    table = ProcRoot(PROC_ROOT)
    return stop_tree(
        os.getpid(),
        frozenset(),
        read=partial(read_lineage, table),
        send=partial(signal_lineage, table),
        sleep=time.sleep,
        clock=time.monotonic,
    )


__all__: Final[list[str]] = [
    "KILL_WAIT_SECONDS",
    "POLL_SECONDS",
    "PR_SET_CHILD_SUBREAPER",
    "STOP_GRACE_SECONDS",
    "TreeStop",
    "become_subreaper",
    "freeze",
    "set_process_option",
    "stop_descendants",
    "stop_tree",
    "tree_rows",
]
