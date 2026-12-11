"""A process's whole subtree, stopped: what a check left running at its budget.

MCPs board task 02d73619.

packages/maketools' ``_test_hooks.default_maketools_hooks`` installs
:func:`become_subreaper` and :func:`stop_descendants` as seams, and its
``check_deadline`` calls them when a required check reaches its budget still
running; mcp-shared-py's mutation runner and transcriber-api's subprocess
hook stop their commands here too.

WHO IS IN THE TREE. :func:`become_subreaper` makes this process the child
subreaper (``prctl(PR_SET_CHILD_SUBREAPER)``) before the check starts any
child, so a process whose parent ends is re-parented here rather than to
init, and a descendant that left the session (``setsid``, as API's test
launcher runs its suite) keeps its parent: every process the check started,
however far down, keeps a parent chain that reaches this one. Killing make's
process group would miss both. :func:`stop_tree` stops the tree a selector
picks out of the table, re-reading the table on every pass, so a process
that joins the tree while it works is stopped too. :func:`tree_rows` picks
each child of an adopter but the ``others`` it is told to leave, and every
descendant of theirs; :func:`stop_descendants` is the seam, where the
adopter is this process and it leaves nothing out, because a check runner
runs nothing but its check while it holds one. :func:`subtree_rows` picks
one process and every descendant of its; :func:`stop_process_tree` stops
one child that way, for a caller running several at once.

HOW. A stopped process cannot fork, so the tree is frozen first: SIGSTOP to
each process found, again until a pass finds none it has not stopped. Each
is then sent SIGTERM and SIGCONT, so each runs its own handler (make names
its interrupted recipe, a test runner tears down), and whatever is still
alive :data:`STOP_GRACE_SECONDS` later is frozen again and sent SIGKILL,
until none is left or :data:`KILL_WAIT_SECONDS` have passed. Every signal
goes through :func:`process_stop.process_table_linux.signal_lineage`, so a pid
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
    lineage_of,
    read_lineage,
    signal_lineage,
)

#: ``prctl``'s option that makes the caller the child subreaper
#: (``linux/prctl.h``).
PR_SET_CHILD_SUBREAPER: Final[int] = 36

#: Read the existing subreaper state before a command temporarily owns it.
PR_GET_CHILD_SUBREAPER: Final[int] = 37

#: How long the tree has to end after SIGTERM before SIGKILL is sent.
STOP_GRACE_SECONDS: Final[float] = 5.0

#: How long SIGKILL is resent to what is still alive before the stop ends.
KILL_WAIT_SECONDS: Final[float] = 5.0

#: Seconds between two readings of the table while the tree ends.
POLL_SECONDS: Final[float] = 0.1

#: No child of an adopter left out of its tree.
NO_OTHERS: Final[frozenset[int]] = frozenset()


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


class _ReadPrctl(Protocol):
    """libc's integer-output ``prctl`` operation."""

    def __call__(
        self, option: int, output: ctypes.c_void_p, arg3: int, arg4: int, arg5: int, /
    ) -> int:
        """Write the integer through output; return the kernel's status."""


def read_process_option(option: int) -> int:
    """Read an integer-valued process option through the existing kernel boundary.

    Args:
        option: A ``prctl`` option whose second argument points to an integer.

    Returns:
        The value the kernel wrote.

    Raises:
        OSError: When the kernel refuses the requested option.
    """
    value = ctypes.c_int()
    libc = ctypes.CDLL(None, use_errno=True)
    prctl: _ReadPrctl = libc.prctl
    if prctl(option, ctypes.c_void_p(ctypes.addressof(value)), 0, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, f"prctl({option}): {os.strerror(code)}")
    return value.value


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
    children = _children_of(rows)
    return _below(children, [row for row in children.get(adopter, []) if row.pid not in others])


def subtree_rows(rows: Sequence[ProcessLineage], root: ProcessLineage) -> dict[int, ProcessLineage]:
    """The live processes in one process's tree: itself while alive, and all below it.

    Args:
        rows: Every live process's lineage.
        root: The process, as it was read when its stop began: a pid the
            kernel has since given to a later process is not it.

    Returns:
        The tree's rows, keyed by pid; empty once the root has ended,
        when what it left running has gone to a subreaper or init.
    """
    found = [row for row in rows if (row.pid, row.started) == (root.pid, root.started)]
    return _below(_children_of(rows), found)


def _children_of(rows: Sequence[ProcessLineage]) -> dict[int, list[ProcessLineage]]:
    """Every live process's children, by the parent's pid.

    Args:
        rows: Every live process's lineage.

    Returns:
        The rows grouped by their parent.
    """
    children: dict[int, list[ProcessLineage]] = {}
    for row in rows:
        children.setdefault(row.parent, []).append(row)
    return children


def _below(
    children: dict[int, list[ProcessLineage]], pending: list[ProcessLineage]
) -> dict[int, ProcessLineage]:
    """The starting rows and every process below them.

    Args:
        children: Every live process's children, by the parent's pid.
        pending: The rows the tree starts from.

    Returns:
        The tree's rows, keyed by pid.
    """
    # Each row names one parent, so a process is reached by one path only.
    found: dict[int, ProcessLineage] = {}
    while pending:
        row = pending.pop()
        found[row.pid] = row
        pending.extend(children.get(row.pid, []))
    return found


def remembering(
    select: Callable[[Sequence[ProcessLineage]], dict[int, ProcessLineage]],
) -> Callable[[Sequence[ProcessLineage]], dict[int, ProcessLineage]]:
    """A selector whose tree keeps every process it has found while that process lives.

    A process in the tree whose parent ends goes to a subreaper or init and
    no longer descends from the tree's root; one that ignores the stop's
    TERM would then outlive the stop unseen. Remembered by pid and start,
    it stays in the tree, with everything below it, until it ends.

    Args:
        select: The tree as the table shows it.

    Returns:
        The same tree, with each process found before that is still alive,
        and its descendants.
    """
    members: set[tuple[int, int]] = set()

    def pick(rows: Sequence[ProcessLineage]) -> dict[int, ProcessLineage]:
        """The tree now, its remembered members included.

        Args:
            rows: Every live process's lineage.

        Returns:
            The tree's rows, keyed by pid.
        """
        selected = select(rows)
        remembered = [
            row for row in rows if (row.pid, row.started) in members and row.pid not in selected
        ]
        # The selector's own tree first, in its order; then what it no
        # longer reaches.
        tree = {**selected, **_below(_children_of(rows), remembered)}
        members.update((row.pid, row.started) for row in tree.values())
        return tree

    return pick


def freeze(
    select: Callable[[Sequence[ProcessLineage]], dict[int, ProcessLineage]],
    *,
    read: Callable[[], Sequence[ProcessLineage]],
    send: Callable[[ProcessLineage, signal.Signals], bool],
) -> dict[int, ProcessLineage]:
    """SIGSTOP the tree until a pass finds no process it has not stopped.

    Args:
        select: The tree among every live process's lineage:
            :func:`tree_rows` for an adopter's, :func:`subtree_rows` for
            one process's.
        read: Every live process's lineage.
        send: Sends one signal to exactly one process, True when it was sent.

    Returns:
        The tree as the last pass found it, every process in it stopped.
    """
    held: set[tuple[int, int]] = set()
    while True:
        tree = select(read())
        fresh = [row for row in tree.values() if (row.pid, row.started) not in held]
        if not fresh:
            return tree
        for row in fresh:
            send(row, signal.SIGSTOP)
            held.add((row.pid, row.started))


def stop_tree(
    select: Callable[[Sequence[ProcessLineage]], dict[int, ProcessLineage]],
    *,
    read: Callable[[], Sequence[ProcessLineage]],
    send: Callable[[ProcessLineage, signal.Signals], bool],
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    grace_seconds: float = STOP_GRACE_SECONDS,
) -> TreeStop:
    """Stop the tree: freeze it, TERM it, then KILL what outlives the grace.

    Args:
        select: The tree among every live process's lineage, as
            :func:`freeze` takes it.
        read: Every live process's lineage.
        send: Sends one signal to exactly one process, True when it was sent.
        sleep: Waits between readings.
        clock: Monotonic seconds.
        grace_seconds: How long the tree has to end after SIGTERM before
            SIGKILL is sent.

    Returns:
        How many processes were signalled, and any still alive at the end.
    """
    select = remembering(select)
    signalled: set[tuple[int, int]] = set()
    for row in freeze(select, read=read, send=send).values():
        send(row, signal.SIGTERM)
        send(row, signal.SIGCONT)
        signalled.add((row.pid, row.started))
    graced = clock() + grace_seconds
    while select(read()) and clock() < graced:
        sleep(POLL_SECONDS)
    ends = clock() + KILL_WAIT_SECONDS
    alive = select(read())
    while alive and clock() < ends:
        for row in freeze(select, read=read, send=send).values():
            send(row, signal.SIGKILL)
            signalled.add((row.pid, row.started))
        sleep(POLL_SECONDS)
        alive = select(read())
    return TreeStop(stopped=len(signalled), survivors=tuple(sorted(alive)))


def stop_descendants(*, others: frozenset[int] = frozenset()) -> TreeStop:
    """Stop every process this one started, however far down: the ``stop_descendants`` seam.

    Args:
        others: Preexisting children belonging to an enclosing caller, left alone.

    Returns:
        What the stop came to.
    """
    table = ProcRoot(PROC_ROOT)
    return stop_tree(
        partial(tree_rows, adopter=os.getpid(), others=others),
        read=partial(read_lineage, table),
        send=partial(signal_lineage, table),
        sleep=time.sleep,
        clock=time.monotonic,
    )


def stop_process_tree(pid: int, *, grace_seconds: float = STOP_GRACE_SECONDS) -> TreeStop:
    """Stop one process this one started and everything below it, leaving its siblings alone.

    For a caller running several children at once, each stopped on its
    own (a service's jobs). The process is read once, here, and only that
    process is its root: a pid the kernel gives to a later process is not.
    A descendant whose parent ends before the freeze reaches it goes to the
    nearest subreaper or to init and leaves this tree, so a caller that must
    stop such orphans too makes itself the subreaper (:func:`become_subreaper`)
    and stops its own tree (:func:`stop_descendants`).

    Args:
        pid: The process, a child of this one that has not been reaped.
        grace_seconds: How long the tree has to end after SIGTERM before
            SIGKILL is sent.

    Returns:
        What the stop came to; nothing stopped when the process has already
        ended.
    """
    table = ProcRoot(PROC_ROOT)
    root = lineage_of(table, pid)
    if root is None:
        return TreeStop(stopped=0, survivors=())
    return stop_tree(
        partial(subtree_rows, root=root),
        read=partial(read_lineage, table),
        send=partial(signal_lineage, table),
        sleep=time.sleep,
        clock=time.monotonic,
        grace_seconds=grace_seconds,
    )


__all__: Final[list[str]] = [
    "KILL_WAIT_SECONDS",
    "NO_OTHERS",
    "POLL_SECONDS",
    "PR_GET_CHILD_SUBREAPER",
    "PR_SET_CHILD_SUBREAPER",
    "STOP_GRACE_SECONDS",
    "TreeStop",
    "become_subreaper",
    "freeze",
    "read_process_option",
    "remembering",
    "set_process_option",
    "stop_descendants",
    "stop_process_tree",
    "stop_tree",
    "subtree_rows",
    "tree_rows",
]
