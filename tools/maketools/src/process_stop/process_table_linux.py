"""Linux process-table access and identity-safe signals shared by check runners.

Extracted unchanged from process_places_linux for board task 248038f7.
Only stdlib imports belong here so API can lift the cancellation closure.
Process places retain their own boot-time and caller error policy.
"""

from __future__ import annotations

import os
import signal
from pathlib import Path
from typing import Final, NamedTuple, Protocol

#: The kernel's own process table.
PROC_ROOT: Final[Path] = Path("/proc")

#: Where the start sits among ``<pid>/stat``'s fields after the command's
#: closing parenthesis: field 22, counted from field 3, the first after it.
START_FIELD_AFTER_COMMAND: Final[int] = 19

#: Where the state and the parent sit among ``<pid>/stat``'s fields after
#: the command's closing parenthesis: fields 3 and 4.
STATE_FIELD_AFTER_COMMAND: Final[int] = 0
PARENT_FIELD_AFTER_COMMAND: Final[int] = 1

#: The state ``<pid>/stat`` gives a process that has ended and waits for its
#: parent to reap it: it runs nothing and holds no children.
ZOMBIE_STATE: Final[str] = "Z"

#: What the kernel raises for a link or a file it will not show, or for a
#: process gone since the listing: each reads as withheld.
WITHHELD: Final[tuple[type[OSError], ...]] = (
    PermissionError,
    FileNotFoundError,
    ProcessLookupError,
)


class ProcessLineage(NamedTuple):
    """One live process's parent, as its ``<pid>/stat`` gives it.

    Attributes:
        pid: The process.
        parent: Its parent's pid.
        started: Its start, in clock ticks since boot, which tells it from a
            later process the kernel gives the same pid.
    """

    pid: int
    parent: int
    started: int


class ProcFiles(Protocol):
    """The process table, as the reader reads it."""

    def names(self) -> list[str]:
        """Every entry directly under the table's root."""

    def link(self, relative: str) -> str:
        """Where a link under the root points; raises as the kernel does."""

    def text(self, relative: str) -> str:
        """A file under the root, whole; raises as the kernel does."""


class ProcRoot:
    """The real table under a root directory, ``/proc`` in production."""

    def __init__(self, root: Path) -> None:
        """Bind the table's root.

        Args:
            root: The directory holding one entry per pid.
        """
        self.root = root

    def names(self) -> list[str]:
        """Every entry directly under the root.

        Returns:
            Their names.
        """
        return [entry.name for entry in os.scandir(self.root)]

    def link(self, relative: str) -> str:
        """Where a link under the root points.

        Args:
            relative: The link, relative to the root.

        Returns:
            Its target, as the kernel spells it.
        """
        return os.readlink(self.root / relative)

    def text(self, relative: str) -> str:
        """A file under the root, whole.

        Args:
            relative: The file, relative to the root.

        Returns:
            Its text.
        """
        return (self.root / relative).read_text(encoding="utf-8", errors="replace")


def own_children() -> frozenset[int]:
    """Read this thread's direct children, including adopted children waiting for reap."""
    pid = os.getpid()
    text = ProcRoot(PROC_ROOT).text(f"{pid}/task/{pid}/children")
    return frozenset(int(part) for part in text.split())


def reap_ended_children(pids: frozenset[int]) -> None:
    """Reap named direct children after the caller's managed processes have unwound.

    Args:
        pids: Owned children from the kernel; other callers' children must be excluded.
    """
    for pid in pids:
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            # A managed child may have been reaped between the kernel read and this call.
            continue


def lineage_of(table: ProcFiles, pid: int) -> ProcessLineage | None:
    """One process's parent and start, while it is alive.

    Args:
        table: The process table.
        pid: The process.

    Returns:
        Its lineage, or ``None`` when its stat is withheld or it has ended
        and waits to be reaped (:data:`ZOMBIE_STATE`).
    """
    try:
        stat = table.text(f"{pid}/stat")
    except WITHHELD:
        return None
    fields = stat[stat.rindex(")") + 1 :].split()
    if fields[STATE_FIELD_AFTER_COMMAND] == ZOMBIE_STATE:
        return None
    return ProcessLineage(
        pid=pid,
        parent=int(fields[PARENT_FIELD_AFTER_COMMAND]),
        started=int(fields[START_FIELD_AFTER_COMMAND]),
    )


def read_lineage(table: ProcFiles) -> tuple[ProcessLineage, ...]:
    """Every live process's lineage, one pass, in pid order.

    Args:
        table: The process table.

    Returns:
        One row per pid listed that is alive and not withheld.
    """
    pids = sorted(int(name) for name in table.names() if name.isdigit())
    return tuple(row for row in (lineage_of(table, pid) for pid in pids) if row is not None)


def signal_lineage(table: ProcFiles, row: ProcessLineage, signum: signal.Signals) -> bool:
    """Send a signal to exactly the process a row names, never a later one with its pid.

    Args:
        table: The process table.
        row: The process, as :func:`read_lineage` read it.
        signum: The signal.

    Returns:
        True when it was sent; False when the process had ended, or its pid
        now names a process with another start.
    """
    try:
        handle = os.pidfd_open(row.pid)
    except WITHHELD:
        return False
    try:
        current = lineage_of(table, row.pid)
        if current is None or current.started != row.started:
            return False
        try:
            signal.pidfd_send_signal(handle, signum)
        except ProcessLookupError:
            return False
        return True
    finally:
        os.close(handle)
