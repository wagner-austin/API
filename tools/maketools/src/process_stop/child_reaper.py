"""Run a command as the reaper of its own tree: ``scripts/reaped.py COMMAND...``.

MCPs board task 02d73619.

WHY. packages/maketools' ``CheckDeadline`` makes the check's process the
child subreaper (:func:`process_stop.process_tree_stop.become_subreaper`),
so nothing the check starts leaves its tree by being orphaned and the
deadline's stop finds all of it. A subreaper is a parent, though, and the
check's process waits only for the children it started itself: an orphan it
adopted stayed a zombie once it ended, still in the process table and still
answering ``kill(pid, 0)``, where init would have reaped it at once.
session-audit's suite waits for a detached process it killed to leave that
table, and fleet job e1af615e (lavender, MCPs 224639f7) failed two of its
cases that way: "pid 448537 outlived its kill".

WHAT IT DOES. The check runs every command it starts reaped
(:func:`reaped_argv`). This process makes itself the subreaper below the
check's, starts the command, and waits for ANY child until the command has
ended, so every orphan of the command's tree is adopted here and reaped the
moment it ends, as init would reap it. It answers the command's exit code,
or 128 plus the number of the signal that ended it, as a shell does.

WHY ITS OWN LAUNCHER. It used to run as maketools' ``reaped`` command,
whose launcher imports maketools' whole command table: 112 files read to
run a command that needs three. :data:`REAPER_FILE` imports this module
alone, so a caller of :func:`reaped_argv` (mcp-shared-py's mutation runner
among them) depends on this package and nothing else.

SIGINT AND SIGTERM DO NOT END IT. A terminal's interrupt reaches the command
as well, and the deadline's stop signals every process of the tree, the
command included; so the command's own end decides when this process
returns, and the orphans are reaped until then. The command starts with
both signals at their defaults. Whatever is still alive when this process
returns is re-parented to the check's process, which the deadline's stop
still reaches.
"""

from __future__ import annotations

import os
import signal
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import FrameType
from typing import Final

from .process_tree_stop import become_subreaper

#: The reaper's launcher beside this source tree, which puts the tree on the
#: path and runs :func:`run_reaped`, wherever the caller runs.
REAPER_FILE: Final[Path] = Path(__file__).resolve().parents[2] / "scripts" / "reaped.py"

#: What a shell adds to a signal's number for a command that signal ended.
SHELL_SIGNAL_BASE: Final[int] = 128

#: The signals that leave this process waiting for its command's own end.
CARRIED_SIGNALS: Final[tuple[signal.Signals, ...]] = (signal.SIGINT, signal.SIGTERM)


class ReapedUsageError(ValueError):
    """The reaper was given no command to run."""


def reaped_argv(argv: Sequence[str]) -> tuple[str, ...]:
    """The argv that runs ``argv`` as the reaper of its own tree.

    Args:
        argv: The command.

    Returns:
        This interpreter running :data:`REAPER_FILE` then the command.
    """
    return (sys.executable, str(REAPER_FILE), *argv)


def exit_code_of(status: int) -> int:
    """A wait status as a shell reports it.

    Args:
        status: What ``wait`` answered for the command.

    Returns:
        Its exit code, or :data:`SHELL_SIGNAL_BASE` plus the number of the
        signal that ended it.
    """
    code = os.waitstatus_to_exitcode(status)
    return code if code >= 0 else SHELL_SIGNAL_BASE - code


def carry_on(signum: int, frame: FrameType | None) -> None:
    """Leave the signal to the command, whose own end decides when this returns.

    Args:
        signum: The signal received.
        frame: The frame it interrupted.
    """


def reap_until(command: int) -> int:
    """Reap every child as it ends until the command has ended.

    Args:
        command: The command's pid, a child of this process.

    Returns:
        The command's exit code, as :func:`exit_code_of` reports it.
    """
    while True:
        pid, status = os.wait()
        if pid == command:
            return exit_code_of(status)


def run_reaped(
    arguments: Sequence[str],
    *,
    working_directory: Path,
    environment: Mapping[str, str],
) -> int:
    """Run the command, reaping every orphan of its tree until it ends.

    Args:
        arguments: The command and its arguments.
        working_directory: Where the command runs, which is where this
            process already runs: it starts there.
        environment: The command's environment.

    Returns:
        The command's exit code, or 128 plus the signal that ended it.

    Raises:
        ReapedUsageError: When no command is given.
        FileNotFoundError: When the command is on no directory of PATH.
        OSError: When the kernel refuses to make this process the subreaper.
    """
    if not arguments:
        raise ReapedUsageError(f"reaped: expected a command to run in {working_directory}")
    previous = tuple((member, signal.getsignal(member)) for member in CARRIED_SIGNALS)
    for member in CARRIED_SIGNALS:
        signal.signal(member, carry_on)
    try:
        become_subreaper()
        command = os.posix_spawnp(
            arguments[0], list(arguments), dict(environment), setsigdef=CARRIED_SIGNALS
        )
        return reap_until(command)
    finally:
        for member, handler in previous:
            signal.signal(member, handler)


__all__: Final[list[str]] = [
    "CARRIED_SIGNALS",
    "REAPER_FILE",
    "SHELL_SIGNAL_BASE",
    "ReapedUsageError",
    "carry_on",
    "exit_code_of",
    "reap_until",
    "reaped_argv",
    "run_reaped",
]
