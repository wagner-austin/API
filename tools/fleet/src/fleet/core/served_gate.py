"""Whether a host may run its served lane now, asked before the claim (MCPs board task 8cc767c5).

WHY THE CLAIM AND NOT THE LANE. A served project (MCPs
``execution-served-<host>``) checks a commit as its host runs it, so its
check must not start before the host's deploy of that commit has finished,
or while a deploy holds the host (MCPs board task 8038e292). Until this
module the lane waited for that inside its own ``served-lane`` prepare
phase. That phase runs in the check's systemd unit, which
:mod:`fleet.core.lane_budget` charges whole to the 300 s budget and
:mod:`fleet.core.run_registry` starts with that budget as its
``RuntimeMaxSec``, which systemd cannot raise once the unit runs. Fleet job
a45d8a11 (MCPs/execution-served-lacrymal at 2f20bab7b4) waited 36 s there
and was stopped at 301 s of 300.

WHAT IS ASKED. Before a node's runner offers the queue a served project, it
asks the host, over ssh, MCPs maketools' ``served-ready`` in the host's
checkout, with the commit each queued job of that project needs the host to
run. That commit is the job's commit as main carries it: ``git merge-base
<sha> <main's head>`` in the hub's mirror. For a commit on main that is the
commit itself. For a session's unpushed tip that ``check-fleet`` staged, it
is the main commit the tip is built on, which is the deploy its cases read,
since every host deploys main. The host answers with one line,
:data:`READY` or :data:`UNREADY` and the reason. The checkout is the one
MCPs ``scripts/fleet/hosts.json`` names for the host at main's head, read
from the same mirror, so this module repeats no path.

The served-lane phase still reads the same answer once, and refuses at
once (never waits) when the host does not run the commit, which only a
claim past this gate meets.
"""

from __future__ import annotations

import pathlib
import shlex
from collections.abc import Mapping, Sequence
from typing import Final

from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import load_json_str, narrow_json_to_dict, require_list, require_str

from fleet.contracts.project import ProjectConfig
from fleet.core import _test_hooks

#: The install step's phase that makes a project a served lane, as MCPs
#: ``scripts/fleet-prepare/Makefile`` names it and every
#: ``registry/projects/MCPs/execution-served-*.json`` declares it.
SERVED_PHASE: Final = "served-lane"

#: Where MCPs declares each remote host's checkout (``repoPath``).
HOSTS_PATH: Final = "scripts/fleet/hosts.json"

#: The launcher MCPs runs maketools through with the system interpreter.
LAUNCHER: Final = "packages/maketools/scripts/run.py"

#: How the host's answer opens when it may run its served lane now
#: (MCPs ``maketools.fleet.served_order.READY``).
READY: Final = "served-ready: ready: "

#: How it opens when it may not, the reason after it
#: (MCPs ``maketools.fleet.served_order.UNREADY``).
UNREADY: Final = "served-ready: unready: "

#: The deadline of one git read in the hub's mirror.
GIT_TIMEOUT_SECONDS: Final = 60

#: The deadline of the host's answer: it reads two records and asks git
#: each commit's ancestry in the host's checkout.
QUESTION_TIMEOUT_SECONDS: Final = 60


def is_served(project: ProjectConfig) -> bool:
    """Whether a project is a served lane: an install step of its runs the served phase.

    Args:
        project: The project's declaration.

    Returns:
        True when its source declares an install step of :data:`SERVED_PHASE`.
    """
    source = project["source"]
    return source is not None and any(step["phase"] == SERVED_PHASE for step in source["install"])


def served_of(projects: Mapping[str, ProjectConfig], names: Sequence[str]) -> tuple[str, ...]:
    """The served projects among some names, in their order.

    Args:
        projects: Every registered project.
        names: The names asked about, each registered.

    Returns:
        Those whose declaration :func:`is_served`.
    """
    return tuple(name for name in names if is_served(projects[name]))


def _git(mirror: pathlib.Path, *arguments: str) -> str:
    """Run one git read in the hub's mirror and return its output, stripped.

    Args:
        mirror: The bare mirror.
        arguments: git's arguments.

    Returns:
        Standard output without its surrounding whitespace.

    Raises:
        AppError: ``EXPORT_FAILED`` naming the command and git's words when
            it exits non-zero.
    """
    argv = ("git", "-C", str(mirror), *arguments)
    answered = _test_hooks.run(argv, timeout_seconds=GIT_TIMEOUT_SECONDS)
    if answered["returncode"] != 0:
        raise AppError(
            code=FleetErrorCode.EXPORT_FAILED,
            message=(
                f"git {' '.join(arguments)} in {mirror} exited {answered['returncode']}: "
                f"{answered['stderr'].strip()}"
            ),
        )
    return answered["stdout"].strip()


def main_commit(mirror: pathlib.Path, sha: str, head: str) -> str:
    """A job's commit as main carries it: its merge-base with main's head.

    Args:
        mirror: The hub's mirror, holding both commits.
        sha: The job's commit.
        head: Main's head as the mirror last fetched it.

    Returns:
        The full commit.

    Raises:
        AppError: As :func:`_git` says.
    """
    return _git(mirror, "merge-base", sha, head)


def host_checkout(mirror: pathlib.Path, head: str, host: str) -> str | None:
    """The checkout MCPs declares for a remote host, at main's head.

    Args:
        mirror: The hub's mirror of MCPs.
        head: Main's head.
        host: The remote's name, which is the node's.

    Returns:
        Its ``repoPath``, or None when the declaration names no remote of
        that name: such a machine runs no stack and deploys nothing, so
        there is no deploy to wait for, as maketools' served-lane phase
        answers there ("not applicable", the colossus row).

    Raises:
        AppError: As :func:`_git` says.
        JSONTypeError: When the declaration is not the shape MCPs writes.
    """
    document = narrow_json_to_dict(load_json_str(_git(mirror, "show", f"{head}:{HOSTS_PATH}")))
    for entry in require_list(document, "remotes"):
        remote = narrow_json_to_dict(entry)
        if require_str(remote, "name") == host:
            return require_str(remote, "repoPath")
    return None


def question_argv(checkout: str, commits: Sequence[str]) -> tuple[str, ...]:
    """The remote command asking ``served-ready`` in the host's checkout.

    Args:
        checkout: The host's checkout.
        commits: The full commits the queued jobs need the host to run.

    Returns:
        One shell line, as ssh hands its words to the remote shell.
    """
    asked = ",".join(commits)
    return (
        f"cd {shlex.quote(checkout)} && exec python3 -B {LAUNCHER} served-ready "
        f"--commits {shlex.quote(asked)}",
    )


def read_answer(host: str, output: str) -> str | None:
    """Read the host's answer.

    Args:
        host: The host asked, for the refusal.
        output: What the command printed.

    Returns:
        None when the host may run its served lane now, else the reason.

    Raises:
        AppError: ``DISPATCH_FAILED`` when the last line is neither answer,
            quoting it.
    """
    lines = output.strip().splitlines()
    last = lines[-1] if lines else ""
    if last.startswith(READY):
        return None
    if last.startswith(UNREADY):
        return last.removeprefix(UNREADY)
    raise AppError(
        code=FleetErrorCode.DISPATCH_FAILED,
        message=f"{host} answered served-ready with neither answer: {last!r}",
    )


__all__ = [
    "GIT_TIMEOUT_SECONDS",
    "HOSTS_PATH",
    "LAUNCHER",
    "QUESTION_TIMEOUT_SECONDS",
    "READY",
    "SERVED_PHASE",
    "UNREADY",
    "host_checkout",
    "is_served",
    "main_commit",
    "question_argv",
    "read_answer",
    "served_of",
]
