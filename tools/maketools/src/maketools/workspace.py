"""The root and fan-out Makefiles' commands: fan-out, hooks, tools.

Each was a one-line PowerShell program in a recipe: a ``foreach`` over
subdirectories running ``make``, a ``git config`` read with a coloured
verdict, a ``Get-Command`` probe. None of them has a portable spelling, so
they are commands here and the recipes name them. The ``docker compose``
bring-up per service directory left with API's last service (MCPs board task
9d382464).
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools import _test_hooks

#: The one value ``core.hooksPath`` may hold here.
HOOKS_PATH: Final[str] = ".githooks"

#: Every name git runs as a hook (githooks(5)). A file under
#: :data:`HOOKS_PATH` named otherwise (python.sh, published_maketools.py) is
#: read by a hook, never run by git, so its mode is no hook's business.
GIT_HOOK_NAMES: Final[frozenset[str]] = frozenset(
    {
        "applypatch-msg",
        "pre-applypatch",
        "post-applypatch",
        "pre-commit",
        "pre-merge-commit",
        "prepare-commit-msg",
        "commit-msg",
        "post-commit",
        "pre-rebase",
        "post-checkout",
        "post-merge",
        "pre-push",
        "pre-receive",
        "update",
        "proc-receive",
        "post-receive",
        "post-update",
        "reference-transaction",
        "push-to-checkout",
        "pre-auto-gc",
        "post-rewrite",
        "sendemail-validate",
        "fsmonitor-watchman",
        "p4-changelist",
        "p4-prepare-changelist",
        "p4-post-changelist",
        "p4-pre-submit",
        "post-index-change",
    }
)

#: The mode git records for an executable file, the only mode it runs a hook at.
EXECUTABLE_MODE: Final[str] = "100755"

#: Wall clock on one fanned-out make target. Four hours, because what this
#: runs IS a package's whole lint or test, so it inherits the suite bound
#: rather than inventing a smaller one; a fan-out over libs, services,
#: clients and tools is the longest thing this package ever starts.
FANOUT_WALL_SECONDS: Final[int] = 14400

#: Wall clock on a git config write. Ten minutes: it is a local call that
#: takes milliseconds, and one that hangs is waiting on a lock, not working.
CONTROL_WALL_SECONDS: Final[int] = 600


def makefile_directories(parents: Sequence[Path]) -> list[Path]:
    """Every immediate subdirectory of the parents that carries a Makefile.

    Args:
        parents: The directories to look under, in order.

    Returns:
        The package directories, sorted within each parent.
    """
    found: list[Path] = []
    for parent in parents:
        for child in sorted(parent.iterdir()):
            if child.is_dir() and (child / "Makefile").is_file():
                found.append(child)
    return found


def fan_out(target: str, parents: Sequence[Path], *, cwd: Path) -> int:
    """Run ``make <target>`` in every package under the parents.

    Every package runs even after one fails, and the failures are named at
    the end: a fan-out that stopped at the first red package would hide the
    others and send the operator around the loop once per package.

    Args:
        target: The make target.
        parents: The directories whose children are packages.
        cwd: The recipe's directory, which relative parents resolve against.

    Returns:
        1 when any package failed, else 0.
    """
    packages = makefile_directories([cwd / parent for parent in parents])
    if not packages:
        _test_hooks.write_error(
            f"fan-out: no directory under {[str(p) for p in parents]} carries a Makefile"
        )
        return 1
    failed: list[str] = []
    for package in packages:
        _test_hooks.write_line(f"\n=== make {target} in {package.relative_to(cwd).as_posix()} ===")
        code = _test_hooks.run_inheriting(
            ["make", target],
            cwd=package,
            env=_test_hooks.environ(),
            new_session=False,
            timeout_seconds=FANOUT_WALL_SECONDS,
        )
        if code != 0:
            failed.append(package.relative_to(cwd).as_posix())
    if failed:
        _test_hooks.write_error(
            f"\nfan-out: make {target} failed in {len(failed)} of {len(packages)} package(s): "
            + ", ".join(failed)
        )
        return 1
    _test_hooks.write_line(f"\nfan-out: make {target} passed in all {len(packages)} package(s)")
    return 0


def hooks_install(cwd: Path) -> int:
    """Point this clone at the versioned hooks directory.

    Args:
        cwd: The repository root.

    Returns:
        git's status.
    """
    code = _test_hooks.run_inheriting(
        ["git", "config", "core.hooksPath", HOOKS_PATH],
        cwd=cwd,
        env=_test_hooks.environ(),
        new_session=False,
        timeout_seconds=CONTROL_WALL_SECONDS,
    )
    if code == 0:
        _test_hooks.write_line(f"core.hooksPath = {HOOKS_PATH}")
    return code


def hooks_check(cwd: Path) -> int:
    """Report whether this clone runs the versioned hooks.

    A HOOK GIT WILL NOT EXECUTE IS NOT INSTALLED (MCPs board task 6c0664bf).
    Every hook here was tracked 100644 until that task, and git skips a hook
    that is not executable with only a hint, so on ziggurat, the first Linux
    host sessions committed from, no commit-msg, pre-commit or pre-push ever
    ran while ``core.hooksPath`` alone would have read as installed. So the
    modes git records for :data:`HOOKS_PATH` are read too.

    Args:
        cwd: The repository root.

    Returns:
        0 when ``core.hooksPath`` is :data:`HOOKS_PATH` and every hook git
        runs from it is tracked executable, else 1.
    """
    result = _test_hooks.run_capturing(["git", "config", "--get", "core.hooksPath"], cwd=cwd)
    configured = result["stdout"].strip()
    if result["returncode"] != 0 or configured != HOOKS_PATH:
        _test_hooks.write_error(
            "hooks NOT installed. This clone runs no pre-commit checks; the shared-index sweep "
            "is unguarded here. Run: make install-hooks"
        )
        return 1
    listed = _test_hooks.run_capturing(["git", "ls-files", "-s", "--", HOOKS_PATH], cwd=cwd)
    if listed["returncode"] != 0:
        _test_hooks.write_error(
            f"git ls-files -s -- {HOOKS_PATH} exited {listed['returncode']}: "
            f"{listed['stderr'].strip()}"
        )
        return 1
    skipped = sorted(
        path
        for mode, path in (
            (line.split(" ", 1)[0], line.split("\t", 1)[1])
            for line in listed["stdout"].splitlines()
        )
        if Path(path).name in GIT_HOOK_NAMES and mode != EXECUTABLE_MODE
    )
    if skipped:
        _test_hooks.write_error(
            f"hooks NOT runnable: git skips {', '.join(skipped)}, tracked without the "
            f"executable bit ({EXECUTABLE_MODE}). Run: git add --chmod=+x on each, and commit"
        )
        return 1
    _test_hooks.write_line(f"hooks installed: core.hooksPath = {configured}")
    return 0


def require_tool(name: str, hint: str) -> None:
    """Refuse when a tool is not on the PATH.

    Args:
        name: The executable.
        hint: How to install it.

    Raises:
        AppError: ``MAKETOOLS_TOOL_MISSING`` naming the tool and the hint.
    """
    if shutil.which(name) is None:
        raise AppError(MaketoolsErrorCode.TOOL_MISSING, f"{name} not found. {hint}")
    _test_hooks.write_line(f"require-tool: {name} found")


__all__ = [
    "HOOKS_PATH",
    "fan_out",
    "hooks_check",
    "hooks_install",
    "makefile_directories",
    "require_tool",
]
