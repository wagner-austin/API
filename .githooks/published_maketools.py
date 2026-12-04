"""Bootstrap published MCPs tooling for a sibling repository's hooks.

This is the canonical source of .githooks/published_maketools.py. A consumer
pins origin/main once and retrieves its two standalone bootstrap scripts.
Before either script runs, its installed bytes must match the canonical
consumer at that same revision. Drift is refused, never overwritten.
All dependency discovery belongs to that published commit's exporter, not
to this installed consumer. No working-tree Python or ambient site package
can supply the command. Git's explicit metadata path also excludes a hook's
GIT_DIR from repository selection.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path


def refused(stderr: bytes, mcps: Path, command: str) -> int:
    """Report the unpublished command and preserve Git's refusal diagnostic.

    Args:
        stderr: Git's failure output.
        mcps: The sibling tooling repository.
        command: The command that did not run.

    Returns:
        Failure status one.
    """
    sys.stderr.write(stderr.decode("utf-8", errors="replace"))
    sys.stderr.write(
        f"published-maketools: {mcps} has no origin/main carrying packages/maketools, "
        f"so {command} did not run and what called it is refused\n"
    )
    return 1


def main(arguments: Sequence[str], repo: Path, *, temporary_root: Path | None = None) -> int:
    """Pin and execute the published bootstrap, cleaning the owned seed.

    Args:
        arguments: Tooling command and its arguments.
        repo: Repository containing this installed hook.
        temporary_root: Parent for the invocation-owned bootstrap directory.

    Returns:
        Exact command status, one for missing Git objects, two for missing command.
    """
    if not arguments:
        sys.stderr.write("published-maketools: usage: published_maketools.py <command> [args...]\n")
        return 2
    mcps = repo.parent / "MCPs"
    git_dir = str(mcps / ".git")
    pinned = subprocess.run(
        ("git", f"--git-dir={git_dir}", "rev-parse", "--verify", "origin/main^{commit}"),
        capture_output=True,
        check=False,
    )
    if pinned.returncode != 0:
        return refused(pinned.stderr, mcps, arguments[0])
    revision = pinned.stdout.decode("ascii").strip()
    canonical = subprocess.run(
        (
            "git",
            f"--git-dir={git_dir}",
            "show",
            f"{revision}:packages/maketools/scripts/consumer.py",
        ),
        capture_output=True,
        check=False,
    )
    if canonical.returncode != 0:
        return refused(canonical.stderr, mcps, arguments[0])
    installed = repo / ".githooks/published_maketools.py"
    if installed.read_bytes() != canonical.stdout:
        sys.stderr.write(
            f"PUBLISHED_TOOLING_CONSUMER_DRIFT: {installed} differs from MCPs "
            f"{revision}:packages/maketools/scripts/consumer.py; "
            f"refresh the canonical consumer before running {arguments[0]}\n"
        )
        return 1
    with tempfile.TemporaryDirectory(
        prefix="published-maketools-seed-", dir=temporary_root
    ) as temporary:
        seed = Path(temporary)
        for name in ("published.py", "export.py"):
            supplied = subprocess.run(
                (
                    "git",
                    f"--git-dir={git_dir}",
                    "show",
                    f"{revision}:packages/maketools/scripts/{name}",
                ),
                capture_output=True,
                check=False,
            )
            if supplied.returncode != 0:
                return refused(supplied.stderr, mcps, arguments[0])
            (seed / name).write_bytes(supplied.stdout)
        return subprocess.run(
            (
                sys.executable,
                "-I",
                "-B",
                "-S",
                str(seed / "published.py"),
                git_dir,
                revision,
                *arguments,
            ),
            check=False,
        ).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], Path(__file__).resolve().parent.parent))
