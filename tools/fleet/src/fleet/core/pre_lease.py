"""What the node runner prepares on a node before a job's lease, sent and run one way.

A check's preparation that only fetches or builds belongs before its lease,
outside its 300 s budget and before its project's exclusive resources are
held (:mod:`fleet.core.venv_fill` for a shared virtualenv's lock, MCPs board
task 1123a7e6; :mod:`fleet.core.image_fill` for the Dockerfile stages its
suites build, board task 9c6ee77d). Each fill reads the files it needs at the
job's commit from the hub's mirror, sends them into a directory of its own on
the node, and runs one script there under its own bound. Those three steps
are this module's, so the fills differ only in their files and their script.
"""

from __future__ import annotations

import pathlib

from platform_core.error_codes_fleet import FleetErrorCode

from fleet.core import _test_hooks, dialect, mirror_fetch, remote


def fill_directory(stage_root: str, kind: str, job_id: str) -> str:
    """The directory on the node one job's fill of one kind writes into and removes.

    Args:
        stage_root: The node's stage root.
        kind: The fill's kind, such as ``venv`` or ``image``.
        job_id: The queue's job, unique to one claim of it.

    Returns:
        ``<stage_root>/<kind>-fill-<job_id>``.
    """
    return f"{stage_root}/{kind}-fill-{job_id}"


def blob(mirror: pathlib.Path, sha: str, path: str, *, purpose: str) -> str:
    """A file's text at a commit in the hub's mirror.

    Args:
        mirror: The project's mirror, holding the commit.
        sha: The commit.
        path: The file's path in the repository.
        purpose: What the file is read for, for the refusal.

    Returns:
        Its text, decoded as UTF-8.

    Raises:
        AppError: ``EXPORT_FAILED`` when git cannot read it.
    """
    read = _test_hooks.run(
        ("git", "-C", str(mirror), "cat-file", "blob", f"{sha}:{path}"),
        timeout_seconds=mirror_fetch.INIT_TIMEOUT_SECONDS,
    )
    if read["returncode"] != 0:
        raise mirror_fetch.git_failure(
            FleetErrorCode.EXPORT_FAILED, f"reading {path} at {sha} for {purpose}", read["stderr"]
        )
    return read["stdout"]


def run_fill(
    host: str,
    *,
    directory: str,
    files: tuple[str, ...],
    mirror: pathlib.Path,
    sha: str,
    purpose: str,
    stem: str,
    script: str,
    timeout_seconds: int,
) -> str:
    """Send a fill's files at the job's commit to its directory and run its script there.

    Args:
        host: The node's SSH destination.
        directory: The fill's directory on the node (:func:`fill_directory`).
        files: The repository paths sent, each to the same path under it.
        mirror: The hub's mirror, holding the commit.
        sha: The job's commit.
        purpose: What the files are read for, for a refusal.
        stem: The script's name inside the directory, without its extension.
        script: The script's text, which removes the directory as it ends.
        timeout_seconds: The fill's bound on the node.

    Returns:
        What the node printed, its lines joined by ``; ``.

    Raises:
        AppError: ``EXPORT_FAILED`` when the mirror cannot give a file;
            ``NODE_UNREACHABLE`` when the node cannot be reached or the fill
            outlives its bound; ``DISPATCH_FAILED`` when the script fails,
            carrying what it printed.
    """
    for path in files:
        remote.send_script(host, f"{directory}/{path}", blob(mirror, sha, path, purpose=purpose))
    answer = remote.run_script(
        host, dialect.script_path(directory, stem), script, timeout_seconds=timeout_seconds
    )
    return "; ".join(answer.splitlines())


__all__ = ["blob", "fill_directory", "run_fill"]
