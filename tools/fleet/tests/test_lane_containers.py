"""Which containers a run's retire removes from execdocker's daemon (MCPs board task 5418dfd3).

The rendered ``sh`` runs for real under this host's ``sh``, its daemon
command a fake ``docker`` that answers ``ps`` from a listing written here
and records every call. The real daemon is read by
:mod:`tests.test_lane_containers_host`, in tools/fleet-execution-linux.
"""

from __future__ import annotations

import pathlib
import subprocess
from typing import Final

import pytest

from fleet.core.lane_containers import (
    LANE_UNREAD,
    REMOVED_WORD,
    removed_containers,
    sh_remove_run_containers_lines,
)

#: A run's copy and its staging directory, as the retire names them.
COPY: Final = "/home/execdocker/fleet/stage/osrs-lab-quick-run-demo-1796731332"
STAGING: Final = f"{COPY}.stage"

#: The fake daemon, over the case's calls and listing files: ``ps`` prints
#: the listing, or fails when it is absent; every call is appended to calls.
FAKE_DOCKER: Final = """#!/bin/sh
printf '%s\\n' "$*" >> '{calls}'
if [ "$1" = ps ]; then
  [ -f '{listing}' ] || {{ echo "Cannot connect to the Docker daemon" >&2; exit 1; }}
  cat '{listing}'
fi
"""


def _container(letter: str) -> str:
    """A container's full id, all one hex digit."""
    return letter * 64


def _run(
    tmp_path: pathlib.Path, listing: str | None
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the removal of :data:`COPY` and :data:`STAGING` against the fake daemon.

    Args:
        tmp_path: The case's directory.
        listing: What ``docker ps`` answers; None for a daemon that does not.

    Returns:
        What ``sh`` did, and each command the fake was called with.
    """
    calls = tmp_path / "calls"
    listed = tmp_path / "listing"
    docker = tmp_path / "docker"
    docker.write_text(FAKE_DOCKER.format(calls=calls, listing=listed), encoding="utf-8")
    docker.chmod(0o755)
    if listing is not None:
        listed.write_text(listing, encoding="utf-8")
    script = "\n".join(sh_remove_run_containers_lines((COPY, STAGING), docker=str(docker)))
    ran = subprocess.run(
        ["sh", "-eu", "-c", script], capture_output=True, text=True, check=False, timeout=60
    )
    made = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    return ran, made


def test_every_container_mounting_the_run_s_directories_is_removed_and_no_other(
    tmp_path: pathlib.Path,
) -> None:
    listing = "".join(
        f"{line}\n"
        for line in (
            # The measured one: a named cache volume, then a bind under the copy.
            f"{_container('a')} osrs-lab-gradle-cache-v1,{COPY}/.quick-gate-selection-DU1OcX",
            # Another run whose copy's name begins with this one's.
            f"{_container('b')} {COPY}0/workspace",
            # The copy itself, and the staging directory's registry.
            f"{_container('c')} {COPY}",
            f"{_container('d')} {STAGING}/registry",
            # No mounts at all, and a mount elsewhere.
            f"{_container('e')} ",
            f"{_container('f')} /srv/elsewhere,{STAGING}x",
        )
    )

    ran, calls = _run(tmp_path, listing)

    assert ran.returncode == 0, ran.stderr
    taken = [_container(letter) for letter in "acd"]
    assert ran.stdout.splitlines() == [f"{REMOVED_WORD} {taken_id}" for taken_id in taken]
    assert calls == [
        "ps --all --no-trunc --format {{.ID}} {{.Mounts}}",
        *(f"rm --force --volumes {taken_id}" for taken_id in taken),
    ]
    assert removed_containers(ran.stdout) == tuple(taken)


def test_a_daemon_with_no_containers_removes_nothing(tmp_path: pathlib.Path) -> None:
    ran, calls = _run(tmp_path, "")

    assert (ran.returncode, ran.stdout) == (0, ""), ran.stderr
    assert calls == ["ps --all --no-trunc --format {{.ID}} {{.Mounts}}"]


def test_a_daemon_that_does_not_list_its_containers_stops_the_script_by_name(
    tmp_path: pathlib.Path,
) -> None:
    ran, calls = _run(tmp_path, None)

    assert ran.returncode == 1
    assert ran.stderr.splitlines()[-1] == (
        f"{LANE_UNREAD}: execdocker's daemon did not list its containers"
    )
    assert calls == ["ps --all --no-trunc --format {{.ID}} {{.Mounts}}"]


def test_a_removal_of_no_directory_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one directory of the run"):
        sh_remove_run_containers_lines((), docker="docker")


def test_only_full_ids_on_their_own_line_are_read_as_removed() -> None:
    output = (
        f"{REMOVED_WORD} {_container('a')}\n"
        f"say {REMOVED_WORD} {_container('b')}\n"
        f"{REMOVED_WORD} {_container('c')[:12]}\n"
        "freed 0\n"
    )

    assert removed_containers(output) == (_container("a"),)
    assert removed_containers("freed 0\n") == ()
