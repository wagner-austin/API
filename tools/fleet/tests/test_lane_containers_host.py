"""A killed build's container, removed by its run's retire on execdocker's real daemon.

MCPs board task 5418dfd3. tools/fleet-execution-linux runs this suite as
execdocker against that user's rootless daemon, the lane every docker
project's build uses (:mod:`fleet.core.linux_isolated_build`). The case
reproduces what diphtheria held for 44 hours: a build starts a container
over its run's copy and is killed before it removes it, as a stop's SIGKILL
does, and the container outlives it. The retire's removal
(:func:`fleet.core.lane_containers.sh_remove_run_containers_lines`), run
here as rendered, then removes that container and keeps a neighbour whose
mount's path only begins with the copy's.
"""

from __future__ import annotations

import os
import pathlib
import signal
import subprocess

import pytest

from fleet.core import _test_hooks
from fleet.core.lane_containers import REMOVED_WORD, sh_remove_run_containers_lines

# Official library/python manifest resolved from registry-1.docker.io on 2026-10-30.
PYTHON_IMAGE = "python@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337"

pytestmark = pytest.mark.host_linux_docker


def command(argv: tuple[str, ...], timeout: int = 30) -> str:
    """Execute real setup/observation commands, refusing any host failure."""
    result = _test_hooks._default_run(argv, timeout_seconds=timeout)
    assert result["returncode"] == 0, result["stderr"]
    return result["stdout"].strip()


@pytest.fixture(scope="module", name="runtime")
def frozen_runtime() -> tuple[str, str]:
    """Use the lane's daemon and a digest-pinned official Python runtime."""
    assert command(("id", "-un")) == "execdocker"
    uid = command(("id", "-u"))
    socket = f"/run/user/{uid}/docker.sock"
    prefix = ("docker", "--host", f"unix://{socket}")
    command((*prefix, "pull", PYTHON_IMAGE), 180)
    image = command((*prefix, "image", "inspect", "--format", "{{.Id}}", PYTHON_IMAGE))
    return socket, image


def test_a_container_a_killed_build_left_is_removed_and_its_neighbour_kept(
    runtime: tuple[str, str], tmp_path: pathlib.Path
) -> None:
    socket, image = runtime
    docker = ("docker", "--host", f"unix://{socket}")
    copy = tmp_path / "run-copy"
    (copy / "workspace").mkdir(parents=True)
    neighbour_copy = tmp_path / "run-copy0"
    neighbour_copy.mkdir()
    prefix = f"fleet-lane-containers-{os.getpid()}"
    neighbour = command(
        (
            *docker,
            *("run", "--detach", "--init", "--name", f"{prefix}-neighbour"),
            *("--volume", f"{neighbour_copy}:/workspace", image, "sleep", "infinity"),
        ),
        60,
    )
    # The build prints its container's id into a pipe this case reads, and
    # waits on: the readline returns once the container runs.
    reader, writer = os.pipe()
    build = subprocess.Popen(
        [
            "sh",
            "-euc",
            f'{" ".join(docker)} run --detach --init --name "$1" '
            f'--volume "$2/workspace:/workspace" "$3" sleep infinity; exec sleep 300',
            "build",
            f"{prefix}-left",
            str(copy),
            image,
        ],
        stdout=writer,
    )
    os.close(writer)
    try:
        with open(reader, encoding="utf-8") as printed:
            left = printed.readline().strip()
        build.send_signal(signal.SIGKILL)
        assert build.wait(timeout=30) == -signal.SIGKILL
        running = (*docker, "inspect", "--format", "{{.State.Running}}")
        # The defect, reproduced: the build is gone and its container runs on.
        assert command((*running, left)) == "true"

        script = "\n".join(sh_remove_run_containers_lines((str(copy),), docker=" ".join(docker)))
        removal = subprocess.run(
            ["sh", "-eu", "-c", script], capture_output=True, text=True, check=False, timeout=120
        )

        assert removal.returncode == 0, removal.stderr
        assert removal.stdout.splitlines() == [f"{REMOVED_WORD} {left}"]
        listed = (*docker, "ps", "--all", "--quiet", "--no-trunc", "--filter")
        assert command((*listed, f"id={left}")) == ""
        assert command((*listed, f"id={neighbour}")) == neighbour
        assert command((*running, neighbour)) == "true"
    finally:
        build.kill()
        build.wait(timeout=30)
        command((*docker, "rm", "--force", f"{prefix}-left", f"{prefix}-neighbour"), 60)
