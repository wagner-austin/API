"""The toolchain probe's ``stack`` and ``testdb`` lines (MCPs board tasks 554bffc1, 28c43011).

doc-extract-api, transcriber-api and pg-backup-sidecar start the corvis
compose stack's images on its network inside their own ``make check``, so a
node carries the ``stack`` tag only while the daemon its builds reach holds
both. The text is pinned everywhere; the line is RUN under ``sh`` with a
``systemd-run`` and a ``docker`` ahead on PATH, the docker answering as
diphtheria's did on 2026-09-29, or as lavender-wsl's did, which has no
``mcp-network``. The same daemon then answers the ``testdb`` line's container
ask after the stack line, whatever the stack line found (MCPs board task
939ec5c7), so each case's call log ends with that ask and the fake, holding
no such container, answers ``testdb=no=``. The ``nixos-test`` line's one
``sh -c`` through the helper follows it (MCPs board task 3268afdf), and it
asks no docker, so it logs the helper's line alone; so does the ``netns``
line's after it (MCPs board task 61983278).

Every docker ask goes through MCPs' fleet-check-unit's ``run``, where builds
run (MCPs board tasks 28c43011 and bc8c445c): the fake ``sudo`` logs the
helper's argument line and runs the command after ``run``, or, standing for
colossus's user manager on 2026-10-09 or a node without the helper, refuses,
and then both lines answer ``no`` without the probe's own process ever asking
docker. Any other sudo, the docker line's asks as execdocker, goes to the
real one.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest

from fleet.contracts.capability import NETNS_PROGRAM
from fleet.contracts.check_unit import CHECK_UNIT, CHECK_UNIT_HELPER
from fleet.contracts.detection import TESTDB_CONTAINER
from fleet.contracts.tagged_tools import NIXOS_TEST_PROGRAM
from fleet.core.dialect import PROLOGUE, SH_INVOCATION, TOOLCHAIN_PROBE_SCRIPT
from fleet.core.linux_stack_probe import STACK_PROBE_BODY
from tests.test_dialect_linux import fields_of
from tests.test_linux_stack_probe import FIRST_ID, SECOND_ID, inventory_text

#: The invented distributor fixture, independently encoded in test_linux_stack_probe.
STACK_NETWORK = "worker-test-network"
STACK_IMAGES = ("registry.invalid/first:v1", "registry.invalid/second:v2")
STACK_INVENTORY = inventory_text()

#: How every docker ask is started inside a check's unit.
UNIT = f"{CHECK_UNIT} run"

#: The ``testdb`` line's ask of the daemon, made on every run.
TESTDB_ASK = f"container inspect --format {{{{.Config.Image}}}} {TESTDB_CONTAINER}"

#: The ``nixos-test`` line's one ask through a unit, made on every run after
#: the testdb line's (MCPs board task 3268afdf); it asks no docker, so the
#: helper's line is the only one it logs.
NIXOS_TEST_ASK = f"{UNIT} sh -c {NIXOS_TEST_PROGRAM}"

#: The ``netns`` line's one ask through a unit, made on every run after the
#: nixos-test line's (MCPs board task 61983278); it asks no docker either.
NETNS_ASK = f"{UNIT} sh -c {NETNS_PROGRAM}"


def test_the_stack_line_asks_for_the_network_every_image_and_the_version_inside_a_unit() -> None:
    body = TOOLCHAIN_PROBE_SCRIPT
    unit = f'unit() {{\n  sudo -n {CHECK_UNIT_HELPER} run "$@"\n}}\n'
    assert unit + STACK_PROBE_BODY in body
    assert body.index("printf 'docker=no=\\n'") < body.index(unit)
    assert body.index(STACK_PROBE_BODY) < body.index("report apt-get apt-get")


def test_the_testdb_line_asks_inside_a_unit() -> None:
    assert (
        'if t="$(unit docker container inspect'
        f" --format '{{{{.Config.Image}}}}' {TESTDB_CONTAINER}" in TOOLCHAIN_PROBE_SCRIPT
    )


def _run_with_docker(
    tmp_path: pathlib.Path,
    network_status: int,
    image_status: int,
    *,
    unit_starts: bool = True,
    inventory: str | None = STACK_INVENTORY,
) -> str:
    """Run the toolchain probe with a fake ``sudo`` and ``docker`` first on PATH.

    Args:
        tmp_path: Where the fakes, their call log and the script go.
        network_status: What ``docker network inspect`` exits with.
        image_status: What ``docker image inspect`` exits with.
        unit_starts: False for a helper that refuses every unit.
        inventory: Distributor bytes, or None to exercise a missing inventory.

    Returns:
        The probe's standard output.
    """
    # The host's own sudo, found before the fake goes first on PATH: on a
    # NixOS runner host envfs serves /usr/bin from the caller's PATH, so a
    # fake handing on to /usr/bin/sudo ran itself until the 120 s timeout
    # (lavender, fleet job 2a55334f, MCPs board task 9aba868d).
    if inventory is not None:
        (tmp_path / "test-images.json").write_text(inventory, encoding="utf-8")
    host_sudo = shutil.which("sudo")
    assert host_sudo is not None, "the probe's other sudo calls need the host's sudo on PATH"
    tools = tmp_path / "tools"
    tools.mkdir()
    gpu = tools / "nvidia-smi"
    gpu.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    gpu.chmod(0o755)
    calls = (tmp_path / "calls").as_posix()
    runner = tools / "sudo"
    runner.write_bytes(
        (
            "#!/bin/sh\n"
            f'if [ "$1 $2 $3" != "-n {CHECK_UNIT_HELPER} run" ]; then exec {host_sudo} "$@"; fi\n'
            f"echo \"sudo $*\" >> '{calls}'\n" + ("" if unit_starts else "exit 1\n") + "shift 3\n"
            'exec "$@"\n'
        ).encode()
    )
    runner.chmod(0o755)
    fake = tools / "docker"
    fake.write_bytes(
        (
            "#!/bin/sh\n"
            f"echo \"$*\" >> '{calls}'\n"
            'case "$1" in\n'
            f"  network) exit {network_status} ;;\n"
            f"  image) [ {image_status} -eq 0 ] || exit {image_status}\n"
            f'    case "$5" in *first:v1) echo \'{FIRST_ID}\' ;;'
            f" *) echo '{SECOND_ID}' ;; esac ;;\n"
            "  version) echo 29.8.1 ;;\n"
            "  container) exit 1 ;;\n"
            "esac\n"
        ).encode()
    )
    fake.chmod(0o755)
    script = tmp_path / "probe.sh"
    script.write_text(
        TOOLCHAIN_PROBE_SCRIPT.replace(
            PROLOGUE, PROLOGUE + f"PATH='{tools.as_posix()}':$PATH\n", 1
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [*SH_INVOCATION, str(script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout


def _calls(tmp_path: pathlib.Path) -> list[str]:
    """The fakes' argument lines, in order.

    Args:
        tmp_path: Where the fakes wrote them.

    Returns:
        One line per call.
    """
    return (tmp_path / "calls").read_text(encoding="utf-8").splitlines()


def _in_unit(ask: str) -> list[str]:
    """The two lines one docker ask through a unit logs.

    Args:
        ask: The docker arguments.

    Returns:
        The helper's line, then docker's.
    """
    return [f"{UNIT} docker {ask}", ask]


@pytest.mark.host_linux
class TestTheStackLineUnderSh:
    def test_a_daemon_holding_the_network_and_every_image_answers_its_version(
        self, tmp_path: pathlib.Path
    ) -> None:
        """diphtheria, 2026-09-29: mcp-network and all three images on 29.8.1."""
        fields = fields_of(_run_with_docker(tmp_path, 0, 0))

        assert fields["stack"] == "yes=29.8.1"
        assert fields["testdb"] == "no="
        assert _calls(tmp_path) == [
            *_in_unit(f"network inspect {STACK_NETWORK}"),
            *_in_unit(f"image inspect --format {{{{.Id}}}} {STACK_IMAGES[0]}"),
            *_in_unit(f"image inspect --format {{{{.Id}}}} {STACK_IMAGES[1]}"),
            *_in_unit("version --format {{.Server.Version}}"),
            *_in_unit(TESTDB_ASK),
            NIXOS_TEST_ASK,
            NETNS_ASK,
        ]

    def test_a_daemon_without_the_network_answers_no_and_asks_for_no_image(
        self, tmp_path: pathlib.Path
    ) -> None:
        """lavender-wsl, 2026-09-29: 'network mcp-network not found'."""
        fields = fields_of(_run_with_docker(tmp_path, 1, 0))

        assert fields["stack"] == "no="
        assert _calls(tmp_path) == [
            *_in_unit(f"network inspect {STACK_NETWORK}"),
            *_in_unit(TESTDB_ASK),
            NIXOS_TEST_ASK,
            NETNS_ASK,
        ]
        assert list(fields)[-2:] == ["apt-get", "pipx"]

    def test_a_missing_image_answers_no(self, tmp_path: pathlib.Path) -> None:
        fields = fields_of(_run_with_docker(tmp_path, 0, 1))

        assert fields["stack"] == "no="
        assert _calls(tmp_path) == [
            *_in_unit(f"network inspect {STACK_NETWORK}"),
            *_in_unit(f"image inspect --format {{{{.Id}}}} {STACK_IMAGES[0]}"),
            *_in_unit(TESTDB_ASK),
            NIXOS_TEST_ASK,
            NETNS_ASK,
        ]

    def test_a_unit_that_cannot_reach_docker_answers_no_on_both_lines(
        self, tmp_path: pathlib.Path
    ) -> None:
        """colossus, 2026-10-09: a login reached the daemon, the user manager's units did not."""
        fields = fields_of(_run_with_docker(tmp_path, 0, 0, unit_starts=False))

        assert (fields["stack"], fields["testdb"], fields["nixos-test"], fields["netns"]) == (
            "no=",
            "no=",
            "no=",
            "no=",
        )
        assert _calls(tmp_path) == [
            f"{UNIT} docker network inspect {STACK_NETWORK}",
            f"{UNIT} docker {TESTDB_ASK}",
            NIXOS_TEST_ASK,
            NETNS_ASK,
        ]
