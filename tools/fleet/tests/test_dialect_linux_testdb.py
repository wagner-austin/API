"""The toolchain probe's ``testdb`` line (MCPs board tasks 939ec5c7, 28c43011).

The line asks the daemon a check's unit reaches for the fleet test
database's container and answers with its image. The probe is RUN under
``sh`` with a ``systemd-run`` and a ``docker`` ahead on PATH: the docker
answers the container ask as lavender-wsl's did on 2026-10-02
(``pgvector/pgvector:pg16-bookworm``) or as a node without the container
does. The ``nixos-test`` line's one ``sh -c`` through the helper follows it
(MCPs board task 3268afdf), and it asks no docker, so it logs the helper's
line alone; so does the ``netns`` line's after it (MCPs board task
61983278). No ``stack`` line remains (MCPs board task c95335d2).

Every docker ask goes through MCPs' fleet-check-unit's ``run``, where builds
run (MCPs board tasks 28c43011 and bc8c445c): the fake ``sudo`` logs the
helper's argument line and runs the command after ``run``, or, standing for
colossus's user manager on 2026-10-09 or a node without the helper, refuses,
and then the line answers ``no`` without the probe's own process ever asking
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
from tests.test_dialect_linux import fields_of

#: How every docker ask is started inside a check's unit.
UNIT = f"{CHECK_UNIT} run"

#: The ``testdb`` line's ask of the daemon, made on every run.
TESTDB_ASK = f"container inspect --format {{{{.Config.Image}}}} {TESTDB_CONTAINER}"

#: The image lavender-wsl's container ran from, 2026-10-02.
TESTDB_IMAGE = "pgvector/pgvector:pg16-bookworm"

#: The ``nixos-test`` line's one ask through a unit, made on every run after
#: the testdb line's (MCPs board task 3268afdf); it asks no docker, so the
#: helper's line is the only one it logs.
NIXOS_TEST_ASK = f"{UNIT} sh -c {NIXOS_TEST_PROGRAM}"

#: The ``netns`` line's one ask through a unit, made on every run after the
#: nixos-test line's (MCPs board task 61983278); it asks no docker either.
NETNS_ASK = f"{UNIT} sh -c {NETNS_PROGRAM}"


def test_the_testdb_line_asks_inside_a_unit() -> None:
    unit = f'unit() {{\n  sudo -n {CHECK_UNIT_HELPER} run "$@"\n}}\n'
    body = TOOLCHAIN_PROBE_SCRIPT
    assert (
        'if t="$(unit docker container inspect'
        f" --format '{{{{.Config.Image}}}}' {TESTDB_CONTAINER}" in body
    )
    assert body.index("printf 'docker=no=\\n'") < body.index(unit)
    assert "stack=" not in body


def _run_with_docker(
    tmp_path: pathlib.Path, *, holds_container: bool, unit_starts: bool = True
) -> str:
    """Run the toolchain probe with a fake ``sudo`` and ``docker`` first on PATH.

    Args:
        tmp_path: Where the fakes, their call log and the script go.
        holds_container: Whether the daemon answers the container ask.
        unit_starts: False for a helper that refuses every unit.

    Returns:
        The probe's standard output.
    """
    # The host's own sudo, found before the fake goes first on PATH: on a
    # NixOS runner host envfs serves /usr/bin from the caller's PATH, so a
    # fake handing on to /usr/bin/sudo ran itself until the 120 s timeout
    # (lavender, fleet job 2a55334f, MCPs board task 9aba868d).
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
    answer = f"echo '{TESTDB_IMAGE}'" if holds_container else "exit 1"
    fake = tools / "docker"
    fake.write_bytes(
        (
            "#!/bin/sh\n"
            f"echo \"$*\" >> '{calls}'\n"
            'case "$1" in\n'
            f"  container) {answer} ;;\n"
            "  *) exit 1 ;;\n"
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


@pytest.mark.host_linux
class TestTheTestdbLineUnderSh:
    def test_a_daemon_holding_the_container_answers_its_image(
        self, tmp_path: pathlib.Path
    ) -> None:
        """lavender-wsl, 2026-10-02: the container ran from pgvector's pg16 image."""
        fields = fields_of(_run_with_docker(tmp_path, holds_container=True))

        assert fields["testdb"] == f"yes={TESTDB_IMAGE}"
        assert "stack" not in fields
        assert _calls(tmp_path) == [
            f"{UNIT} docker {TESTDB_ASK}",
            TESTDB_ASK,
            NIXOS_TEST_ASK,
            NETNS_ASK,
        ]

    def test_a_daemon_without_the_container_answers_no(self, tmp_path: pathlib.Path) -> None:
        fields = fields_of(_run_with_docker(tmp_path, holds_container=False))

        assert fields["testdb"] == "no="
        assert list(fields)[-2:] == ["apt-get", "pipx"]

    def test_a_unit_that_cannot_start_answers_no_without_asking_docker(
        self, tmp_path: pathlib.Path
    ) -> None:
        """colossus, 2026-10-09: a login reached the daemon, the user manager's units did not."""
        fields = fields_of(_run_with_docker(tmp_path, holds_container=True, unit_starts=False))

        assert (fields["testdb"], fields["nixos-test"], fields["netns"]) == ("no=", "no=", "no=")
        assert _calls(tmp_path) == [f"{UNIT} docker {TESTDB_ASK}", NIXOS_TEST_ASK, NETNS_ASK]
