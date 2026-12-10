"""The ``sh`` scripts a node is handed.

TEXT ASSERTIONS, WITH ONE REAL EXECUTION WHERE THE MACHINE ALLOWS. The build,
launch, result and stop scripts need a node with MCPs' fleet-check-unit and
are exercised by a real dispatch to diphtheria (board tasks 33bb86ce and MCPs
bc8c445c); here their text is pinned to the properties that made them correct
-- fail-fast prologue, the PATH that finds pipx's poetry, the lingering
refusal, the helper's start and stop -- so a rewording that loses one fails a
test. The two probes
and the reassembly are plain POSIX tools and are RUN when this suite runs
under ``sh``, which is every fleet node.
"""

from __future__ import annotations

import hashlib
import pathlib
import subprocess

import pytest

from fleet.contracts.check_unit import CHECK_UNIT
from fleet.contracts.source import InstallStep
from fleet.core import dialect, names, run_registry, tool_caches
from fleet.core.dialect import PROLOGUE, SH_INVOCATION
from fleet.core.linux_unit_end import unit_end_path
from fleet.core.names import CACHE_VARIABLE
from fleet.core.phase_markers import SH_UTC_STAMP
from fleet.core.run_summary import sh_run_summary_line
from tests._roll_reads import ROLLED_COMMIT
from tests.conftest import DEMO_PROJECT, DEMO_RUN_ID

TARGET = "/home/corvis/fleet/stage/run-1"


def fields_of(output: str) -> dict[str, str]:
    """Split ``key=value`` probe lines into a mapping.

    Args:
        output: A probe's standard output.

    Returns:
        The pairs, later lines winning.
    """
    fields: dict[str, str] = {}
    for line in output.splitlines():
        key, _separator, value = line.partition("=")
        fields[key] = value
    return fields


def test_every_script_begins_with_the_fail_fast_prologue_and_the_user_path() -> None:
    """``set -eu`` so a failed command ends the script with its status, and
    ``~/.local/bin`` first because that is where pipx puts poetry and a
    non-interactive ssh command does not read the profile that adds it."""
    scripts = [
        dialect.make_directory_script(TARGET),
        dialect.digest_script(TARGET),
        _build(workers=4),
        run_registry.log_tail_script(TARGET, 200),
        run_registry.launch_script(
            target=TARGET, run_id=DEMO_RUN_ID, registry_commit=ROLLED_COMMIT
        ),
        dialect.result_script(TARGET),
        dialect.stop_script(DEMO_RUN_ID),
        dialect.CAPACITY_PROBE_SCRIPT,
        dialect.TOOLCHAIN_PROBE_SCRIPT,
        dialect.OBSERVE_SESSIONS_SCRIPT,
    ]
    assert PROLOGUE.startswith("set -eu\n")
    assert 'PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"' in PROLOGUE
    for script in scripts:
        assert script.startswith(PROLOGUE)


def _step(*argv: str) -> InstallStep:
    """An install step of the install phase."""
    return InstallStep(phase="install", argv=argv)


def _build(
    *,
    path: str = DEMO_PROJECT,
    install: tuple[InstallStep, ...] = (),
    workers: int = 6,
    loopback_unit: str | None = None,
) -> str:
    """Render the build script for one run under the fixture's roots.

    Args:
        path: The recipe's directory inside the export.
        install: The install steps.
        workers: The worker count.
        loopback_unit: The check's unit for a loopback-only project.

    Returns:
        The script's text.
    """
    return dialect.build_script(
        target=TARGET,
        path=path,
        workers=workers,
        ram_gb=7 * 0.35,
        install=install,
        cache_root="/s/cache",
        isolated_docker=False,
        agent="opus-demo-0929",
        loopback_unit=loopback_unit,
        shared_venv=False,
        artifact=None,
    )


class TestBuildScript:
    def test_it_runs_the_recipe_in_the_project_with_the_worker_count(self) -> None:
        body = _build()

        assert f"cd '{TARGET}/{DEMO_PROJECT}'\n" in body
        assert "PYTEST_XDIST_AUTO_NUM_WORKERS='6'\n" in body
        assert "CORVIS_TEST_MAX_WORKERS='6'\n" in body
        # The booked memory in Python's exact spelling, so the step reads back
        # the double admission weighed: 7 x 0.35 is 2.4499999999999997.
        assert "CORVIS_TEST_RAM_GB='2.4499999999999997'\n" in body
        assert f"CORVIS_FLEET_WORKSPACE={DEMO_PROJECT}\n" in body
        assert "CORVIS_FLEET_WORKSPACE=.\n" in _build(path="")
        assert f"CORVIS_FLEET_REGISTRY='{names.registry_directory(TARGET)}'\n" in body
        assert (
            "export npm_config_cache POETRY_CACHE_DIR POETRY_VIRTUALENVS_IN_PROJECT "
            "POETRY_KEYRING_ENABLED PLAYWRIGHT_BROWSERS_PATH PLAYWRIGHT_SKIP_BROWSER_GC "
            "PYTEST_XDIST_AUTO_NUM_WORKERS CORVIS_TEST_MAX_WORKERS CORVIS_TEST_RAM_GB "
            "BOARD_AGENT_LABEL "
            "CORVIS_FLEET_CACHE CORVIS_FLEET_WORKSPACE CORVIS_FLEET_REGISTRY\n"
        ) in body
        assert f"make check >> '{TARGET}/{names.RESULT_NAME}.log' 2>&1\n" in body

    def test_it_exports_the_submitter_s_label_and_refuses_one_outside_the_grammar(
        self,
    ) -> None:
        """MCPs board task 6c4516af A4: a fleet hold the suite takes is
        attributed to whoever asked for the run."""
        body = _build()

        assert "BOARD_AGENT_LABEL='opus-demo-0929'\n" in body
        with pytest.raises(ValueError, match="'Opus Demo' is outside the board's kebab-case"):
            dialect.build_script(
                target=TARGET,
                path=DEMO_PROJECT,
                workers=1,
                ram_gb=0.5,
                install=(),
                cache_root="/s/cache",
                isolated_docker=False,
                agent="Opus Demo",
                loopback_unit=None,
                shared_venv=False,
                artifact=None,
            )

    def test_a_root_project_runs_its_recipe_at_the_export_root(self) -> None:
        body = _build(path="")

        assert body.count(f"cd '{TARGET}'\n") == 2

    def test_it_points_npm_and_poetry_at_the_current_generation_and_playwright_at_the_cache(
        self,
    ) -> None:
        """MCPs board task 346abc45: the generation lines run first, and
        the virtualenv is the project's."""
        body = _build()

        generation = "".join(
            f"{line}\n"
            for line in tool_caches.sh_build_lines(
                tools="/s/cache/tools",
                marker=f"{TARGET}/{names.GENERATION_MARKER_NAME}",
                run_as="",
                says_began=True,
            )
        )
        assert body.startswith(PROLOGUE + generation)
        assert 'npm_config_cache="$tool_cache/npm"\n' in body
        assert 'POETRY_CACHE_DIR="$tool_cache/pypoetry"\n' in body
        assert "POETRY_VIRTUALENVS_IN_PROJECT='true'\n" in body
        assert 'PLAYWRIGHT_BROWSERS_PATH="$tool_cache/ms-playwright"\n' in body
        # MCPs board task b96f9da1: an install keeps every other revision, which
        # the generation bounds, rather than remove the ones whose runs are gone.
        assert "PLAYWRIGHT_SKIP_BROWSER_GC='1'\n" in body

    def test_it_turns_poetry_s_keyring_off_before_any_install(self) -> None:
        """MCPs board task c837fd8d: left on, poetry blocks on the D-Bus
        SecretService on a headless node, and the build times out inside
        ``poetry install``."""
        lines = _build(install=(_step("npm", "ci"),)).splitlines()

        keyring = lines.index("POETRY_KEYRING_ENABLED='false'")
        assert keyring < lines.index(f"printf '$ %s\\n' 'npm ci' >> '{names.log_path(TARGET)}'")

    def test_install_steps_run_at_the_root_before_the_recipe_and_end_it_when_they_fail(
        self,
    ) -> None:
        rebuild = InstallStep(phase="workspace-build", argv=("npm", "rebuild"))
        body = _build(install=(_step("npm", "ci"), rebuild))
        lines = body.splitlines()

        log = f"{TARGET}/{names.RESULT_NAME}.log"
        root = lines.index(f"cd '{TARGET}'")
        first = lines.index(f"npm ci >> '{log}' 2>&1")
        second = lines.index(f"npm rebuild >> '{log}' 2>&1")
        recipe = lines.index(f"cd '{TARGET}/{DEMO_PROJECT}'")
        assert root < first < second < recipe
        assert lines[first - 4 : first] == [
            f"printf '$ %s\\n' 'npm ci' >> '{log}'",
            'phase_started="$(date +%s)"',
            f"printf 'fleet-phase %s started %s\\n' 'install' {SH_UTC_STAMP} >> '{log}'",
            "set +e",
        ]
        assert lines[first + 1 : first + 6] == [
            "status=$?",
            "set -e",
            'phase_seconds="$(( $(date +%s) - phase_started ))"',
            f"printf 'fleet-phase %s ended %s after %s s, exit %s\\n' 'install' {SH_UTC_STAMP} "
            f'"$phase_seconds" "$status" >> \'{log}\'',
            'phases="${phases:+$phases,}install:${phase_seconds}s"',
        ]
        # A failed step still prints the run's summary, so its verdict says
        # which generation it read and how long the step took.
        assert lines[first + 6] == (
            f'if [ "$status" -ne 0 ]; then {sh_run_summary_line(log)}; '
            f"printf '%s\\n' \"$status\" > '{TARGET}/{names.RESULT_NAME}'; exit 0; fi"
        )
        assert f"'workspace-build' {SH_UTC_STAMP}" in lines[second - 2]

    def test_the_build_names_the_node_s_cache_for_install_steps_that_keep_state(self) -> None:
        """MCPs' fleet-prepare keeps a prepared tree under it (MCPs board
        task 74b13c20)."""
        lines = _build().splitlines()

        assert f"{CACHE_VARIABLE}='/s/cache'" in lines
        assert any(line.startswith("export ") and CACHE_VARIABLE in line for line in lines)

    def test_a_failing_suite_is_recorded_not_fatal(self) -> None:
        """The recipe runs with -e off and its status captured as the phase
        ``check``, so a red suite still writes the result file; everything
        around it stays fail-fast."""
        body = _build()
        lines = body.splitlines()

        recipe = f"make check >> '{TARGET}/{names.RESULT_NAME}.log' 2>&1"
        assert lines[lines.index(recipe) - 2].startswith("printf 'fleet-phase %s started %s")
        assert "'check'" in lines[lines.index(recipe) - 2]
        assert lines.index("set +e") < lines.index(recipe)
        assert lines.index(recipe) + 1 == lines.index("status=$?")
        assert lines.index("status=$?") + 1 == lines.index("set -e")
        assert lines[-2] == sh_run_summary_line(f"{TARGET}/{names.RESULT_NAME}.log")
        assert lines[-1] == f"printf '%s\\n' \"$status\" > '{TARGET}/{names.RESULT_NAME}'"


class TestResultAndStopScripts:
    def test_the_result_script_prints_status_and_mtime_or_nothing(self) -> None:
        body = dialect.result_script(TARGET)
        result = f"{TARGET}/{names.RESULT_NAME}"

        assert f"elif [ -f '{result}' ]; then" in body
        assert f"stat -c %Y '{result}'" in body
        assert 'printf \'%s %s\\n\' "$code" "$written"' in body

    def test_the_result_script_run_tells_unlaunched_from_running_from_ended(
        self, tmp_path: pathlib.Path
    ) -> None:
        """RUN under sh against a real directory (MCPs board task f02b144e):
        a directory the launch never wrote its unit-end script into is
        ``unlaunched``, though sending the read made the directory, while a
        launched one answers nothing until its status is written."""
        target = str(tmp_path / "run-1")
        read = tmp_path / "read.sh"
        read.write_text(dialect.result_script(target), encoding="utf-8")

        def answer() -> str:
            return subprocess.run(
                [*SH_INVOCATION, str(read)], capture_output=True, text=True, check=True
            ).stdout

        (tmp_path / "run-1").mkdir()
        unlaunched = answer()
        pathlib.Path(unit_end_path(target)).write_text("exit 0\n", encoding="utf-8")
        running = answer()
        status = tmp_path / "run-1" / names.RESULT_NAME
        status.write_text("0\n", encoding="utf-8")
        ended = answer()

        assert unlaunched == f"{dialect.UNLAUNCHED_ANSWER}\n"
        assert running == ""
        assert ended == f"0 {int(status.stat().st_mtime)}\n"

    def test_the_stop_script_stops_through_the_helper_and_always_reports(self) -> None:
        """systemctl stop of a collected unit exits 5; the cancel must still
        close the row, so the helper's stop, which exits 0 for a unit no
        longer active, is the script's one stop."""
        body = dialect.stop_script(DEMO_RUN_ID)
        unit = names.task_name(DEMO_RUN_ID)

        assert body == f"{PROLOGUE}{CHECK_UNIT} stop '{unit}'\nprintf 'stopped {unit}\\n'\n"


class TestTransportShape:
    def test_scripts_are_sh_and_run_through_bin_sh_by_path(self) -> None:
        assert dialect.script_path("/s", "build") == "/s/build.sh"
        assert SH_INVOCATION == ("/bin/sh",)

    def test_the_write_command_creates_the_parent_and_streams_stdin(self) -> None:
        command = dialect.write_command("/s/run-1/x.sh")

        assert command == "mkdir -p \"$(dirname '/s/run-1/x.sh')\" && cat > '/s/run-1/x.sh'"

    def test_the_directory_script_is_mkdir_p(self) -> None:
        assert dialect.make_directory_script("/s/run-1").endswith("mkdir -p /s/run-1\n")
        assert dialect.make_directory_script("/s/run 1").endswith("mkdir -p '/s/run 1'\n")

    def test_the_digest_script_digests_the_landed_archive_and_does_not_extract(self) -> None:
        body = dialect.digest_script(TARGET)

        assert body == (f"{PROLOGUE}sha256sum '{TARGET}/{names.ARCHIVE_NAME}' | cut -d ' ' -f 1\n")

    def test_echo_is_printf_of_a_quoted_literal(self) -> None:
        assert dialect.echo_command("installing make") == "printf '%s\\n' 'installing make'"

    def test_the_toolchain_probe_asks_python3_and_reports_it_as_python(self) -> None:
        """The contract names the interpreter ``python``; the Makefile prologue
        calls ``python3``, so that is what is asked."""
        body = dialect.TOOLCHAIN_PROBE_SCRIPT

        assert "report python python3\n" in body
        # go left with the fleet's one Go module (MCPs board task e4187d58).
        assert "report go " not in body
        # cargo is asked with the Rust check's toolchain (test_dialect_linux_rust).
        asked = ("poetry", "git", "make", "node", "ffmpeg", "tar", "apt-get", "pipx")
        for tool in asked:
            assert f"report {tool} {tool}\n" in body
        assert "printf 'cxx=yes=%s\\n' \"$(g++ -dumpfullversion)\"\n" in body
        # The docker line asks execdocker's own socket, never the PATH's
        # docker, which is the stack's daemon on diphtheria (6c4516af).
        assert "sudo -n -u execdocker docker -H" in body
        assert "*name=rootless*)\n" in body
        assert "sudo -n -u execdocker docker compose version" in body
        assert "sudo -n -u execdocker docker buildx version" in body

    def test_the_fleet_directory_is_the_literal_home_path(self) -> None:
        """The write command single-quotes the path, so ``~`` would be a
        directory called ``~``; the account's home is spelled out."""
        assert dialect.fleet_directory("corvis") == "/home/corvis/.fleet"
        assert dialect.script_path(dialect.fleet_directory("corvis"), "observe-sessions") == (
            "/home/corvis/.fleet/observe-sessions.sh"
        )


@pytest.mark.host_linux
class TestForRealUnderSh:
    """The probes and the reassembly, executed by /bin/sh on this machine."""

    def run_script(self, tmp_path: pathlib.Path, body: str) -> str:
        """Write a script under tmp_path and run it by path.

        Args:
            tmp_path: Where to write it.
            body: The script's text.

        Returns:
            Its standard output.
        """
        script = tmp_path / "script.sh"
        script.write_text(body, encoding="utf-8")
        completed = subprocess.run(
            [*SH_INVOCATION, str(script)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert completed.returncode == 0, completed.stderr
        return completed.stdout

    def test_the_toolchain_probe_reports_every_tool(self, tmp_path: pathlib.Path) -> None:
        fields = fields_of(self.run_script(tmp_path, dialect.TOOLCHAIN_PROBE_SCRIPT))

        assert set(fields) == {
            "python",
            "poetry",
            "git",
            "make",
            "node",
            "ffmpeg",
            "tar",
            "cargo",
            "cxx",
            "docker",
            "gpu",
            "testdb",
            "hooks",
            "chrome",
            "pdftotext",
            "nixos-test",
            "netns",
            "apt-get",
            "pipx",
        }
        assert fields["python"].startswith("yes=Python 3.")
        for value in fields.values():
            assert value.startswith(("yes=", "no="))

    def test_the_cxx_line_carries_g_plus_plus_s_bare_version(self, tmp_path: pathlib.Path) -> None:
        """A g++ ahead on PATH answers -dumpfullversion as diphtheria's did
        (13.3.0, 2026-09-27), and the probe line carries exactly that, which
        is the shape :func:`fleet.contracts.capability.measured` reads."""
        tools = tmp_path / "tools"
        tools.mkdir()
        fake = tools / "g++"
        fake.write_bytes(b'#!/bin/sh\n[ "$1" = "-dumpfullversion" ] && echo 13.3.0\n')
        fake.chmod(0o755)
        body = dialect.TOOLCHAIN_PROBE_SCRIPT.replace(
            PROLOGUE, PROLOGUE + f"PATH='{tools.as_posix()}':$PATH\n", 1
        )
        fields = fields_of(self.run_script(tmp_path, body))

        assert fields["cxx"] == "yes=13.3.0"

    def test_the_digest_script_prints_the_landed_bytes_digest_and_leaves_them(
        self, tmp_path: pathlib.Path
    ) -> None:
        payload = b"\x1f\x8b" + bytes(range(256)) * 3
        target = tmp_path / "run-1"
        target.mkdir()
        (target / names.ARCHIVE_NAME).write_bytes(payload)

        output = self.run_script(tmp_path, dialect.digest_script(str(target)))

        assert output == f"{hashlib.sha256(payload).hexdigest()}\n"
        assert (target / names.ARCHIVE_NAME).read_bytes() == payload

    @pytest.mark.parametrize(
        ("recipe_exit", "install_exit", "expected_result"),
        [
            (0, 0, "0"),
            (2, 0, "2"),
            (0, 3, "3"),
        ],
    )
    def test_build_script_runs_teardown_on_pass_fail_and_install_failure(
        self,
        tmp_path: pathlib.Path,
        recipe_exit: int,
        install_exit: int,
        expected_result: str,
    ) -> None:
        """Real sh execution of build_script with teardown (MCPs board task 51b30b5d)."""
        target = tmp_path / "run-1"
        pkg = target / "pkg"
        pkg.mkdir(parents=True)
        cache_root = tmp_path / "cache"
        (pkg / "Makefile").write_text(
            f".PHONY: check\ncheck:\n\t@exit {recipe_exit}\n",
            encoding="utf-8",
        )
        (target / "setup.sh").write_text(
            f"#!/bin/sh\necho prepared > '{target}/db.state'\nexit {install_exit}\n",
            encoding="utf-8",
        )
        (target / "teardown.sh").write_text(
            f"#!/bin/sh\nrm -f '{target}/db.state'\necho dropped > '{target}/dropped.state'\n",
            encoding="utf-8",
        )
        body = dialect.build_script(
            target=str(target),
            path="pkg",
            workers=1,
            ram_gb=1.0,
            install=(InstallStep(phase="test-database", argv=("sh", "setup.sh")),),
            cache_root=str(cache_root),
            isolated_docker=False,
            agent="opus-demo-0929",
            loopback_unit=None,
            shared_venv=False,
            artifact=None,
            teardown=(InstallStep(phase="test-database-drop", argv=("sh", "teardown.sh")),),
        )
        self.run_script(tmp_path, body)

        assert (target / names.RESULT_NAME).read_text(encoding="utf-8").strip() == expected_result
        assert not (target / "db.state").exists()
        assert (target / "dropped.state").read_text(encoding="utf-8").strip() == "dropped"
        log_text = pathlib.Path(names.log_path(str(target))).read_text(encoding="utf-8")
        assert "fleet-phase test-database-drop ended " in log_text
        assert "test-database-drop:" in log_text


class TestBuildTeardown:
    def test_refuses_teardown_on_isolated_docker_builds(self) -> None:
        drop = InstallStep(phase="test-database-drop", argv=("true",))
        with pytest.raises(ValueError, match="isolated docker builds do not support teardown"):
            dialect.build_script(
                target=TARGET,
                path=DEMO_PROJECT,
                workers=2,
                ram_gb=1.0,
                install=(),
                cache_root="/s/cache",
                isolated_docker=True,
                agent="opus-demo-0929",
                loopback_unit=None,
                shared_venv=False,
                artifact=None,
                teardown=(drop,),
            )

    def test_shared_venv_teardown_closes_lock_descriptor(self) -> None:
        drop = InstallStep(phase="test-database-drop", argv=("make", "-s", "test-database-drop"))
        body = dialect.build_script(
            target=TARGET,
            path=DEMO_PROJECT,
            workers=2,
            ram_gb=1.0,
            install=(),
            cache_root="/s/cache",
            isolated_docker=False,
            agent="opus-demo-0929",
            loopback_unit=None,
            shared_venv=True,
            artifact=None,
            teardown=(drop,),
        )
        assert "run_teardown() {" in body
        assert "make -s test-database-drop 9>&-" in body
