"""A build stopped at its budget still reports its phases (MCPs board task ea0b4bdf).

Every case records a stop's instant where the unit's stopping script does
(:func:`fleet.core.lane_budget.stopped_path`), executes the settle's own tail
read (:func:`fleet.core.run_registry.log_tail_script`) under ``sh`` against
the transcript, and reads what it printed back through the verdict's own
readers (MCPs board task 61dd2bd4). The expected seconds are read off the
transcript's phase lines or worked from their instants here, never taken from
what the lines printed.
"""

from __future__ import annotations

import os
import pathlib
import random
import re
import signal
import subprocess
import time
from datetime import UTC, datetime, timedelta

import pytest

from fleet.core import run_registry, verdict
from fleet.core.check_result import encode_check_result
from fleet.core.dialect import SH_INVOCATION
from fleet.core.lane_budget import stopped_path
from fleet.core.phase_markers import sh_phase_lines
from fleet.core.run_summary import (
    RUN_SUMMARY_MARKER,
    STOP_PHASES_MARKER,
    STOP_STORES_MARKER,
    UNREAD,
    PhaseSeconds,
    phase_seconds,
    read_run_summary,
    sh_run_summary_line,
)

#: How the phase lines spell an instant.
STAMP = "%Y-%m-%dT%H:%M:%SZ"


def _epoch(stamp: str) -> int:
    """A phase line's instant in whole seconds since the epoch, read by Python."""
    return int(datetime.strptime(stamp, STAMP).replace(tzinfo=UTC).timestamp())


def _read(log: pathlib.Path, stopped: int) -> str:
    """Record a stop beside a transcript and run the settle's tail read over it.

    Args:
        log: The transcript, ``<target>/result.txt.log``, never written.
        stopped: The stop's instant in whole seconds since the epoch.

    Returns:
        What the tail read printed, the tail the verdict judges.
    """
    target = log.parent.as_posix()
    pathlib.Path(stopped_path(target)).write_text(f"{stopped}\n", encoding="utf-8")
    script = log.parent / "tail.sh"
    script.write_text(
        run_registry.log_tail_script(target, verdict.LOG_TAIL_LINES), encoding="utf-8"
    )
    ran = subprocess.run(
        [*SH_INVOCATION, script.as_posix()], capture_output=True, text=True, check=False, timeout=30
    )
    assert ran.returncode == 0, ran.stderr
    return ran.stdout


def _stop(log: pathlib.Path, stopped: int) -> str:
    """Run the tail read over a stopped build's transcript and return its last line."""
    return _read(log, stopped).splitlines()[-1]


#: Fleet job 3ebeb953's phase lines and the lines around its stop, verbatim
#: from lenovold:/home/corvis/fleet/stage/logs/MCPs-wiki-check-mcp-lenovold-1796368242.log
#: (lines 2-8, 146-148, 173-183 and 218), with the build's own output between
#: them cut. Its lane began at 07:10:49Z and was charged 301 s, so the stop
#: began at 07:15:50Z: install 5 s, workspace-build 201 s and test-database
#: 10 s by their ended lines, and check 07:14:25Z to 07:15:50Z, 85 s, while
#: the locked check's own setup, test and lint ran inside it.
COLD_STOP_TRANSCRIPT = """\
fleet-phase install started 2026-12-04T07:10:49Z
fleet-prepare: install restored from the stored install
fleet-phase install ended 2026-12-04T07:10:54Z after 5 s, exit 0
fleet-phase workspace-build started 2026-12-04T07:10:54Z
fleet-prepare: Built 12 consumed workspace(s) in 7 bounded waves, 193.4s elapsed
fleet-phase workspace-build ended 2026-12-04T07:14:15Z after 201 s, exit 0
fleet-phase test-database started 2026-12-04T07:14:15Z
fleet-phase test-database ended 2026-12-04T07:14:25Z after 10 s, exit 0
fleet-phase check started 2026-12-04T07:14:25Z
fleet-phase setup started 2026-12-04T07:14:25Z
fleet-phase setup ended 2026-12-04T07:14:27Z after 2 s, exit 0
fleet-phase test started 2026-12-04T07:14:27Z
fleet-phase lint started 2026-12-04T07:14:27Z
 ✓ tests/checks-runner.test.ts (7 tests) 472ms
CHECK STOPPED AT ITS BUDGET: fleet-MCPs-wiki-check-mcp-lenovold-1796368242 was still running \
when its 300s budget was spent, so it fails and every process it started is being stopped.
"""

#: What :data:`COLD_STOP_TRANSCRIPT` spent, as its docstring works it out.
COLD_STOP_PHASES = "install:5s,workspace-build:201s,test-database:10s,check:85s"


def test_fleet_job_3ebeb953_reports_its_cold_build_and_its_suite_up_to_the_stop(
    tmp_path: pathlib.Path,
) -> None:
    log = tmp_path / "result.txt.log"
    log.write_text(COLD_STOP_TRANSCRIPT, encoding="utf-8")

    line = _stop(log, _epoch("2026-12-04T07:15:50Z"))

    assert line == f"{STOP_PHASES_MARKER}: {COLD_STOP_PHASES}"
    tail = _read(log, _epoch("2026-12-04T07:15:50Z"))
    assert read_run_summary(tail) == {
        "generation": UNREAD,
        "began": UNREAD,
        "phases": COLD_STOP_PHASES,
        "stores": UNREAD,
    }
    assert phase_seconds(read_run_summary(tail)) == [
        PhaseSeconds(phase="install", seconds=5),
        PhaseSeconds(phase="workspace-build", seconds=201),
        PhaseSeconds(phase="test-database", seconds=10),
        PhaseSeconds(phase="check", seconds=85),
    ]


def test_a_stopped_build_names_the_stores_it_resolved_cold_beside_its_phases(
    tmp_path: pathlib.Path,
) -> None:
    # Fleet job 92ab2bd4's install began with no stored install for its key
    # (pendragon, 2026-12-03, run MCPs-execution-deploy-pendragon-1796338649),
    # here with the store lines maketools now prints as each store resolves.
    log = tmp_path / "result.txt.log"
    log.write_text(
        "fleet-phase install started 2026-12-03T22:57:38Z\n"
        "fleet-prepare: no stored install for input key cf4887bbeda9; running npm ci\n"
        "fleet-store install built key cf4887bbeda9\n"
        "fleet-phase install ended 2026-12-03T22:59:06Z after 88 s, exit 0\n"
        "fleet-phase workspace-build started 2026-12-03T22:59:06Z\n"
        "fleet-store build built key 4c653d34beea\n"
        "fleet-phase workspace-build ended 2026-12-03T23:00:03Z after 57 s, exit 0\n"
        "fleet-phase check started 2026-12-03T23:00:03Z\n"
        "stdout | tests/deploy.test.ts > fleet-store images built key dcdbbe8ea948\n",
        encoding="utf-8",
    )

    tail = _read(log, _epoch("2026-12-03T23:02:39Z"))

    assert tail.splitlines()[-2] == (
        f"{STOP_STORES_MARKER}: install:built,build:built,images:built"
    )
    assert read_run_summary(tail) == {
        "generation": UNREAD,
        "began": UNREAD,
        "phases": "install:88s,workspace-build:57s,check:156s",
        "stores": "install:built,build:built,images:built",
    }


def test_the_verdict_line_and_the_typed_result_carry_a_stopped_run_s_phases(
    tmp_path: pathlib.Path,
) -> None:
    log = tmp_path / "result.txt.log"
    log.write_text(COLD_STOP_TRANSCRIPT, encoding="utf-8")
    tail = _read(log, _epoch("2026-12-04T07:15:50Z"))
    retained = "/home/corvis/fleet/stage/logs/MCPs-wiki-check-mcp-lenovold-1796368242.log"

    judged = verdict.judge(
        job_id="3ebeb953-eac8-421c-aaf0-3d1676b59804",
        project="MCPs/wiki-check-mcp",
        sha="39ac547088000a105dc1c197300a13c0586b6372",
        node="lenovold",
        exit_code=3,
        tail=tail,
        ended_unix=_epoch("2026-12-04T07:15:51Z"),
        log_path=retained,
        results_path=retained.replace(".log", ".results"),
        run_id="MCPs-wiki-check-mcp-lenovold-1796368242",
        workers=2,
    )
    result = encode_check_result(
        tail=tail,
        run_id="MCPs-wiki-check-mcp-lenovold-1796368242",
        node="lenovold",
        started_unix=_epoch("2026-12-04T07:10:49Z"),
        ended_unix=_epoch("2026-12-04T07:15:51Z"),
        results_path=retained.replace(".log", ".results"),
        transcript_path=retained,
    )

    assert f" generation=unread began=unread phases={COLD_STOP_PHASES} " in (
        verdict.render_verdict(judged)
    )
    assert result["phases"] == [
        {"phase": "install", "seconds": 5},
        {"phase": "workspace-build", "seconds": 201},
        {"phase": "test-database", "seconds": 10},
        {"phase": "check", "seconds": 85},
    ]


def _wait_for(log: pathlib.Path, text: str) -> None:
    """Return once the transcript holds ``text``, failing after 20 s."""
    deadline = time.monotonic() + 20
    while not (log.exists() and text in log.read_text(encoding="utf-8")):
        assert time.monotonic() < deadline, f"the build never wrote {text!r}"
        time.sleep(0.05)


def test_a_lane_stopped_inside_its_check_counts_each_lane_phase_once(
    tmp_path: pathlib.Path,
) -> None:
    """A real build runs install and test-database, then a check whose own
    setup ended and whose test and lint are still running inside it."""
    log = tmp_path / "result.txt.log"
    path = log.as_posix()
    lint = tmp_path / "lint.sh"
    lint.write_text(
        "\n".join(["set -eu", *sh_phase_lines(phase="lint", command="sleep 60", log=path)]) + "\n",
        encoding="utf-8",
    )
    check = tmp_path / "check.sh"
    check.write_text(
        "\n".join(
            [
                "set -eu",
                *sh_phase_lines(phase="setup", command="true", log=path),
                *sh_phase_lines(phase="test", command=f"sh '{lint}'", log=path),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    build = [
        "set -eu",
        *sh_phase_lines(phase="install", command="true", log=path),
        *sh_phase_lines(phase="test-database", command="true", log=path),
        *sh_phase_lines(phase="check", command=f"sh '{check}'", log=path),
    ]
    running = subprocess.Popen(["sh", "-c", "\n".join(build) + "\n"], start_new_session=True)
    try:
        _wait_for(log, "fleet-phase lint started")
        stopped = int(time.time())
        line = _stop(log, stopped)
    finally:
        os.killpg(running.pid, signal.SIGKILL)
        running.wait(timeout=10)

    transcript = log.read_text(encoding="utf-8")
    ended = {
        f"{line.group(1)}": f"{line.group(2)}"
        for line in re.finditer(r"^fleet-phase (\S+) ended \S+ after (\d+) s", transcript, re.M)
    }
    check_began = [
        f"{line.group(1)}"
        for line in re.finditer(r"^fleet-phase check started (\S+)$", transcript, re.M)
    ]
    assert len(check_began) == 1
    assert line == (
        f"{STOP_PHASES_MARKER}: install:{ended['install']}s,"
        f"test-database:{ended['test-database']}s,"
        f"check:{stopped - _epoch(check_began[0])}s"
    )
    assert RUN_SUMMARY_MARKER not in transcript


def test_a_phase_named_like_its_lane_inside_it_does_not_end_the_lane(
    tmp_path: pathlib.Path,
) -> None:
    log = tmp_path / "result.txt.log"
    log.write_text(
        "fleet-phase check started 2026-12-04T07:00:00Z\n"
        "fleet-phase check started 2026-12-04T07:00:01Z\n"
        "fleet-phase check ended 2026-12-04T07:00:02Z after 1 s, exit 0\n",
        encoding="utf-8",
    )

    assert _stop(log, _epoch("2026-12-04T07:00:10Z")) == f"{STOP_PHASES_MARKER}: check:10s"


@pytest.mark.parametrize(
    ("transcript", "stopped"),
    [
        pytest.param("make: *** [Makefile:17: check] Terminated\n", "07:00:10", id="no-phase"),
        pytest.param(
            "fleet-phase install ended 2026-12-04T07:00:05Z after 5 s, exit 0\n",
            "07:00:10",
            id="ended-unopened",
        ),
        pytest.param("fleet-phase install started yesterday\n", "07:00:10", id="stamp"),
        pytest.param(
            "fleet-phase install started 2026-12-04T07:00:00Z\n"
            "fleet-phase install ended 2026-12-04T07:00:05Z\n",
            "07:00:10",
            id="no-seconds",
        ),
        pytest.param(
            "fleet-phase install started 2026-12-04T07:00:00Z\n"
            "fleet-phase install ended 2026-12-04T07:00:05Z after 5.2 s, exit 0\n",
            "07:00:10",
            id="fractional-seconds",
        ),
        pytest.param(
            "fleet-phase check started 2026-12-04T07:00:20Z\n", "07:00:10", id="stop-before-start"
        ),
    ],
)
def test_phase_lines_that_do_not_pair_up_read_unread_never_none_or_zero(
    tmp_path: pathlib.Path, transcript: str, stopped: str
) -> None:
    log = tmp_path / "result.txt.log"
    log.write_text(transcript, encoding="utf-8")

    assert _stop(log, _epoch(f"2026-12-04T{stopped}Z")) == f"{STOP_PHASES_MARKER}: {UNREAD}"
    summary = read_run_summary(_read(log, _epoch(f"2026-12-04T{stopped}Z")))
    assert summary["phases"] == UNREAD
    assert phase_seconds(summary) == []


def test_the_running_phase_s_seconds_are_its_instant_s_distance_to_the_stop(
    tmp_path: pathlib.Path,
) -> None:
    """The ``awk`` turns a phase line's UTC instant into epoch seconds by
    the day count; Python's calendar is the reference, over the leap days,
    century and year ends named here and 60 instants drawn from 1970 to 2100."""
    named = [
        datetime(1970, 1, 1, tzinfo=UTC),
        datetime(2000, 2, 29, 23, 59, 59, tzinfo=UTC),
        datetime(2000, 3, 1, tzinfo=UTC),
        datetime(2024, 12, 31, 23, 59, 59, tzinfo=UTC),
        datetime(2100, 2, 28, 12, 0, 0, tzinfo=UTC),
        datetime(2100, 3, 1, 0, 0, 1, tzinfo=UTC),
    ]
    draw = random.Random(0xEA0B4BDF)
    span = int(datetime(2100, 12, 31, tzinfo=UTC).timestamp())
    drawn = [datetime.fromtimestamp(draw.randrange(span), tz=UTC) for _ in range(60)]
    for index, began in enumerate(named + drawn):
        elapsed = draw.randrange(0, 400)
        run = tmp_path / f"run-{index}"
        run.mkdir()
        log = run / "result.txt.log"
        log.write_text(f"fleet-phase check started {began.strftime(STAMP)}\n", encoding="utf-8")
        stopped = began + timedelta(seconds=elapsed)

        assert _stop(log, int(stopped.timestamp())) == f"{STOP_PHASES_MARKER}: check:{elapsed}s"


def test_a_build_that_printed_its_summary_is_read_from_it_and_the_last_stop_line_wins() -> None:
    summary = (
        f"{RUN_SUMMARY_MARKER}: generation=1793525277 began=no phases=deps:7s,check:214s"
        " stores=install:restored\n"
    )
    stops = f"{STOP_PHASES_MARKER}: install:3s\n{STOP_PHASES_MARKER}: install:5s,check:9s\n"

    assert read_run_summary(stops + summary)["phases"] == "deps:7s,check:214s"
    assert read_run_summary(summary + stops)["generation"] == "1793525277"
    assert read_run_summary(stops)["phases"] == "install:5s,check:9s"


#: Fleet job 0bd525e6's phase and store lines and its stop notice, verbatim
#: from pendragon:/home/corvis/fleet/stage/logs/MCPs-execution-deploy-pendragon-1796425498.log
#: (lines 2, 4, 6, 7, 36, 38, 39, 219, 220, 226-229 and 268), with the
#: build's own output between them cut. Its unit reached its runtime limit at
#: 2026-12-04T23:10:02Z (pendragon's journal, 'Service reached runtime time
#: limit. Stopping.' at 15:10:02-08:00): rehearsal-images 3 s, install 90 s
#: and workspace-build 54 s by their ended lines, and check 23:07:49Z to
#: 23:10:02Z, 133 s. Its install was built for a key the node had not stored
#: and its workspace build was seeded; its image prebuild never resolved.
STOPPED_0BD525E6 = """\
fleet-phase rehearsal-images started 2026-12-04T23:05:22Z
fleet-phase rehearsal-images ended 2026-12-04T23:05:25Z after 3 s, exit 0
fleet-phase install started 2026-12-04T23:05:25Z
fleet-prepare: fleet-store install built key 75c2a2b68766
fleet-phase install ended 2026-12-04T23:06:55Z after 90 s, exit 0
fleet-phase workspace-build started 2026-12-04T23:06:55Z
fleet-prepare: fleet-store build seeded key 164fc4f9d937
fleet-phase workspace-build ended 2026-12-04T23:07:49Z after 54 s, exit 0
fleet-phase check started 2026-12-04T23:07:49Z
fleet-phase setup started 2026-12-04T23:07:50Z
fleet-phase setup ended 2026-12-04T23:07:51Z after 1 s, exit 0
fleet-phase test started 2026-12-04T23:07:51Z
fleet-phase lint started 2026-12-04T23:07:51Z
CHECK STOPPED AT ITS BUDGET: fleet-MCPs-execution-deploy-pendragon-1796425498 was still running \
when its 300s budget was spent, so it fails and every process it started is being stopped.
"""


def test_fleet_job_0bd525e6_stopped_at_its_budget_reads_its_stores_and_phases(
    tmp_path: pathlib.Path,
) -> None:
    log = tmp_path / "result.txt.log"
    log.write_text(STOPPED_0BD525E6, encoding="utf-8")

    tail = _read(log, _epoch("2026-12-04T23:10:02Z"))

    assert tail.splitlines()[-2:] == [
        f"{STOP_STORES_MARKER}: install:built,build:seeded",
        f"{STOP_PHASES_MARKER}: rehearsal-images:3s,install:90s,workspace-build:54s,check:133s",
    ]
    assert read_run_summary(tail) == {
        "generation": UNREAD,
        "began": UNREAD,
        "phases": "rehearsal-images:3s,install:90s,workspace-build:54s,check:133s",
        "stores": "install:built,build:seeded",
    }
    assert log.read_text(encoding="utf-8") == STOPPED_0BD525E6


#: Fleet job 22768a98's three store lines, verbatim from
#: pendragon:/home/corvis/fleet/stage/logs/MCPs-execution-deploy-pendragon-1796424562.log
#: (lines 7, 39 and 379), a cold execution-deploy that finished within its
#: budget: the install built, the workspace build seeded and the rehearsal
#: images built, in that order.
STORES_22768A98 = """\
fleet-prepare: fleet-store install built key 1adf5d7db7b8
fleet-prepare: fleet-store build seeded key 68ed01bcc786
execution-prebuild: fleet-store images built key 6ad8655f77f0
"""

#: The summary line the same build printed last (line 1162 of that transcript).
SUMMARY_22768A98 = (
    "FLEET_RUN: generation=1796173172 began=no phases=rehearsal-images:1s,install:29s,"
    "workspace-build:67s,check:113s stores=install:built,build:seeded,images:built"
)


def test_fleet_job_22768a98_finished_prints_and_reads_its_stores_on_its_summary(
    tmp_path: pathlib.Path,
) -> None:
    log = tmp_path / "result.txt.log"
    log.write_text(STORES_22768A98, encoding="utf-8")
    build = "\n".join(
        [
            "set -eu",
            "generation=1796173172",
            "generation_began=no",
            "phases=rehearsal-images:1s,install:29s,workspace-build:67s,check:113s",
            sh_run_summary_line(log.as_posix()),
        ]
    )
    built = subprocess.run(
        [*SH_INVOCATION, "-c", build], capture_output=True, text=True, check=False, timeout=30
    )
    assert built.returncode == 0, built.stderr
    assert log.read_text(encoding="utf-8") == f"{STORES_22768A98}{SUMMARY_22768A98}\n"
    tail = (tmp_path / "tail.sh").as_posix()
    pathlib.Path(tail).write_text(
        run_registry.log_tail_script(tmp_path.as_posix(), verdict.LOG_TAIL_LINES),
        encoding="utf-8",
    )

    read = subprocess.run(
        [*SH_INVOCATION, tail], capture_output=True, text=True, check=False, timeout=30
    )

    assert read.returncode == 0, read.stderr
    assert STOP_STORES_MARKER not in read.stdout
    assert read_run_summary(read.stdout) == {
        "generation": "1796173172",
        "began": "no",
        "phases": "rehearsal-images:1s,install:29s,workspace-build:67s,check:113s",
        "stores": "install:built,build:seeded,images:built",
    }
