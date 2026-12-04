"""The build's last line, executed and read back (MCPs board tasks abb0a10e, 74d10d85).

The generation lines, two phases and the summary line run under this host's
bash against a cache root under ``tmp_path``, as a build does, and the
transcript they leave is read by the verdict: so a run that begins its
generation, one that reads it after, and the phases each took are what
``sh`` produced, not what the text looks like.
"""

from __future__ import annotations

import pathlib
import subprocess

from fleet.core import names, verdict
from fleet.core.phase_markers import sh_phase_lines
from fleet.core.run_summary import (
    RUN_SUMMARY_MARKER,
    UNREAD,
    RunSummary,
    read_run_summary,
    sh_run_summary_line,
)
from fleet.core.tool_caches import sh_build_lines


def _build(tmp_path: pathlib.Path, run: str, *, install: str = "true") -> str:
    """Run one build's generation, deps and check phases and its summary.

    Args:
        tmp_path: Holds the cache root and the run directories.
        run: The run directory's name.
        install: The deps phase's command line.

    Returns:
        The transcript the build left.
    """
    target = tmp_path / run
    target.mkdir()
    log = names.log_path(target.as_posix())
    lines = [
        "set -eu",
        *sh_build_lines(
            tools=f"'{(tmp_path / 'cache' / 'tools').as_posix()}'",
            marker=f"'{target.as_posix()}/{names.GENERATION_MARKER_NAME}'",
            run_as="",
            says_began=True,
        ),
        *sh_phase_lines(phase="deps", command=install, log=log),
        *sh_phase_lines(phase="check", command="echo suite", log=log),
        sh_run_summary_line(log),
    ]
    ran = subprocess.run(
        ["bash", "-c", "\n".join(lines) + "\n"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert ran.returncode == 0, ran.stderr
    return pathlib.Path(log).read_text(encoding="utf-8")


def test_the_first_build_says_it_began_the_generation_and_a_later_one_that_it_did_not(
    tmp_path: pathlib.Path,
) -> None:
    first = read_run_summary(_build(tmp_path, "run-1"))
    second = read_run_summary(_build(tmp_path, "run-2"))

    current = (tmp_path / "cache" / "tools" / names.CURRENT_GENERATION_NAME).read_text(
        encoding="utf-8"
    )
    assert first["generation"] == current.strip()
    assert first["began"] == "yes"
    assert second["generation"] == first["generation"]
    assert second["began"] == "no"
    assert [entry.split(":")[0] for entry in first["phases"].split(",")] == ["deps", "check"]
    assert all(entry.endswith("s") for entry in first["phases"].split(","))


def test_the_summary_names_each_store_its_transcript_says_resolved_in_order(
    tmp_path: pathlib.Path,
) -> None:
    # Lines as maketools prints them, one prefixed the way vitest prefixes a
    # child's output, and one whose outcome is no outcome a store prints.
    printed = (
        "printf '%s\\n'"
        " 'fleet-prepare: no stored install for input key cd861b07ed18; running npm ci'"
        " 'fleet-store install built key cd861b07ed18'"
        " 'fleet-store build seeded key f253b0fedbd0'"
        " 'stdout | tests/deploy.test.ts > fleet-store images restored key dcdbbe8ea948'"
        " 'fleet-store images cached key dcdbbe8ea948'"
    )

    summary = read_run_summary(_build(tmp_path, "run-1", install=printed))

    assert summary["stores"] == "install:built,build:seeded,images:restored"


def test_a_build_whose_transcript_names_no_store_reads_its_stores_unread(
    tmp_path: pathlib.Path,
) -> None:
    transcript = _build(tmp_path, "run-1")

    assert transcript.splitlines()[-1].endswith(f" stores={UNREAD}")
    assert read_run_summary(transcript)["stores"] == UNREAD


def test_the_summary_is_the_transcript_s_last_line(tmp_path: pathlib.Path) -> None:
    transcript = _build(tmp_path, "run-1").splitlines()

    assert transcript[-1].startswith(f"{RUN_SUMMARY_MARKER}: generation=")
    assert transcript[-2].startswith("fleet-phase check ended ")


def test_the_verdict_carries_the_three_fields_last() -> None:
    tail = (
        "=== ALL CHECKS PASSED ===\n"
        f"{RUN_SUMMARY_MARKER}: generation=1793525277 began=yes "
        "phases=deps:7s,deps:46s,check:214s stores=install:built,build:restored\n"
    )
    judged = verdict.judge(
        job_id="147f0920-db7b-4785-a70c-6a6b7a6a5ed6",
        project="libs/covenant_ml",
        sha="fd98be1b885b29a3efd86fde35b944f250fc4616",
        node="serendipity",
        exit_code=0,
        tail=tail,
        ended_unix=1793525544,
        log_path="/home/corvis/fleet/stage/logs/libs-covenant_ml-serendipity-1793525263.log",
        results_path="/home/corvis/fleet/stage/logs/libs-covenant_ml-serendipity-1793525263.results",
        run_id="libs-covenant_ml-serendipity-1793525263",
        workers=3,
    )

    assert verdict.render_verdict(judged).endswith(
        " ci=unread dispatch=unread vmtests=unread drivers=unread generation=1793525277 began=yes"
        " phases=deps:7s,deps:46s,check:214s stores=install:built,build:restored"
        " steps=unread registry=unread artifact=unread"
        " mutation=unread stalls=unread containers=unread"
        " results=serendipity:/home/corvis/fleet/stage/logs/"
        "libs-covenant_ml-serendipity-1793525263.results"
    )


def test_a_transcript_without_the_line_reads_unread() -> None:
    assert read_run_summary("fleet-phase check ended\n") == RunSummary(
        generation=UNREAD, began=UNREAD, phases=UNREAD, stores=UNREAD
    )


def test_a_build_with_no_phase_says_none(tmp_path: pathlib.Path) -> None:
    # A build's transcript exists before its summary: the generation's lines
    # open it, and the summary reads it for its stores.
    transcript = tmp_path / "result.txt.log"
    transcript.write_text("", encoding="utf-8")
    log = transcript.as_posix()
    script = "\n".join(["set -eu", "generation=1 generation_began=no", sh_run_summary_line(log)])
    ran = subprocess.run(
        ["bash", "-c", script + "\n"], capture_output=True, text=True, check=False, timeout=60
    )
    assert ran.returncode == 0, ran.stderr
    assert read_run_summary(pathlib.Path(log).read_text(encoding="utf-8"))["phases"] == "none"
