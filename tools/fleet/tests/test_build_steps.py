"""The slowest docker build steps a transcript timed (MCPs board task eb6586e4).

The lines are BuildKit's ``--progress plain`` output for grandma-api's
runtime image, with the step numbers and seconds of its cold build on
colossus on 2026-11-01 (133 s in all): the builder and runtime stages build
side by side, so their titles interleave and are printed again when a step
resumes, and the export reports its progress under its own number.
"""

from __future__ import annotations

import pathlib
import subprocess

from fleet.core.build_steps import (
    PREBUILD_LOG_RELATIVE,
    prebuild_pointer_path,
    read_build_steps,
    sh_stop_prebuild_steps_lines,
)

BUILD_DEFINITION = "#1 [internal] load build definition from Dockerfile\n"

COLD_BUILD = (
    BUILD_DEFINITION + "#1 transferring dockerfile: 4.21kB done\n"
    "#1 DONE 0.0s\n"
    "#6 [builder  1/10] FROM docker.io/library/python:3.11.9-slim-bookworm@sha256:8fb0991\n"
    "#6 DONE 3.1s\n"
    "#8 [builder  2/10] RUN apt-get update     && apt-get install -y build-essential curl\n"
    "#9 [runtime-base 2/9] RUN apt-get update     && apt-get install -y ffmpeg\n"
    "#8 1.322 Fetched 9398 kB in 1s (8059 kB/s)\n"
    "#9 7.941 Fetched 132 MB in 5s (26.2 MB/s)\n"
    "#8 DONE 19.1s\n"
    "#10 [builder  3/10] RUN pip install --upgrade pip     && pip install poetry==1.8.3\n"
    "#9 [runtime-base 2/9] RUN apt-get update     && apt-get install -y ffmpeg\n"
    "#9 DONE 24.9s\n"
    "#10 DONE 7.9s\n"
    "#11 [runtime-base 3/9] RUN addgroup --system app\n"
    "#11 CACHED\n"
    "#13 [runtime-base 5/9] RUN pip install --extra-index-url https://download.pytorch.org\n"
    "#13 11.63    184.1/184.1 MB 36.8 MB/s eta 0:00:00\n"
    "#13 DONE 33.0s\n"
    "#23 [runtime-base 8/9] RUN pip install --extra-index-url https://download.pytorch.org\n"
    "#23 DONE 27.8s\n"
    "#25 exporting to image\n"
    "#25 exporting layers 25.6s done\n"
    "#25 naming to docker.io/library/eb6586e4-cold:measure done\n"
    "#25 DONE 40.3s\n"
)


def test_every_titled_step_counts_and_the_export_was_this_build_s_slowest() -> None:
    assert read_build_steps(COLD_BUILD) == (
        "exporting-to-image:40s,runtime-base-5/9-RUN-pip:33s,runtime-base-8/9-RUN-pip:28s"
    )


def test_a_from_step_loses_its_tag_and_digest() -> None:
    tail = (
        "#6 [builder  1/10] FROM docker.io/library/python:3.11.9-slim-bookworm@sha256:8fb0991\n"
        "#6 DONE 3.1s\n"
    )
    assert read_build_steps(tail) == "builder-1/10-FROM-docker.io/library/python:3s"


def test_a_step_whose_title_left_the_tail_is_not_counted() -> None:
    tail = "#20 DONE 33.0s\n#21 [api 1/1] RUN true\n#21 DONE 1.0s\n"
    assert read_build_steps(tail) == "api-1/1-RUN-true:1s"


def test_a_second_build_names_its_steps_afresh() -> None:
    tail = (
        BUILD_DEFINITION + "#5 exporting to image\n#5 DONE 2.0s\n"
        f"{BUILD_DEFINITION}#5 [runtime 2/3] COPY\n#5 DONE 9.0s\n"
        f"{BUILD_DEFINITION}#5 resolving provenance for metadata file\n#5 DONE 4.0s\n"
    )
    assert read_build_steps(tail) == (
        "runtime-2/3-COPY:9s,resolving-provenance-for:4s,exporting-to-image:2s"
    )


def test_a_tie_is_broken_by_name() -> None:
    tail = "#2 [b 1/1] RUN x\n#2 DONE 4.0s\n#3 [a 1/1] RUN y\n#3 DONE 4.0s\n"
    assert read_build_steps(tail) == "a-1/1-RUN-y:4s,b-1/1-RUN-x:4s"


def test_a_tail_with_no_timed_step_is_unread() -> None:
    assert read_build_steps("#11 [runtime-base 3/9] RUN addgroup\n#11 CACHED\n") == "unread"
    assert read_build_steps("8 passed in 31.02s\n") == "unread"


def test_stop_prebuild_steps_reads_direct_isolated_and_absent_accounts(
    tmp_path: pathlib.Path,
) -> None:
    target = tmp_path / "run"
    target.mkdir()
    script = "; ".join(sh_stop_prebuild_steps_lines(target=str(target), exec_user="execdocker"))

    # Absent prebuild account prints nothing.
    empty = subprocess.run(
        ["sh", "-eu", "-c", script], capture_output=True, text=True, check=True, timeout=10
    )
    assert empty.stdout == ""

    # Direct prebuild.log keeps BuildKit titles and DONE lines and drops timed output noise.
    direct = target / PREBUILD_LOG_RELATIVE
    direct.parent.mkdir(parents=True)
    direct.write_text(
        "#1 [internal] load build definition from Dockerfile\n"
        "#1 DONE 0.1s\n"
        "#12 [builder 3/5] RUN npm ci\n"
        "#12 4.56 added 500 packages\n"
        "#12 DONE 42.4s\n",
        encoding="utf-8",
    )
    direct_out = subprocess.run(
        ["sh", "-eu", "-c", script], capture_output=True, text=True, check=True, timeout=10
    )
    assert "#12 4.56" not in direct_out.stdout
    assert read_build_steps(direct_out.stdout) == "builder-3/5-RUN-npm:42s,internal-load-build:0s"

    # Isolated pointer reads via sudo -n -u execdocker when present and prints nothing when absent.
    tools = tmp_path / "bin"
    tools.mkdir()
    sudo = tools / "sudo"
    sudo.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-n" ] && [ "$2" = "-u" ] && [ "$3" = "execdocker" ]; then\n'
        "  shift 3\n"
        '  exec "$@"\n'
        "fi\n"
        "exit 99\n",
        encoding="utf-8",
    )
    sudo.chmod(0o755)
    isolated = tmp_path / "execdocker-stage" / "prebuild.log"
    pathlib.Path(prebuild_pointer_path(str(target))).write_text(f"{isolated}\n", encoding="utf-8")
    iso_script = f'PATH="{tools}:$PATH"\n{script}'

    missing_iso = subprocess.run(
        ["sh", "-eu", "-c", iso_script], capture_output=True, text=True, check=True, timeout=10
    )
    assert missing_iso.stdout == ""

    isolated.parent.mkdir(parents=True)
    isolated.write_text(
        "#1 [internal] load build definition from Dockerfile\n"
        "#1 DONE 0.1s\n"
        "#25 exporting to image\n"
        "#25 DONE 65.7s\n",
        encoding="utf-8",
    )
    iso_out = subprocess.run(
        ["sh", "-eu", "-c", iso_script], capture_output=True, text=True, check=True, timeout=10
    )
    assert read_build_steps(iso_out.stdout) == "exporting-to-image:66s,internal-load-build:0s"
