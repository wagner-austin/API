"""The package managers' cache generations a build reads (MCPs board task 346abc45).

The ``sh`` lines are executed for real under this host's bash against a
cache root under ``tmp_path``: the first build on a node starts a
generation, a later one reads it while it is young, and one that finds it
:data:`~fleet.core.tool_caches.GENERATION_DAYS` days old starts the next.
"""

from __future__ import annotations

import os
import pathlib
import shlex
import shutil
import subprocess
import time
import zipfile
from typing import Final

from fleet.core import names, tool_caches

#: One day in seconds.
DAY: Final = 86400

#: The two lines only a build that says whether it began its generation runs.
BEGAN_ASSIGNMENTS: Final = ("generation_began=no", "generation_began=yes")


def _write_build_script(
    script: pathlib.Path,
    tools: pathlib.Path,
    marker: pathlib.Path,
    *,
    path_prefix: pathlib.Path | None = None,
) -> None:
    """Write one build script exercising :func:`sh_build_lines`.

    Args:
        script: Destination script path.
        tools: The generations directory.
        marker: The run directory's marker file.
        path_prefix: Optional directory prepended to ``PATH`` inside the script.
    """
    lines = tool_caches.sh_build_lines(
        tools=f"'{tools.as_posix()}'", marker=f"'{marker.as_posix()}'", run_as="", says_began=True
    )
    prefix = "" if path_prefix is None else f'PATH={shlex.quote(path_prefix.as_posix())}:"$PATH"\n'
    script.write_text(
        "set -eu\n"
        + prefix
        + "".join(f"{line}\n" for line in lines)
        + 'printf \'%s %s\\n\' "$tool_cache" "$generation_began"\n',
        encoding="utf-8",
    )


def _build(tools: pathlib.Path, marker: pathlib.Path) -> tuple[tuple[str, ...], str, str]:
    """Run the build's lines once, as a build starting now does.

    Args:
        tools: The generations directory.
        marker: The run directory's marker file.

    Returns:
        The lines the build's lines printed, then the ``$tool_cache`` and
        the ``$generation_began`` they left.
    """
    tools.parent.mkdir(parents=True, exist_ok=True)
    script = tools.parent / "build.sh"
    _write_build_script(script, tools, marker)
    ran = subprocess.run(
        ["bash", script.as_posix()], capture_output=True, text=True, check=False, timeout=60
    )
    assert ran.returncode == 0, ran.stderr
    *printed, last = ran.stdout.splitlines()
    cache, began = last.split()
    return tuple(printed), cache, began


def _run(tools: pathlib.Path, marker: pathlib.Path) -> tuple[str, str]:
    """Run the build's lines once where no generation holds an artifact store.

    Args:
        tools: The generations directory.
        marker: The run directory's marker file.

    Returns:
        The ``$tool_cache`` and the ``$generation_began`` the lines left,
        having printed nothing: there is no wheel to carry.
    """
    printed, cache, began = _build(tools, marker)
    assert printed == ()
    return cache, began


def _read(tools: pathlib.Path, marker: pathlib.Path) -> str:
    """Run the build's lines once and keep the cache they left.

    Args:
        tools: The generations directory.
        marker: The run directory's marker file.

    Returns:
        The ``$tool_cache`` the lines left.
    """
    return _run(tools, marker)[0]


def _generation(tools: pathlib.Path, *, days_ago: int) -> str:
    """Lay out a generation started some days ago, and make it current.

    Args:
        tools: The generations directory.
        days_ago: How long ago it started.

    Returns:
        Its name.
    """
    name = str(int(time.time()) - days_ago * DAY)
    (tools / name).mkdir(parents=True)
    (tools / names.CURRENT_GENERATION_NAME).write_text(f"{name}\n", encoding="utf-8")
    return name


def test_the_generations_live_under_the_cache_root_and_last_two_weeks() -> None:
    assert tool_caches.tool_caches_directory("/s/cache") == "/s/cache/tools"
    assert tool_caches.GENERATION_SECONDS == 14 * DAY


def test_every_file_operation_takes_the_prefix_execdocker_s_caches_need() -> None:
    lines = tool_caches.sh_build_lines(tools="T", marker="M", run_as="sudo -n ", says_began=True)

    for verb in (
        "mkdir -p",
        "test -f",
        "test -d",
        "cat ",
        "tee ",
        "mv -f",
        "rmdir ",
        "find ",
        "tail -c",
        "touch -a",
        "ln -f",
    ):
        uses = [line for line in lines if verb in line]
        assert uses, verb
        assert all(f"sudo -n {verb}" in line for line in uses), (verb, uses)


def test_the_first_build_on_a_node_starts_a_generation_and_marks_its_run(
    tmp_path: pathlib.Path,
) -> None:
    tools = tmp_path / "cache" / "tools"
    marker = tmp_path / "run" / names.GENERATION_MARKER_NAME
    marker.parent.mkdir()
    before = int(time.time())

    cache = _read(tools, marker)

    generation = (tools / names.CURRENT_GENERATION_NAME).read_text(encoding="utf-8").strip()
    assert before <= int(generation) <= int(time.time())
    assert cache == f"{tools.as_posix()}/{generation}"
    assert marker.read_text(encoding="utf-8") == f"{generation}\n"
    assert sorted(entry.name for entry in tools.iterdir()) == sorted(
        [generation, names.CURRENT_GENERATION_NAME]
    )


def test_a_young_generation_is_read_as_it_is(tmp_path: pathlib.Path) -> None:
    tools = tmp_path / "cache" / "tools"
    young = _generation(tools, days_ago=13)
    marker = tmp_path / names.GENERATION_MARKER_NAME

    assert _read(tools, marker) == f"{tools.as_posix()}/{young}"
    assert marker.read_text(encoding="utf-8") == f"{young}\n"
    assert sorted(entry.name for entry in tools.iterdir()) == [young, "current"]


def test_a_generation_two_weeks_old_is_followed_by_a_new_one_and_kept(
    tmp_path: pathlib.Path,
) -> None:
    tools = tmp_path / "cache" / "tools"
    old = _generation(tools, days_ago=14)
    marker = tmp_path / names.GENERATION_MARKER_NAME

    cache = _read(tools, marker)

    generation = (tools / names.CURRENT_GENERATION_NAME).read_text(encoding="utf-8").strip()
    assert int(generation) > int(old)
    assert cache == f"{tools.as_posix()}/{generation}"
    assert marker.read_text(encoding="utf-8") == f"{generation}\n"
    # The old one stays for the builds that read it; the removal judges it.
    assert (tools / old).is_dir()
    assert list((tools / generation).iterdir()) == []


def _wheel(path: pathlib.Path, *, read_at: int, cut_short: bool = False) -> None:
    """Write a real wheel archive, last read at a given second.

    Args:
        path: Where poetry's artifact store keeps it.
        read_at: Its access time, epoch seconds; its modification time is a
            day before, as a wheel downloaded once and read later has.
        cut_short: Whether to drop its last 10 bytes, as a download a stop
            ended leaves under the final name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("pkg/__init__.py", "VALUE = 1\n")
    if cut_short:
        path.write_bytes(path.read_bytes()[:-10])
    os.utime(path, (read_at, read_at - DAY))


def _files(root: pathlib.Path) -> list[str]:
    """Every file under a directory, by its path relative to it."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def test_a_new_generation_carries_each_complete_wheel_its_predecessor_read(
    tmp_path: pathlib.Path,
) -> None:
    """The cu128 wheels loki refetched at 5.7 GB stay on the node (MCPs board task 33a73129)."""
    tools = tmp_path / "cache" / "tools"
    old = _generation(tools, days_ago=15)
    began = int(old)
    artifacts = tools / old / tool_caches.POETRY_ARTIFACTS
    read = artifacts / "a1/b2/c3/torch-2.10.0-cp314-cp314-manylinux_2_28_x86_64.whl"
    unread = artifacts / "d4/e5/f6/numpy-2.4.4-cp314-cp314-manylinux_2_28_x86_64.whl"
    cut = artifacts / "a7/b8/c9/triton-3.6.0-cp314-cp314-manylinux_2_28_x86_64.whl"
    _wheel(read, read_at=began + DAY)
    _wheel(unread, read_at=began - DAY)
    _wheel(cut, read_at=began + 2 * DAY, cut_short=True)
    sdist = artifacts / "d1/e2/f3/pkg-1.0.tar.gz"
    sdist.parent.mkdir(parents=True)
    sdist.write_bytes(b"not carried: only wheels are")
    os.utime(sdist, (began + DAY, began))
    metadata = tools / old / tool_caches.POETRY_CACHE_DIRECTORY / "cache/repositories/pypi/x"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("{}", encoding="utf-8")
    marker = tmp_path / names.GENERATION_MARKER_NAME

    printed, cache, _ = _build(tools, marker)

    generation = (tools / names.CURRENT_GENERATION_NAME).read_text(encoding="utf-8").strip()
    assert cache == f"{tools.as_posix()}/{generation}"
    assert printed == (
        f"cache-generations: carried 1 of 3 wheels from generation {old} into {generation}; "
        "1 unread since it began, 1 without a zip end",
    )
    carried = tools / generation / tool_caches.POETRY_ARTIFACTS / read.relative_to(artifacts)
    assert _files(tools / generation) == [carried.relative_to(tools / generation).as_posix()]
    # Reading each wheel's end is not a build's read: its access time is put
    # back. Read before this case opens the archive, which is a read.
    assert int(read.stat().st_atime) == began + DAY
    assert int(cut.stat().st_atime) == began + 2 * DAY
    assert int(unread.stat().st_atime) == began - DAY
    # A hard link, so the carry copies no bytes, and the same complete archive.
    assert carried.stat().st_ino == read.stat().st_ino
    with zipfile.ZipFile(carried) as archive:
        assert archive.read("pkg/__init__.py") == b"VALUE = 1\n"


def test_a_build_says_whether_it_began_its_generation(tmp_path: pathlib.Path) -> None:
    tools = tmp_path / "cache" / "tools"
    marker = tmp_path / names.GENERATION_MARKER_NAME

    first = _run(tools, marker)
    second = _run(tools, marker)

    assert first[1] == "yes"
    assert second == (first[0], "no")


def test_lines_that_do_not_say_began_are_the_others_without_its_two_assignments() -> None:
    """The runners' installed hook renders these (fleet job 76234b88)."""
    saying = tool_caches.sh_build_lines(tools="T", marker="M", run_as="", says_began=True)
    silent = tool_caches.sh_build_lines(tools="T", marker="M", run_as="", says_began=False)

    assert [line for line in saying if line.strip() not in BEGAN_ASSIGNMENTS] == list(silent)
    assert sorted(line.strip() for line in saying if line not in silent) == sorted(
        BEGAN_ASSIGNMENTS
    )


def _write_concurrent_mv_barrier(
    bin_dir: pathlib.Path, barrier: pathlib.Path, *, fixed_epoch: str
) -> None:
    """Install ``date`` and ``mv`` helpers that force two builds to race on ``mv``.

    Both shells see the same epoch second from ``date``. The first shell to
    reach ``mv`` waits until the second has written its pending file and also
    reached ``mv``, then completes its move before letting the second proceed.

    Args:
        bin_dir: Directory prepended to ``PATH``.
        barrier: Coordination directory holding arrival markers and captured
            staging source paths.
        fixed_epoch: Epoch second printed by ``date``.
    """
    host_mv = shutil.which("mv")
    assert host_mv is not None, "concurrent staging test needs the host's mv on PATH"
    bin_dir.mkdir(parents=True, exist_ok=True)
    barrier.mkdir(parents=True, exist_ok=True)
    date_bin = bin_dir / "date"
    date_bin.write_text(f"#!/bin/sh\nprintf '%s\\n' {fixed_epoch}\n", encoding="utf-8")
    date_bin.chmod(0o755)
    mv_bin = bin_dir / "mv"
    mv_bin.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        f"barrier={shlex.quote(barrier.as_posix())}\n"
        f"real_mv={shlex.quote(host_mv)}\n"
        'if mkdir "$barrier/first" 2>/dev/null; then\n'
        '    printf \'%s\\n\' "$2" > "$barrier/first_src"\n'
        "    i=0\n"
        '    while [ ! -d "$barrier/second" ] && [ "$i" -lt 100 ]; do\n'
        "        sleep 0.05\n"
        "        i=$((i + 1))\n"
        "    done\n"
        '    "$real_mv" "$@"\n'
        '    mkdir "$barrier/first_done"\n'
        "else\n"
        '    printf \'%s\\n\' "$2" > "$barrier/second_src"\n'
        '    mkdir "$barrier/second"\n'
        "    i=0\n"
        '    while [ ! -d "$barrier/first_done" ] && [ "$i" -lt 100 ]; do\n'
        "        sleep 0.05\n"
        "        i=$((i + 1))\n"
        "    done\n"
        '    "$real_mv" "$@"\n'
        "fi\n",
        encoding="utf-8",
    )
    mv_bin.chmod(0o755)


def test_concurrent_builds_in_the_same_second_use_distinct_staging_dirs(
    tmp_path: pathlib.Path,
) -> None:
    """Two builds starting in the same second stage in per-run unique directories."""
    fixed_epoch = "1796119755"
    tools = tmp_path / "cache" / "tools"
    marker_a = tmp_path / "run-a" / names.GENERATION_MARKER_NAME
    marker_b = tmp_path / "run-b" / names.GENERATION_MARKER_NAME
    marker_a.parent.mkdir(parents=True)
    marker_b.parent.mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    barrier = tmp_path / "barrier"
    _write_concurrent_mv_barrier(bin_dir, barrier, fixed_epoch=fixed_epoch)
    script_a = tmp_path / "build-a.sh"
    script_b = tmp_path / "build-b.sh"
    _write_build_script(script_a, tools, marker_a, path_prefix=bin_dir)
    _write_build_script(script_b, tools, marker_b, path_prefix=bin_dir)

    with (
        subprocess.Popen(
            ["bash", script_a.as_posix()],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc_a,
        subprocess.Popen(
            ["bash", script_b.as_posix()],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc_b,
    ):
        out_a, err_a = proc_a.communicate(timeout=30)
        out_b, err_b = proc_b.communicate(timeout=30)
        code_a = proc_a.wait(timeout=30)
        code_b = proc_b.wait(timeout=30)

    assert code_a == 0, err_a
    assert code_b == 0, err_b
    expected_cache = f"{tools.as_posix()}/{fixed_epoch}"
    assert out_a.split() == [expected_cache, "yes"]
    assert out_b.split() == [expected_cache, "yes"]
    assert marker_a.read_text(encoding="utf-8") == f"{fixed_epoch}\n"
    assert marker_b.read_text(encoding="utf-8") == f"{fixed_epoch}\n"
    assert (tools / names.CURRENT_GENERATION_NAME).read_text(encoding="utf-8") == (
        f"{fixed_epoch}\n"
    )
    first_src = pathlib.Path((barrier / "first_src").read_text(encoding="utf-8").strip())
    second_src = pathlib.Path((barrier / "second_src").read_text(encoding="utf-8").strip())
    assert first_src.parent != second_src.parent
    assert first_src.parent.parent == tools / fixed_epoch
    assert second_src.parent.parent == tools / fixed_epoch
    assert list((tools / fixed_epoch).iterdir()) == []
    assert sorted(entry.name for entry in tools.iterdir()) == [
        fixed_epoch,
        names.CURRENT_GENERATION_NAME,
    ]
