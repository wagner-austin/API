"""The root Makefile's commands: fan-out, hooks, require-tool."""

from __future__ import annotations

from pathlib import Path

import pytest
from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools.workspace import (
    GIT_HOOK_NAMES,
    fan_out,
    hooks_check,
    hooks_install,
    makefile_directories,
    require_tool,
)
from tests.conftest import World, failed, ok

#: The read hooks_check makes of the versioned hooks' tracked modes.
LS_HOOKS = ("git", "ls-files", "-s", "--", ".githooks")


def package(root: Path, name: str, *, makefile: bool = True) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    if makefile:
        (directory / "Makefile").write_text("check:\n", encoding="utf-8")
    return directory


def test_makefile_directories_lists_only_packages_with_a_makefile(tmp_path: Path) -> None:
    package(tmp_path / "libs", "b")
    package(tmp_path / "libs", "a")
    package(tmp_path / "libs", "no-makefile", makefile=False)
    (tmp_path / "libs" / "file").write_text("", encoding="utf-8")
    package(tmp_path / "tools", "t")
    found = makefile_directories([tmp_path / "libs", tmp_path / "tools"])
    assert [p.relative_to(tmp_path).as_posix() for p in found] == ["libs/a", "libs/b", "tools/t"]


def test_fan_out_runs_every_package_and_names_the_failures(world: World, tmp_path: Path) -> None:
    package(tmp_path / "libs", "a")
    package(tmp_path / "libs", "b")
    package(tmp_path / "tools", "c")
    world.inheriting_codes = [0, 2, 0]
    assert fan_out("check", [Path("libs"), Path("tools")], cwd=tmp_path) == 1
    assert [c["cwd"].name for c in world.inheriting_calls] == ["a", "b", "c"]
    assert all(c["argv"] == ("make", "check") for c in world.inheriting_calls)
    assert world.errors == ["\nfan-out: make check failed in 1 of 3 package(s): libs/b"]


def test_fan_out_reports_a_clean_run_and_refuses_an_empty_tree(
    world: World, tmp_path: Path
) -> None:
    package(tmp_path / "libs", "a")
    assert fan_out("lint", [Path("libs")], cwd=tmp_path) == 0
    assert world.lines[-1] == "\nfan-out: make lint passed in all 1 package(s)"
    (tmp_path / "empty").mkdir()
    assert fan_out("lint", [Path("empty")], cwd=tmp_path) == 1
    assert world.errors[-1].startswith("fan-out: no directory under")


def test_hooks_install_and_check(world: World, tmp_path: Path) -> None:
    assert hooks_install(tmp_path) == 0
    assert world.inheriting_calls[0]["argv"] == ("git", "config", "core.hooksPath", ".githooks")
    assert world.lines == ["core.hooksPath = .githooks"]
    world.inheriting_code = 1
    assert hooks_install(tmp_path) == 1
    world.capturing_answers[("git", "config", "--get", "core.hooksPath")] = ok(".githooks\n")
    world.capturing_answers[LS_HOOKS] = ok(
        "100755 1111 0\t.githooks/commit-msg\n"
        "100755 2222 0\t.githooks/pre-push\n"
        "100644 3333 0\t.githooks/python.sh\n"
        "100644 4444 0\t.githooks/published_maketools.py\n"
    )
    assert hooks_check(tmp_path) == 0
    assert world.lines[-1] == "hooks installed: core.hooksPath = .githooks"
    world.capturing_answers[("git", "config", "--get", "core.hooksPath")] = failed(1, "")
    assert hooks_check(tmp_path) == 1
    assert world.errors[-1].startswith("hooks NOT installed.")


def test_hooks_check_names_every_hook_git_would_skip_as_not_executable(
    world: World, tmp_path: Path
) -> None:
    """MCPs board task 6c0664bf: every hook here was tracked 100644, so git
    ran none of them on ziggurat while core.hooksPath read as installed."""
    world.capturing_answers[("git", "config", "--get", "core.hooksPath")] = ok(".githooks\n")
    world.capturing_answers[LS_HOOKS] = ok(
        "100644 1111 0\t.githooks/pre-push\n"
        "100755 2222 0\t.githooks/post-commit\n"
        "100644 3333 0\t.githooks/commit-msg\n"
        "100644 4444 0\t.githooks/python.sh\n"
    )
    assert hooks_check(tmp_path) == 1
    assert world.errors[-1] == (
        "hooks NOT runnable: git skips .githooks/commit-msg, .githooks/pre-push, tracked "
        "without the executable bit (100755). Run: git add --chmod=+x on each, and commit"
    )
    world.capturing_answers[LS_HOOKS] = failed(128, "fatal: not a git repository\n")
    assert hooks_check(tmp_path) == 1
    assert world.errors[-1] == (
        "git ls-files -s -- .githooks exited 128: fatal: not a git repository"
    )


def test_this_repositorys_hooks_are_the_ones_git_runs() -> None:
    """Every git hook name the versioned directory holds is one the check
    reads, so a hook added under a name git runs is judged by its mode."""
    hooks_dir = Path(__file__).resolve().parents[3] / ".githooks"
    named = sorted(path.name for path in hooks_dir.iterdir() if path.name in GIT_HOOK_NAMES)
    assert named == ["commit-msg", "post-commit", "pre-commit", "pre-push"]


def test_require_tool_finds_the_interpreter_and_refuses_a_missing_one(world: World) -> None:
    require_tool("python", "install python")
    assert world.lines == ["require-tool: python found"]
    with pytest.raises(AppError) as caught:
        require_tool("no-such-tool-xyz", "pipx install it")
    assert caught.value.code is MaketoolsErrorCode.TOOL_MISSING
    assert caught.value.message == "no-such-tool-xyz not found. pipx install it"
