"""Import real runner entry points from their committed, isolated release."""

from __future__ import annotations

import pathlib
import sys
import sysconfig

import pytest

from fleet.core import _test_hooks, rolled
from tests._git_fixtures import rolled_at_home
from tests.conftest import FakeTempRoot


@pytest.mark.parametrize("entrypoint", ["fleet.cli.agent", "fleet.cli.node_agent"])
def test_real_runner_imports_only_committed_runtime_sources(
    tmp_path: pathlib.Path, entrypoint: str
) -> None:
    """An editable install cannot supply a dependency omitted from the release."""
    source = pathlib.Path(__file__).resolve().parents[3]
    # Independently name the runtime dependencies declared in pyproject.toml;
    # deriving these from SOURCE_TREES would reproduce the omission under test.
    directories = (
        "tools/fleet/src",
        "libs/platform_core/src",
        "libs/monorepo_guards/src",
        "tools/board-watch/src",
        "tools/maketools/src",
    )
    files = {
        path.relative_to(source).as_posix(): path.read_text(encoding="utf-8")
        for directory in directories
        for path in (source / directory).rglob("*.py")
    }
    files["tools/fleet/registry/settings.json"] = "{}\n"
    repository = tmp_path / "api"
    rolled_at_home(repository, files)
    # Every checkout import would now fail; only the committed artifact works.
    for relative in files:
        (repository / relative).write_text("raise RuntimeError('checkout imported')\n")
    _test_hooks.temp_root = FakeTempRoot(tmp_path / "scratch")
    tree = rolled.extract_rolled_tree(repository)
    assert not isinstance(tree, str), tree
    script = (
        "import importlib, pathlib, sys\n"
        "sys.path.append(sys.argv[3])\n"
        "importlib.import_module(sys.argv[1])\n"
        "root = pathlib.Path(sys.argv[2])\n"
        "for name in ('fleet', 'platform_core', 'monorepo_guards', 'board_watch', 'maketools'):\n"
        "    module = importlib.import_module(name)\n"
        "    assert pathlib.Path(module.__file__).is_relative_to(root), module.__file__\n"
    )
    result = _test_hooks.run(
        (
            sys.executable,
            "-S",
            "-c",
            script,
            entrypoint,
            tree["directory"],
            sysconfig.get_paths()["purelib"],
        ),
        timeout_seconds=30,
        set_env=(("PYTHONPATH", tree["python_path"]),),
    )
    assert result["returncode"] == 0, result["stderr"]
    assert result["stdout"] == ""
