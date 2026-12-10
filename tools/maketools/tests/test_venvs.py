"""The executables of a package's own ``.venv``."""

from __future__ import annotations

from pathlib import Path

import pytest
from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools.venvs import venv_executable


def make_venv(project: Path, *names: str) -> None:
    directory = project / ".venv" / "bin"
    directory.mkdir(parents=True)
    for name in names:
        (directory / name).write_bytes(b"")


def test_venv_executable_finds_one_under_bin(tmp_path: Path) -> None:
    make_venv(tmp_path, "ruff")
    assert venv_executable(tmp_path, "ruff") == tmp_path / ".venv" / "bin" / "ruff"


def test_venv_executable_refuses_a_missing_one(tmp_path: Path) -> None:
    make_venv(tmp_path, "python")
    with pytest.raises(AppError) as caught:
        venv_executable(tmp_path, "mypy")
    assert caught.value.code is MaketoolsErrorCode.ARTIFACT_MISSING
    assert caught.value.message == f"{tmp_path / '.venv'} has no mypy under bin"
