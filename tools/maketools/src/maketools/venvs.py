"""The interpreter of a package's own ``.venv``, one Poetry does not own.

``maketools test --runner venv`` reaches pytest through the package's own
``.venv/bin/python`` instead of ``poetry run``; its caller is
``tests/test_mutation_real.py``, whose fixture package links its ``.venv`` to
this suite's interpreter and has no Poetry project. Every node is Linux, so
the venv's layout is ``bin``.

The maturin crate ``libs/cleargbm_rs`` was the other caller, with the
``uv-venv-check``, ``venv-exec``, ``venv-embed`` and ``native-wheel``
commands that built and refreshed its ``uv`` venv. The crate left with the
2026-12-08 ML archive, and those commands left with MCPs board task 25ebaa4b,
since nothing called them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools.venv_check import VENV_DIRECTORY

#: Where a Linux venv puts its executables.
EXECUTABLE_DIRECTORY: Final[str] = "bin"


def venv_executable(project: Path, name: str) -> Path:
    """Locate an executable inside the project's venv.

    Args:
        project: The package directory.
        name: The executable's name.

    Returns:
        Its path.

    Raises:
        AppError: ``MAKETOOLS_ARTIFACT_MISSING`` when the venv's
            :data:`EXECUTABLE_DIRECTORY` does not have it.
    """
    venv = project / VENV_DIRECTORY
    candidate = venv / EXECUTABLE_DIRECTORY / name
    if candidate.is_file():
        return candidate
    raise AppError(
        MaketoolsErrorCode.ARTIFACT_MISSING,
        f"{venv} has no {name} under {EXECUTABLE_DIRECTORY}",
    )


__all__ = ["EXECUTABLE_DIRECTORY", "venv_executable"]
