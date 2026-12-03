"""Real Make plans keep coverage tests separate from optional mutation.

Board task 276664f0: launcher tests alone did not detect a Makefile putting
``--mutation`` back into the required test recipe. Read every tracked
Makefile declaring mutation and prove the assertion rejects that regression.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from maketools.cli import repository_root
from maketools.makefile_grammar import tracked_makefiles


def _assert_recipe_contract(package: Path, makefile: Path) -> None:
    """Require real Make plans to select mutation only when requested.

    Args:
        package: Directory resolving the recipe's relative includes.
        makefile: The real recipe or a temporary regression of it.
    """
    plans = {
        target: subprocess.run(
            ["make", "--no-print-directory", "-n", "-f", str(makefile), target],
            cwd=package,
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        ).stdout
        for target in ("test", "mutation")
    }
    assert "run.py test" in plans["test"], plans["test"]
    assert "--no-cov" not in plans["test"], plans["test"]
    assert "--mutation" not in plans["test"], "required tests invoke mutation"
    assert "run.py test --mutation" in plans["mutation"], "explicit mutation is missing"


def test_every_declared_mutation_target_is_optional() -> None:
    root = repository_root()
    makefiles = [
        path
        for path in tracked_makefiles(root)
        if re.search(r"^mutation\s*:", path.read_text(encoding="utf-8"), re.MULTILINE)
    ]
    # The three packages changed by the operator's optional-mutation request.
    assert {"libs/platform_core", "tools/fleet", "tools/maketools"} <= {
        path.parent.relative_to(root).as_posix() for path in makefiles
    }
    for makefile in makefiles:
        _assert_recipe_contract(makefile.parent, makefile)


@pytest.mark.parametrize("package", ["libs/platform_core", "tools/fleet", "tools/maketools"])
@pytest.mark.parametrize("required", [True, False])
def test_recipe_contract_rejects_required_or_missing_mutation(
    tmp_path: Path,
    package: str,
    required: bool,
) -> None:
    directory = repository_root() / package
    text = (directory / "Makefile").read_text(encoding="utf-8")
    before = "run.py test\n" if required else "run.py test --mutation\n"
    after = "run.py test --mutation\n" if required else "run.py test\n"
    assert text.count(before) == 1
    changed = tmp_path / "Makefile"
    changed.write_text(text.replace(before, after), encoding="utf-8")
    reason = "required tests invoke mutation" if required else "explicit mutation is missing"
    with pytest.raises(AssertionError, match=reason):
        _assert_recipe_contract(directory, changed)
