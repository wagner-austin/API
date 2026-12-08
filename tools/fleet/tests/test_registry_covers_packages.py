"""Every API package with a ``make check`` is a fleet project (MCPs board task b1089284).

THE GAP. A runner takes a check only of a project the registry declares, so
a package missing from it can be verified on the machine that changed it and
nowhere else, and nothing says so until a session's check sits queued: on
2026-10-11 tools/ci-wake's waited until 7c96acfbd declared it (board task
24547f50), and 37 packages under tools/, libs/, services/ and clients/ were
found in the same state, tools/lock-wake among them with 24 commits in the
month before. This test makes the next one fail here instead.

WHAT IT READS. Each directory directly under the nested roots
``scripts/make/project-roots.json`` declares whose Makefile has a ``check:``
target, against every path a project sourced from this repository declares.
No package is excused: the one that was, tools/hpc3-execution, whose
check no fleet node had the route to run, was deleted with its never-built
``hpc3`` tag on 2026-12-08 (MCPs board task 6409eeb5).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

from platform_core.json_utils import load_json_str, narrow_json_to_dict, require_list, require_str

from fleet.contracts.workspace import decode_fleet_workspace
from tests._registry import shipped_document

#: The repository root: tools/fleet/tests is three levels below it.
ROOT: Final = Path(__file__).resolve().parents[3]

#: This repository as the registry names it.
API_REMOTE: Final = "https://github.com/wagner-austin/API.git"


def _package_parents() -> list[str]:
    """The directories the repository keeps its packages in, one level deep.

    Read from ``scripts/make/project-roots.json``, the one declaration CI's
    package selection and MCPs' pushed-tests read, rather than kept here as
    a fourth copy: this test held ``services`` after the ML research archive
    took the last service and the directory with it (MCPs board task
    067cc19d), and walked a directory the tree no longer had.

    Returns:
        The declared nested roots, in declaration order.
    """
    declaration = narrow_json_to_dict(
        load_json_str((ROOT / "scripts" / "make" / "project-roots.json").read_text("utf-8"))
    )
    roots = require_list(declaration, "nestedRoots")
    return [require_str({"root": root}, "root") for root in roots]


#: A Makefile's check target.
CHECK_TARGET: Final = re.compile(r"^check:", re.MULTILINE)


def _checkable() -> list[str]:
    """Every package directory whose Makefile has a check target.

    Returns:
        Repository-relative paths, sorted within each parent.
    """
    found: list[str] = []
    for parent in _package_parents():
        for child in sorted((ROOT / parent).iterdir()):
            makefile = child / "Makefile"
            if makefile.is_file() and CHECK_TARGET.search(makefile.read_text(encoding="utf-8")):
                found.append(f"{parent}/{child.name}")
    return found


def _declared() -> set[str]:
    """Every path a project sourced from this repository runs in.

    Returns:
        The declared paths.
    """
    workspace = decode_fleet_workspace(shipped_document())
    return {
        project["source"]["path"]
        for project in workspace["projects"].values()
        if project["source"] is not None and project["source"]["remote"] == API_REMOTE
    }


def test_every_package_with_a_check_is_declared() -> None:
    checkable = _checkable()
    declared = _declared()

    undeclared = [name for name in checkable if name not in declared]

    assert undeclared == []
    # Not a pass over nothing: the tree carried 57 such packages on
    # 2026-10-11, and a walk that found none would read as clean. The
    # archive of MCPs board task a276f973 took twelve packages out on
    # 2026-11-01, which left 47, and archiving data-bank-api the same day
    # (MCPs board task a9566810) left 46. Retiring
    # clients/TankpitBot-colossus-execution on 2026-11-04, whose subject went
    # with colossus's reinstall (MCPs board task f19d66a5), left 45. Archiving
    # the game bots on 2026-12-02 took clients/TankpitBot,
    # clients/TankpitBot-execution and clients/RustedWarfareBot out (MCPs
    # board task 6eca3783, test claim 63b216f3), which left 42. API's second
    # wave on 2026-12-04 took four services, seven libraries and two clients
    # out (MCPs board task e990a28b), which left 29. Deleting
    # tools/fleet-execution-hub and tools/hpc3-execution on 2026-12-08 (MCPs
    # board task 6409eeb5) left 27. Archiving API's ML research the same day
    # took eight libraries, two services and two tools out (MCPs board task
    # 067cc19d), which left 15.
    assert len(checkable) >= 15


def test_every_declared_path_is_a_directory_whose_makefile_has_a_check() -> None:
    # The other direction (MCPs board task 1e9ab738): 44239417a declared
    # tools/fleet-execution-runners again with its directory still deleted,
    # every suite here passed, and its first fleet run (job eccb2ea0) died
    # at "cd: can't cd to .../tools/fleet-execution-runners" before its build.
    declared = sorted(_declared())

    missing = [
        path
        for path in declared
        if not (ROOT / path / "Makefile").is_file()
        or not CHECK_TARGET.search((ROOT / path / "Makefile").read_text(encoding="utf-8"))
    ]

    assert missing == []
    # Not a pass over nothing: the registry's projects sourced from this
    # repository ran in 59 distinct paths on 2026-10-25, after board task
    # e705f08c removed tools/ps-harness and the Windows TankpitBot twin, and
    # 47 after the archive of MCPs board task a276f973 on 2026-11-01, 46
    # once data-bank-api followed it the same day (MCPs board task a9566810),
    # and 45 once clients/TankpitBot-colossus-execution was retired on
    # 2026-11-04 (MCPs board task f19d66a5), and 41 once the game bots' four
    # rows left on 2026-12-02 (MCPs board task 6eca3783, test claim 3a3ac2d2),
    # and 28 once API's second wave took thirteen rows out on 2026-12-04 (MCPs
    # board task e990a28b), and 27 once tools/fleet-execution-hub's row left
    # on 2026-12-08 (MCPs board task 6409eeb5), and 15 once the ML research
    # archive took twelve rows out the same day (MCPs board task 067cc19d).
    assert len(declared) >= 15
