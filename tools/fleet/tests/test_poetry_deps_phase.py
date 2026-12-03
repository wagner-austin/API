"""A package that pulls heavy wheels syncs before its check's clock (MCPs tasks 74d10d85, abb0a10e).

On 2026-11-01 four checks overran their 300 s budget with every test passing:
each was its package's first check on its node after the fleet's venvs moved
from Python 3.12 to 3.11, and each fetched its compiled wheels again inside
the clock. lavender's poetry cache took in 4168143093 bytes during
services/grandma-api's 335 s check, and libs/covenant_ml's on serendipity,
in a generation begun that evening, took in 676.5 MB and compiled
cleargbm_rs. pendragon's took in 3175258739 bytes over Wi-Fi while
services/Art-Trainer's check ran beside libs/platform_langid's, the cp311
torch, triton and cudnn wheels of both. Every rerun from the warmed cache
passed within budget, and a generation turns over every 14 days, so the
same fetch would recur.

A project's install steps run at the export root before ``make check``,
with the generation's ``POETRY_CACHE_DIR`` and in-project virtualenvs
already exported (``fleet.core.dialect.build_script``), and each is timed
as its own phase. So every package whose lock pulls a heavy wheel (an
``nvidia-*`` library, ``torch`` or ``triton``, hundreds of MB each, or JAX's
``jaxlib`` and Warp's ``warp-lang``, MCPs board task 108f2a18) runs its
recipe's own sync there first, in the phase ``deps``, the way grandma-api's
``npm ci`` already runs before the clock. The recipe's sync then finds the
venv warm, and the budget keeps measuring lint and the suite. The packages
are found from their locks, so one registered later is held to the same
rule without being named here.

NO ``poetry lock`` RUNS BEFORE THE CLOCK (MCPs board task 972ea464). A
recipe verifies its committed lock with ``run.py lock-check`` and never
re-resolves it (tools/maketools' ``makefile_poetry_lock_rule``); a deps-phase
resolution would rewrite a stale lock before that check could read it, so a
fleet check would pass a commit whose lock CI refuses.

MCPs's CUDA PACKAGES SYNC INSIDE THEIR SHARED VIRTUALENV (MCPs board task
e486b11b). They declare ``shared_venv``, so their recipe reads a virtualenv
per lock in the node's cache generation, and ``fleet.core.shared_venv``
runs their ``deps`` steps after it is locked and exported rather than at the
head of the install steps. Each declares its recipe's own install there:
MCPs/voice-call's check on sedona spent 400 of its 411 s filling a cold one
inside the clock (fleet job 84376b52). No MCPs checkout is beside this one,
so the four are pinned (``tests._registry.CUDA_PROJECTS``), not scanned.
"""

from __future__ import annotations

import pathlib
import re
from typing import Final

import pytest

from fleet.contracts.source import InstallStep
from fleet.contracts.workspace import decode_fleet_workspace
from fleet.core.shared_venv import DEPS_PHASE
from tests._registry import CUDA_PROJECTS, shipped_document

API: Final[str] = "https://github.com/wagner-austin/API.git"

MCPS: Final[str] = "https://github.com/wagner-austin/MCPs.git"

#: This repository, four hops up from ``tools/fleet/tests/test_*.py``.
REPO_ROOT: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parents[3]

#: A lock entry for a wheel too large to fetch inside the clock: a CUDA one
#: (an ``nvidia-*`` library, ``torch`` or ``triton``), or one of the CPU
#: wheels JAX and Warp ship. clients/NavProbe's first check in serendipity's
#: generation begun 2026-11-29 (fleet job fb6c1b72, MCPs board task 108f2a18)
#: fetched jaxlib 0.10.2 (85448560 bytes) and warp-lang 1.16.0 (163074225
#: bytes) after its clock started and was stopped at 301 s with no test
#: failed; the warm re-run f60ffcd1 took 81 s.
HEAVY_WHEEL: Final[re.Pattern[str]] = re.compile(
    r'^name = "(?:nvidia-[a-z0-9-]+|torch|triton|jaxlib|warp-lang)"$', re.MULTILINE
)

#: How a recipe line that runs poetry opens.
RECIPE_POETRY: Final[str] = "\tpoetry "

#: The poetry command that syncs the package's venv from its committed lock.
RECIPE_VERBS: Final[frozenset[str]] = frozenset({"sync"})

#: The packages measured overrunning, or found by hand on 2026-11-01, which the scan must find.
MEASURED: Final[frozenset[str]] = frozenset(
    {
        "clients/NavProbe",
        "clients/OrderedKernels",
        "libs/covenant_ml",
        "libs/covenant_nn",
        "libs/platform_langid",
        "libs/platform_ml",
        "services/Model-Trainer",
        "services/covenant-radar-api",
        "services/grandma-api",
        "tools/code-style-eval",
    }
)


def _api_installs() -> dict[str, tuple[InstallStep, ...]]:
    """The install steps of every registered project in this repository.

    Returns:
        Each project's steps, keyed by its path.
    """
    installs: dict[str, tuple[InstallStep, ...]] = {}
    for project in decode_fleet_workspace(shipped_document())["projects"].values():
        source = project["source"]
        if source is not None and source["remote"] == API:
            installs[source["path"]] = source["install"]
    return installs


#: Every registered API project's install steps, keyed by path.
API_INSTALLS: Final[dict[str, tuple[InstallStep, ...]]] = _api_installs()


def _pulls_a_heavy_wheel(path: str) -> bool:
    """Whether a package's poetry lock pulls a wheel :data:`HEAVY_WHEEL` names.

    Args:
        path: The package's directory in the repository.

    Returns:
        True when its lock exists and names one.
    """
    lock = REPO_ROOT / path / "poetry.lock"
    return lock.is_file() and HEAVY_WHEEL.search(lock.read_text(encoding="utf-8")) is not None


#: The registered API packages whose poetry lock pulls a heavy wheel, sorted.
HEAVY_PACKAGES: Final[tuple[str, ...]] = tuple(sorted(filter(_pulls_a_heavy_wheel, API_INSTALLS)))


def _recipe_deps(path: str) -> tuple[InstallStep, ...]:
    """The package recipe's own sync, run at the export root.

    Args:
        path: The package's directory in the repository.

    Returns:
        One step per distinct ``poetry sync`` line of its Makefile, in
        recipe order.
    """
    makefile = (REPO_ROOT / path / "Makefile").read_text(encoding="utf-8")
    lines: list[str] = []
    for line in makefile.splitlines():
        command = line.removeprefix(RECIPE_POETRY)
        if (
            line.startswith(RECIPE_POETRY)
            and command.split(" ")[0] in RECIPE_VERBS
            and command not in lines
        ):
            lines.append(command)
    return tuple(
        InstallStep(phase="deps", argv=("poetry", "-C", path, *line.split())) for line in lines
    )


def test_the_scan_finds_every_measured_package() -> None:
    assert frozenset(HEAVY_PACKAGES) >= MEASURED, sorted(MEASURED - frozenset(HEAVY_PACKAGES))


@pytest.mark.parametrize("path", HEAVY_PACKAGES)
def test_the_package_syncs_before_its_check(path: str) -> None:
    expected = _recipe_deps(path)
    assert expected[-1]["argv"][3] == "sync"
    assert API_INSTALLS[path][: len(expected)] == expected


def test_no_registered_project_resolves_its_lock_before_the_clock() -> None:
    resolving = sorted(
        path
        for path, steps in API_INSTALLS.items()
        for step in steps
        if step["argv"][:1] == ("poetry",) and "lock" in step["argv"]
    )
    assert resolving == []


def test_grandma_api_still_installs_its_web_dependencies_after_them() -> None:
    assert API_INSTALLS["services/grandma-api"][-1] == InstallStep(
        phase="install", argv=("npm", "ci", "--prefix", "services/grandma-api/web")
    )


#: The install an MCPs CUDA package's own setup runs once its lock is checked,
#: read off each Makefile at MCPs fa81f3ac2 on 2026-12-02 (MCPs board task
#: e486b11b): embed-api's, transcriber-api's and voice-call's ``setup`` and
#: doc-extract-api's ``_venv`` each run ``poetry install --no-cache --with dev``.
MCPS_RECIPE_INSTALL: Final[tuple[str, ...]] = ("install", "--no-cache", "--with", "dev")


def _mcps_deps() -> dict[str, tuple[InstallStep, ...]]:
    """Every registered MCPs project's ``deps`` steps.

    Returns:
        Each project's steps of phase :data:`DEPS_PHASE`, keyed by its
        registry name.
    """
    deps: dict[str, tuple[InstallStep, ...]] = {}
    for name, project in decode_fleet_workspace(shipped_document())["projects"].items():
        source = project["source"]
        if source is not None and source["remote"] == MCPS:
            deps[name] = tuple(step for step in source["install"] if step["phase"] == DEPS_PHASE)
    return deps


#: Every registered MCPs project's ``deps`` steps, keyed by registry name.
MCPS_DEPS: Final[dict[str, tuple[InstallStep, ...]]] = _mcps_deps()


@pytest.mark.parametrize("name", CUDA_PROJECTS)
def test_an_mcps_cuda_package_syncs_its_shared_venv_before_its_check(name: str) -> None:
    # A shared_venv project's deps steps run inside the node's virtualenv for its
    # lock (fleet.core.shared_venv.install_order), so its recipe finds it warm
    # and the clock measures lint and the suite: voice-call spent 400 of 411 s
    # filling a cold one inside it (fleet job 84376b52).
    path = name.removeprefix("MCPs/")
    assert MCPS_DEPS[name] == (
        InstallStep(phase=DEPS_PHASE, argv=("poetry", "-C", path, *MCPS_RECIPE_INSTALL)),
    )


def test_no_other_mcps_project_syncs_before_its_check() -> None:
    syncing = sorted(name for name, steps in MCPS_DEPS.items() if steps)
    assert syncing == list(CUDA_PROJECTS)
