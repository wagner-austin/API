"""centipede's check runs MCPs' mutation step from the companion beside it (board task 2359f0ac).

centipede (wagner-austin/centipede) is one game at its root, and its make
check ends in the StrykerJS mutation step MCPs keeps in
mcp-shared/src/mutation (MCPs board task ebf8750b), run from ``../MCPs`` as
``mutation fleet --fleet-project centipede``
with no copy in centipede. So the row carries MCPs as a companion and installs
MCPs' npm workspace with MCPs' own fleet-prepare ``install`` step, the one the
personal wiki's row runs, before centipede's ``npm ci``: tsx, StrykerJS
10.1.1 and vitest are devDependencies of MCPs' mcp-shared workspace, hoisted
to MCPs' root node_modules, and the step runs from MCPs' sources without a
build. The step mutates the src lines a commit adds against origin/main, so
the row declares ``base_branch`` main and the fleet stages the commit's
history with ``refs/remotes/origin/main``; staged as one root commit, the
merge base would not resolve.

The checker's memory was measured by the step itself on ziggurat on
2026-11-28, over a centipede commit changing src/leg-pose.ts (4 mutants,
tests/browser/leg-pose.test.ts), its cap set through a scratch registry row:
300 MB and 400 MB ended in StrykerJS's OutOfMemoryError, and 500 MB finished
with 0 of 4 mutants alive, the checker peaking at 744220 KB RSS (0.71 GB).
By stream-client's convention the row declares 1.25 times the least cap that
finished, 625 MB, and that plus 0.25 GB, 0.86 GB rounded up to 0.87.

A test runner is a vitest host running the browser project in its own
headless Chromium, far more than a test worker of the ordinary check, so the
row declares it apart (board task 0d315e08): fleet job e11cc868 charged six
runners 1.5 GB each and sedona's kernel killed one at 4.01 GB.
"""

from __future__ import annotations

from fleet.contracts.mutation_checker import MutationChecker, MutationStep
from fleet.contracts.mutation_runner import MutationRunner
from fleet.contracts.project import run_ram_gb
from fleet.contracts.source import InstallStep, ProjectCompanion, ProjectSource
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import decode_fleet_workspace, require_project
from tests._registry import shipped_document

#: The measurement the row cites, word for word.
MEASURED = (
    "ziggurat 2026-11-28, StrykerJS 10.1.1: one TypeScript checker finished src/leg-pose.ts "
    "(4 mutants) at a 500 MB heap cap, the least in 100 MB steps, peaking at 0.71 GB RSS; "
    "heap_mb is 1.25 times that cap and ram_gb heap_mb plus 0.25 GB "
    "(MCPs wiki typescript-mutation-step)"
)

#: The runner measurement the row cites, word for word.
RUNNER_MEASURED = (
    "sedona 2026-12-01, fleet job e11cc868 (centipede 372237e, StrykerJS 10.1.1, 6 runners): "
    "the kernel OOM task dump 18 minutes into the mutants held each runner as six Chromium "
    "processes and its vitest processes; the largest held 4.46 GB (renderer 4.01, Chromium "
    "helpers 0.16, vitest 0.29, RSS plus swap), still growing when killed, so a lower bound "
    "rounded up (board task 0d315e08)"
)


def test_the_check_installs_the_mcps_companion_and_stages_main_s_history() -> None:
    project = require_project(decode_fleet_workspace(shipped_document()), "centipede")

    assert project["required_tags"] == (NodeTag.GPU,)
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/centipede.git",
        path="",
        install=(
            InstallStep(
                phase="mcps-install",
                argv=("make", "-s", "--directory=../MCPs/scripts/fleet-prepare", "install"),
            ),
            InstallStep(phase="install", argv=("npm", "ci")),
            InstallStep(phase="install", argv=("npx", "playwright", "install", "chromium")),
        ),
        companions=(
            ProjectCompanion(
                remote="https://github.com/wagner-austin/MCPs.git", ref="main", directory="MCPs"
            ),
        ),
        base_branch="main",
    )


def test_the_mutation_step_is_the_measured_checker_and_browser_runner() -> None:
    project = require_project(decode_fleet_workspace(shipped_document()), "centipede")

    assert project["mutation"] == MutationStep(
        checker=MutationChecker(heap_mb=625, ram_gb=0.87, measurement=MEASURED),
        runner=MutationRunner(ram_gb=4.5, measurement=RUNNER_MEASURED),
    )


def test_sedona_s_booking_holds_two_browser_runners_and_not_six() -> None:
    """Fleet job e11cc868 booked 10.5 GB for 7 workers and StrykerJS ran 6 runners in it.

    Worked by hand: StrykerJS's own process is charged one 1.5 GB worker and
    each runner 4.5 GB, so 10.5 GB holds 1.5 + 2 x 4.5 = 10.5 and not
    1.5 + 3 x 4.5 = 15.0. The floor is the same two runners beside StrykerJS,
    10.5 GB, so even the four-worker minimum (6.0 GB of workers) books it.
    """
    project = require_project(decode_fleet_workspace(shipped_document()), "centipede")

    assert run_ram_gb(project, 7) == 10.5
    assert run_ram_gb(project, project["minimum_workers"]) == 10.5


def test_every_grant_books_the_observed_complete_process_group_peak() -> None:
    """A small worker grant cannot book less than the browser run already held.

    Sedona's loopback cgroup memory.peak read 4,976,304,128 bytes on
    2026-11-29 at 15:55:54 UTC and again at 16:28 UTC, while fleet job
    f18c19dc ran centipede a2d81ae with two Chromium files concurrently.
    The group includes Node, Vite, Chromium and charged cache. The run was
    still active, so this is an observed lower bound, not its final peak.
    Its nine-worker grant booked only 4.5 GiB. Board task 3a94f992.
    """
    project = require_project(decode_fleet_workspace(shipped_document()), "centipede")
    for extra in range(65):
        workers = project["minimum_workers"] + extra
        assert run_ram_gb(project, workers) * 1024**3 >= 4_976_304_128
