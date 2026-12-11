"""The step on the workers its check was granted (MCPs task 134dcc2c).

Over :mod:`tests._mutation_scenario`'s commit, whose three mutants with tests
are spread over the granted workers, the package itself and detached
worktrees of ``HEAD`` under ``/scratch/run``; the clock reads one second
apart in whatever order the workers read it, so these tests name what does
not depend on that order.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from maketools.mutation.context import MutationErrorCode, MutationStepError, Ran
from maketools.mutation.step import run_mutation_step

from ._mutation_scenario import KEPT, STATIC, Commands, scenario_world
from ._mutation_world import (
    ENVIRONMENT,
    ONE_WORKER,
    PACKAGE,
    PYTHON,
    RUN_DIR,
    World,
    failed,
    ok,
)

SYS_PATH = "import sys; print('\\n'.join(sys.path))"
#: Enough clock reads for any order the workers read it in.
CLOCK = [float(second) for second in range(2000)]


class Granted:
    """The scenario's answers, with each copy importing its own sources."""

    def __init__(self, commands: Commands) -> None:
        self.commands = commands
        self.origins = 0

    def __call__(self, argv: list[str]) -> Ran:
        if argv[:2] == [PYTHON, "-c"] and argv[2] == SYS_PATH:
            return ok("\n/pkg/src\n")
        if argv[:2] == [PYTHON, "-c"]:
            self.origins += 1
            copy = f"/scratch/run/worker-{self.origins}/src/p"
            return ok(f"{copy}/m.py\n{copy}/old.py\n")
        if argv[:3] == ["git", "rev-parse", "--show-prefix"]:
            return ok("\n")
        if argv[:3] == ["git", "worktree", "list"]:
            return ok("worktree /pkg\nHEAD abc123\nbranch refs/heads/main\n\n")
        if argv[:3] == ["git", "diff", "--binary"]:
            # The package holds no uncommitted change to a tracked file.
            return ok()
        return self.commands(argv)


def granted_world(workers: str, statuses: int) -> World:
    """The scenario's world, its check granted ``workers``.

    Args:
        workers: What the fleet states in the grant's variable.
        statuses: How many ``git status`` calls it answers clean.

    Returns:
        The world.
    """
    world, commands = scenario_world([*CLOCK])
    commands.statuses = [""] * statuses
    world.answer = Granted(commands)
    return world


def _verdicts(world: World) -> list[str]:
    return [line for line in world.lines if not line.startswith("mutation timing:")]


@pytest.mark.parametrize(("workers", "used"), [("2", 2), ("8", 3)])
def test_trials_spread_over_the_granted_workers_reach_the_serial_verdicts(
    workers: str, used: int
) -> None:
    serial, _ = scenario_world([*CLOCK])
    assert run_mutation_step(serial.context()) == 1
    # The dirty check, one verification per copy, then the package's own.
    world = granted_world(workers, 1 + used)
    context = world.context()._replace(
        environment={**ENVIRONMENT, "PYTEST_XDIST_AUTO_NUM_WORKERS": workers}
    )
    assert run_mutation_step(context) == 1
    expected = _verdicts(serial)
    expected[expected.index(ONE_WORKER)] = (
        f"mutation: trials ran on {used} worker(s) of the {workers} "
        f"PYTEST_XDIST_AUTO_NUM_WORKERS granted, {used - 1} in a detached worktree of HEAD "
        "beside the package itself"
    )
    assert _verdicts(world) == expected
    # No more workers than mutants with tests: three, whatever the grant.
    trees = [argv[-2] for argv in world.argvs() if argv[:3] == ["git", "worktree", "add"]]
    assert trees == [f"/scratch/run/worker-{index}" for index in range(1, used)]
    mutated = sorted(argv[3] for argv in world.argvs() if argv[1:2] == ["mutate-and-test"])
    assert mutated == sorted(argv[3] for argv in serial.argvs() if argv[1:2] == ["mutate-and-test"])
    homes = {PACKAGE, *(Path(f"/scratch/run/worker-{index}") for index in range(1, used))}
    assert set(world.cwds) <= homes
    # The changed sources must match HEAD before the run, and in every copy and the package after.
    statuses = [argv for argv in world.argvs() if argv[:2] == ["git", "status"]]
    assert [argv[-3:] for argv in statuses] == [["--", "src/p/m.py", "src/p/old.py"]] * (1 + used)
    assert world.argvs()[-3][:3] == ["git", "worktree", "list"]


def test_a_run_with_no_mutant_a_test_runs_makes_no_copy_whatever_the_grant() -> None:
    # Coverage recorded no line, so every mutant is one no test runs.
    world, commands = scenario_world([*CLOCK])
    commands.contexts = {}
    commands.statuses = ["", ""]
    world.answer = Granted(commands)
    context = world.context()._replace(
        environment={**ENVIRONMENT, "PYTEST_XDIST_AUTO_NUM_WORKERS": "2"}
    )
    assert run_mutation_step(context) == 1
    assert (
        "mutation: trials ran on 1 worker(s) of the 2 PYTEST_XDIST_AUTO_NUM_WORKERS granted, "
        "0 in a detached worktree of HEAD beside the package itself"
    ) in world.lines
    assert [argv for argv in world.argvs() if argv[:2] == ["git", "worktree"]] == []
    assert world.lines[-2].startswith("MUTANT SURVIVED, NO TEST RAN IT ")


def test_a_tracked_file_the_check_rewrote_is_given_to_each_copy_with_the_serial_verdicts() -> None:
    # coax-drone's suite rewrites its tracked coverage report on every run (fleet job beb39c55),
    # which the step refused while it demanded every tracked file match HEAD.
    serial, _ = scenario_world([*CLOCK])
    assert run_mutation_step(serial.context()) == 1
    world = granted_world("2", 3)
    granted = world.answer
    change = "diff --git a/exports/coverage.json b/exports/coverage.json\n"

    def answer(argv: list[str]) -> Ran:
        if argv[:3] == ["git", "diff", "--binary"]:
            return ok(change)
        return granted(argv)

    world.answer = answer
    context = world.context()._replace(
        environment={**ENVIRONMENT, "PYTEST_XDIST_AUTO_NUM_WORKERS": "2"}
    )
    assert run_mutation_step(context) == 1
    assert world.files[RUN_DIR / "package.diff"] == change
    applies = [argv for argv in world.argvs() if argv[:2] == ["git", "apply"]]
    assert applies == [["git", "apply", str(RUN_DIR / "package.diff")]]
    verdicts = [line for line in world.lines if line.startswith("MUTANT ")]
    assert verdicts == [line for line in serial.lines if line.startswith("MUTANT ")]


def test_workers_finish_every_selected_mutant_after_a_long_elapsed_span() -> None:
    world = granted_world("2", 3)
    granted = world.answer
    removed = False

    def answer(argv: list[str]) -> Ran:
        nonlocal removed
        if argv[:3] == ["git", "worktree", "remove"]:
            removed = True
            return ok()
        if argv[:3] == ["git", "worktree", "list"]:
            if removed:
                return ok("worktree /pkg\nHEAD abc123\nbranch refs/heads/main\n\n")
            return ok(
                "worktree /pkg\nHEAD abc123\nbranch refs/heads/main\n\n"
                "worktree /scratch/run/worker-1\nHEAD abc123\ndetached\n\n"
            )
        return granted(argv)

    world.answer = answer
    world.times = [1000.0, *[4600.0] * 50]
    context = world.context()._replace(
        environment={**ENVIRONMENT, "PYTEST_XDIST_AUTO_NUM_WORKERS": "2"}
    )
    assert run_mutation_step(context) == 1
    trials = [argv for argv in world.argvs() if argv[1:2] == ["mutate-and-test"]]
    assert len(trials) == 3
    assert len([line for line in world.lines if line.startswith("MUTANT SURVIVED")]) == 2
    assert world.spans == [3600]
    assert [argv for argv in world.argvs() if argv[:3] == ["git", "worktree", "remove"]] == [
        ["git", "worktree", "remove", "--force", "/scratch/run/worker-1"]
    ]


def test_a_worker_that_fails_stops_the_others_and_its_copies_are_still_removed() -> None:
    world = granted_world("2", 1)
    granted = world.answer
    both = threading.Barrier(2, timeout=10)

    def answer(argv: list[str]) -> Ran:
        if argv[1:2] == ["mutate-and-test"]:
            # Each worker's first trial waits for the other's, then cosmic-ray fails both.
            both.wait()
            return failed(1, "boom")
        return granted(argv)

    world.answer = answer
    context = world.context()._replace(
        environment={**ENVIRONMENT, "PYTEST_XDIST_AUTO_NUM_WORKERS": "2"}
    )
    with pytest.raises(MutationStepError) as raised:
        run_mutation_step(context)
    assert raised.value.code is MutationErrorCode.COSMIC_RAY_FAILED
    operators = sorted(argv[3] for argv in world.argvs() if argv[1:2] == ["mutate-and-test"])
    # The first two mutants were taken and failed; no worker took the third.
    assert operators == sorted([STATIC[1], KEPT[1]])
    assert world.argvs()[-1] == ["git", "worktree", "list", "--porcelain"]
    assert world.lines[0].startswith("mutation timing: baseline selected runs=")
