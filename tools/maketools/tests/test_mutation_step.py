"""Tests for :mod:`maketools.mutation.step`, lifted from MCPs (MCPs task e52e5148).

Through :mod:`tests._mutation_world`, over the commit
:mod:`tests._mutation_scenario` describes: a module constant run only at
import (the whole suite), a comparison the tests keep alive, one on a
continued line they kill with the same tests, a function no test calls, an
annotation that is not code, and a mutant on a line the commit did not add.
"""

from __future__ import annotations

import shlex

import pytest

from maketools.mutation.context import MutationErrorCode, MutationStepError, Ran
from maketools.mutation.routing import read_contexts, selection
from maketools.mutation.step import differing_from_head, run_mutation_step

from ._mutation_scenario import (
    CONTEXTS,
    CONTINUED,
    KEPT,
    STATIC,
    TESTS,
    coverage_report,
    junit_report,
    scenario_world,
)
from ._mutation_world import (
    COSMIC_RAY,
    ENVIRONMENT,
    ONE_WORKER,
    PACKAGE,
    PYTHON,
    RUN_DIR,
    RUN_ENVIRONMENT,
    SUITE_REPORT,
    World,
    failed,
    ok,
)

# Proof timings, trial timings and the final diagnostic span. No clock
# read decides whether the next selected mutant may run.
TIMES = [
    1000.0,
    1001.0,
    1001.0,
    1051.0,
    1051.0,
    1052.0,
    1053.0,
    1054.0,
    1054.0,
    1056.5,
    1056.5,
    1057.0,
    1058.0,
    1059.0,
    1060.0,
    3200.4,
]
TIMING_LINES = [
    "mutation timing: baseline selected runs=1 seconds=2.500",
    "mutation timing: baseline whole-suite runs=1 seconds=50.000",
    "mutation timing: mutant selected runs=2 seconds=2.000",
    "mutation timing: mutant whole-suite runs=1 seconds=1.000",
    "mutation timing: slow baseline whole-suite seconds=50.000 tests=0",
    "mutation timing: slow baseline selected seconds=2.500 tests=2",
    "mutation timing: slow mutant whole-suite seconds=1.000 "
    "src/p/m.py:1:9 core/NumberReplacer occurrence=0 tests=0",
    "mutation timing: slow mutant selected seconds=1.000 "
    "src/p/m.py:5:18 core/ReplaceComparisonOperator_GtE_Gt occurrence=0 tests=2",
    "mutation timing: slow mutant selected seconds=1.000 "
    "src/p/m.py:6:15 core/ReplaceComparisonOperator_Lt_LtE occurrence=0 tests=2",
]
PYTEST = (
    f"exec {PYTHON} -W error::SyntaxWarning -m pytest -x -q -p no:cacheprovider"
    " -p maketools.mutation.testing_exception"
)
NAMED = f"{PYTEST} -n 0 tests/test_m.py::test_check tests/test_m.py::test_edge"


def _mutant(site: tuple[str, str, int, int, int], timeout: int, script: str) -> list[str]:
    path, operator, occurrence, _, _ = site
    tests = shlex.join(["timeout", "--kill-after=10", str(timeout), "sh", "-c", script])
    return [COSMIC_RAY, "mutate-and-test", path, operator, str(occurrence), tests]


def test_a_commit_is_mutated_judged_and_reported_in_one_run() -> None:
    world, _ = scenario_world([*TIMES])
    assert run_mutation_step(world.context()) == 1
    assert world.argvs() == [
        ["git", "rev-parse", "--verify", "--quiet", "refs/remotes/origin/main^{commit}"],
        ["git", "merge-base", "HEAD", "refs/remotes/origin/main"],
        [
            "git",
            "diff",
            "--unified=0",
            "--relative",
            "--diff-filter=ACMR",
            "--no-color",
            "--no-ext-diff",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "base123",
            "HEAD",
            "--",
            "src",
        ],
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "src/p/m.py",
            "src/p/old.py",
        ],
        [
            PYTHON,
            "-c",
            "import importlib.metadata; print(importlib.metadata.version('cosmic-ray'))",
        ],
        [COSMIC_RAY, "init", "/scratch/run/cosmic-ray.toml", "/scratch/run/session.sqlite"],
        [COSMIC_RAY, "dump", "/scratch/run/session.sqlite"],
        [
            PYTHON,
            "-m",
            "coverage",
            "json",
            "--show-contexts",
            "--include=src/p/m.py,src/p/old.py",
            "-o",
            "/scratch/run/coverage.json",
        ],
        # Each run is proved unmutated just before its first mutant runs it.
        ["sh", "-c", PYTEST],
        _mutant(STATIC, 180, PYTEST),
        ["sh", "-c", NAMED],
        _mutant(KEPT, 38, NAMED),
        _mutant(CONTINUED, 38, NAMED),
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "src/p/m.py",
            "src/p/old.py",
        ],
    ]
    assert world.spans == [2200]
    # Every command runs in the package itself: a run granted no workers makes no copy.
    assert set(world.cwds) == {PACKAGE}
    assert world.lines == [
        *TIMING_LINES,
        ONE_WORKER,
        "mutation: 4 mutant(s): 2 run by the tests covering their line, 1 by the whole suite "
        "(lines run only at import), 1 by no test; 1 more in annotations, parameter markers "
        "and typing-only decorators are not code",
        'MUTANT SURVIVED src/p/m.py:5:18 ReplaceComparisonOperator_GtE_Gt -> "return value > '
        '3 and ("',
        "MUTANT SURVIVED, NO TEST RAN IT src/p/m.py:10:14 ReplaceBinaryOperator_Add_Sub -> "
        '"return x + 1"',
        "mutation: FAILED: 2 of 4 mutant(s) made in 2 source file(s) changed against "
        "origin/main "
        "(merge base base123) survived. Kill each with a test, or rewrite the code so the "
        "mutation cannot change what it does.",
    ]
    assert world.files[RUN_DIR / "cosmic-ray.toml"].startswith(
        '[cosmic-ray]\nmodule-path = ["src/p/m.py", "src/p/old.py"]\n'
    )
    assert world.times == []


def test_each_command_gets_the_environment_its_kind_needs() -> None:
    world, _ = scenario_world([*TIMES])
    run_mutation_step(world.context())
    tests_runs = [env for argv, env in world.calls if argv[0] in {"sh", COSMIC_RAY}]
    tool_runs = [env for argv, env in world.calls if argv[0] in {"git", PYTHON}]
    assert {frozenset(env.items()) for env in tests_runs[2:]} == {
        frozenset(RUN_ENVIRONMENT.items())
    }
    assert {frozenset(env.items()) for env in tests_runs[:2] + tool_runs} == {
        frozenset(ENVIRONMENT.items())
    }


def test_each_mutant_runs_file_by_file_by_suite_cost_proving_each_share_first_reached() -> None:
    # KEPT's and CONTINUED's tests span two files: test_a.py, first by path,
    # cost 4.0 s in the suite's report and test_m.py 2.5 s, so test_m.py's
    # share runs first. KEPT survives it, so test_a.py's share is proved and
    # run too; CONTINUED dies in test_m.py's, so test_a.py's never runs for it.
    # The clock reads one second apart: each proof takes 1 s (a 33 s timeout)
    # inside a 3 s timing; 22 reads in all (MCPs task 37ab1578).
    world, commands = scenario_world([float(i) for i in range(22)])
    commands.contexts = {"1": [""], "4": [""], "5": [*TESTS, "tests/test_a.py::u|run"], "9": [""]}
    world.files[SUITE_REPORT] = junit_report({"tests/test_a.py": "4.0", "tests/test_m.py": "2.5"})
    assert run_mutation_step(world.context()) == 1
    trials = [argv for argv in world.argvs() if argv[0] == "sh" or argv[1] == "mutate-and-test"]
    slow = f"{PYTEST} -n 0 tests/test_a.py::u"
    assert trials == [
        ["sh", "-c", PYTEST],
        _mutant(STATIC, 33, PYTEST),
        ["sh", "-c", NAMED],
        _mutant(KEPT, 33, NAMED),
        ["sh", "-c", slow],
        _mutant(KEPT, 33, slow),
        _mutant(CONTINUED, 33, NAMED),
    ]
    assert world.lines[:2] == [
        "mutation timing: baseline selected runs=2 seconds=6.000",
        "mutation timing: baseline whole-suite runs=1 seconds=3.000",
    ]
    survived = [line for line in world.lines if line.startswith("MUTANT SURVIVED src/")]
    assert survived == [
        'MUTANT SURVIVED src/p/m.py:5:18 ReplaceComparisonOperator_GtE_Gt -> "return value > '
        '3 and ("'
    ]
    assert world.times == []


def test_a_run_whose_mutants_are_all_killed_passes() -> None:
    # Start, two four-read proofs, four two-read trials, then the span.
    world, commands = scenario_world([float(i) for i in range(18)])
    commands.survivors = set()
    commands.contexts["10"] = TESTS
    assert run_mutation_step(world.context()) == 0
    assert world.lines == [
        "mutation timing: baseline selected runs=1 seconds=3.000",
        "mutation timing: baseline whole-suite runs=1 seconds=3.000",
        "mutation timing: mutant selected runs=3 seconds=3.000",
        "mutation timing: mutant whole-suite runs=1 seconds=1.000",
        "mutation timing: slow baseline selected seconds=3.000 tests=2",
        "mutation timing: slow baseline whole-suite seconds=3.000 tests=0",
        "mutation timing: slow mutant selected seconds=1.000 "
        "src/p/m.py:10:14 core/ReplaceBinaryOperator_Add_Sub occurrence=0 tests=2",
        "mutation timing: slow mutant whole-suite seconds=1.000 "
        "src/p/m.py:1:9 core/NumberReplacer occurrence=0 tests=0",
        "mutation timing: slow mutant selected seconds=1.000 "
        "src/p/m.py:5:18 core/ReplaceComparisonOperator_GtE_Gt occurrence=0 tests=2",
        ONE_WORKER,
        "mutation: 4 mutant(s): 3 run by the tests covering their line, 1 by the whole suite "
        "(lines run only at import), 0 by no test; 1 more in annotations, parameter markers "
        "and typing-only decorators are not code",
        "mutation: passed: 0 of 4 mutant(s) made in 2 source file(s) changed against "
        "origin/main "
        "(merge base base123) survived",
    ]
    assert world.lines[-1] == (
        "mutation: passed: 0 of 4 mutant(s) made in 2 source file(s) changed against "
        "origin/main "
        "(merge base base123) survived"
    )
    assert "[cosmic-ray]" in world.files[RUN_DIR / "cosmic-ray.toml"]
    assert world.times == []


def test_long_elapsed_time_completes_all_trials_and_keeps_survivors() -> None:
    # The first trial starts after an hour. Wall time must not discard it
    # or turn an incomplete selection into a passing verdict.
    world, _ = scenario_world([1000.0, *[4600.0 + i for i in range(15)]])
    assert run_mutation_step(world.context()) == 1
    operators = [argv[3] for argv in world.argvs() if argv[1:2] == ["mutate-and-test"]]
    assert operators == [STATIC[1], KEPT[1], CONTINUED[1]]
    assert len([line for line in world.lines if line.startswith("MUTANT SURVIVED")]) == 2
    assert world.spans == [3614]
    assert world.times == []


def test_a_commit_adding_no_source_line_makes_no_mutant_and_records_no_span() -> None:
    world = World(lambda argv: ok("base9\n" if argv[1] == "merge-base" else ""), [5.0])
    assert run_mutation_step(world.context()) == 0
    assert world.lines == [
        "mutation: not applicable: 0 lines added to the sources pyproject.toml "
        "[tool.coverage.run] names (src) against origin/main (merge base base9), so 0 mutants "
        "were made"
    ]
    assert len(world.calls) == 3
    assert world.calls[2][0][-2:] == ["--", "src"]
    assert world.spans == []


def test_the_diff_names_every_source_root_and_drops_the_files_omit_matches() -> None:
    hooks_diff = (
        "diff --git a/board-watch.py b/board-watch.py\n+++ b/board-watch.py\n@@ -1,0 +2 @@\n+x\n"
        "diff --git a/board-watch.test.py b/board-watch.test.py\n+++ b/board-watch.test.py\n"
        "@@ -1,0 +2 @@\n+y\n"
        "diff --git a/tests/test_a.py b/tests/test_a.py\n+++ b/tests/test_a.py\n@@ -1,0 +2 @@\n+z\n"
    )

    def answer(argv: list[str]) -> Ran:
        if argv[1] == "merge-base":
            return ok("base9\n")
        return ok(hooks_diff if argv[1] == "diff" else "")

    world = World(answer, [5.0, 6.0])
    world.files[PACKAGE / "pyproject.toml"] = (
        '[tool.coverage.run]\nsource = [".", "scripts"]\nomit = ["*.test.py", "tests/*"]\n'
    )
    world.files[PACKAGE / "board-watch.py"] = "a = 1\nx = 2\n"
    world.files[RUN_DIR / "coverage.json"] = '{"files": {}}'
    world.files[SUITE_REPORT] = junit_report({})
    assert run_mutation_step(world.context()) == 0
    assert world.calls[2][0][-3:] == ["--", ".", "scripts"]
    assert world.files[RUN_DIR / "cosmic-ray.toml"].startswith(
        '[cosmic-ray]\nmodule-path = ["board-watch.py"]\n'
    )
    assert world.lines[-1] == (
        "mutation: passed: 0 of 0 mutant(s) made in 1 source file(s) changed against "
        "origin/main (merge base base9) survived"
    )


def test_a_package_declaring_no_coverage_source_is_refused_before_git_runs() -> None:
    world = World(lambda argv: ok(), [5.0])
    world.files[PACKAGE / "pyproject.toml"] = "[tool.coverage.run]\nbranch = true\n"
    with pytest.raises(MutationStepError) as raised:
        run_mutation_step(world.context())
    assert raised.value.code == MutationErrorCode.SOURCES_UNDECLARED
    assert world.calls == []


def test_a_tree_without_origin_main_is_refused_rather_than_read_as_no_change() -> None:
    world = World(lambda argv: failed(1, ""), [5.0])
    with pytest.raises(MutationStepError) as raised:
        run_mutation_step(world.context())
    assert str(raised.value).startswith(
        "MUTATION_BASE_UNAVAILABLE: refs/remotes/origin/main names no commit here (git "
        "rev-parse exited 1), so nothing says what this commit changes against main."
    )
    assert len(world.calls) == 1


def test_a_changed_file_differing_from_head_is_refused_before_anything_is_mutated() -> None:
    world, commands = scenario_world([*TIMES])
    commands.statuses = [" M src/p/m.py\n"]
    with pytest.raises(MutationStepError) as raised:
        run_mutation_step(world.context())
    assert str(raised.value) == (
        "MUTATION_TREE_DIRTY: src/p/m.py differ from HEAD; the step mutates files in place and "
        "puts HEAD's bytes back, so it runs only over committed work"
    )
    assert len(world.calls) == 4


def test_a_file_left_mutated_is_restored_from_head_and_refused() -> None:
    world, commands = scenario_world([*TIMES])
    commands.statuses = ["", " M src/p/m.py\n M src/p/old.py\n"]
    with pytest.raises(MutationStepError) as raised:
        run_mutation_step(world.context())
    assert str(raised.value) == (
        "MUTATION_TREE_NOT_RESTORED: cosmic-ray left src/p/m.py, src/p/old.py differing from "
        "HEAD after mutating in place; HEAD's bytes were put back"
    )
    assert world.argvs()[-1] == [
        "git",
        "restore",
        "--source=HEAD",
        "--worktree",
        "--",
        "src/p/m.py",
        "src/p/old.py",
    ]


@pytest.mark.parametrize(
    ("key", "code"),
    [
        (f"{PYTHON} -m coverage", MutationErrorCode.COVERAGE_UNAVAILABLE),
        (f"{COSMIC_RAY} init /scratch/run/cosmic-ray.toml", MutationErrorCode.COSMIC_RAY_FAILED),
    ],
)
def test_a_failing_tool_is_refused_with_its_code(key: str, code: MutationErrorCode) -> None:
    world, commands = scenario_world([*TIMES])
    commands.endings[key] = failed(1, "broken")
    with pytest.raises(MutationStepError) as raised:
        run_mutation_step(world.context())
    assert raised.value.code == code
    assert str(raised.value).endswith("exited 1: broken")


def test_git_status_names_each_differing_file_after_its_two_status_letters() -> None:
    world = World(lambda argv: ok(" M src/a.py\nMM src/b c.py\n"), [])
    assert differing_from_head(world.context(), ["src/a.py"]) == ["src/a.py", "src/b c.py"]


def test_coverage_contexts_decode_per_file_per_line() -> None:
    world = World(lambda argv: ok(), [])
    world.files[RUN_DIR / "coverage.json"] = coverage_report(CONTEXTS)
    assert read_contexts(world.context(), ["src/p/m.py"]) == {
        "src/p/m.py": {
            1: frozenset({""}),
            4: frozenset({""}),
            5: frozenset({*TESTS, "tests/test_m.py::test_check|setup"}),
            9: frozenset({""}),
        }
    }


@pytest.mark.parametrize(
    ("contexts", "tests"),
    [
        (None, None),
        (frozenset({""}), ()),
        (
            frozenset({"", "tests/a.py::t|run", "tests/a.py::t|setup", "tests/a.py::u[x|y]|run"}),
            ("tests/a.py::t", "tests/a.py::u[x|y]"),
        ),
        # MCPs task 52017b1e, fleet job 0ab3cfd3: an xdist_group's
        # ``@<group>`` suffix is dropped, an ``@`` inside a parameter is
        # kept, and a group suffix after a parameter goes.
        (
            frozenset(
                {
                    "tests/b.py::t@fleet-lock|run",
                    "tests/b.py::u[a@b]|run",
                    "tests/b.py::v[c@d]@fleet-lock|call",
                }
            ),
            ("tests/b.py::t", "tests/b.py::u[a@b]", "tests/b.py::v[c@d]"),
        ),
    ],
)
def test_a_lines_tests_are_its_context_names_less_phase_and_import(
    contexts: frozenset[str] | None, tests: tuple[str, ...] | None
) -> None:
    assert selection(contexts) == tests


def test_external_cancellation_between_trials_restores_dirty_sources_and_reports() -> None:
    world, commands = scenario_world([*TIMES])
    commands.statuses = ["", " M src/p/m.py\n"]
    cancelled = [False]
    orig_call = commands.__call__

    def scripted(argv: list[str]) -> Ran:
        ran = orig_call(argv)
        if len(argv) >= 2 and argv[1] == "mutate-and-test":
            cancelled[0] = True
        return ran

    world.answer = scripted
    ctx = world.context()._replace(cancelled=lambda: cancelled[0])
    with pytest.raises(MutationStepError) as raised:
        run_mutation_step(ctx)
    assert raised.value.code == MutationErrorCode.INTERRUPTED
    assert "interrupted before taking the next mutant" in str(raised.value)
    argvs = world.argvs()
    restore = ["git", "restore", "--source=HEAD", "--worktree", "--", "src/p/m.py", "src/p/old.py"]
    assert restore in argvs
    assert world.spans == [54]
    assert (
        "mutation: INTERRUPTED: 1 of 3 mutant(s) finished before external cancellation; "
        "HEAD's bytes restored; no passing verdict"
    ) in world.lines
    assert not any(line.startswith("mutation: passed:") for line in world.lines)


def test_external_cancellation_mid_command_reports_interrupted_without_restore_when_clean() -> None:
    world, commands = scenario_world([100.0, *[213.0] * 30])
    commands.statuses = ["", ""]
    cancelled = [False]
    orig_call = commands.__call__

    def scripted(argv: list[str]) -> Ran:
        if len(argv) >= 2 and argv[1] == "mutate-and-test":
            cancelled[0] = True
            return failed(-9, "killed")
        return orig_call(argv)

    world.answer = scripted
    ctx = world.context()._replace(cancelled=lambda: cancelled[0])
    with pytest.raises(MutationStepError) as raised:
        run_mutation_step(ctx)
    assert raised.value.code == MutationErrorCode.INTERRUPTED
    assert "interrupted while running " in str(raised.value)
    assert "mutate-and-test" in str(raised.value)
    argvs = world.argvs()
    assert not any(argv[:2] == ["git", "restore"] for argv in argvs)
    assert world.spans == [113]
    assert (
        "mutation: INTERRUPTED: 0 of 3 mutant(s) finished before external cancellation; "
        "HEAD's bytes restored; no passing verdict"
    ) in world.lines
    assert not any(line.startswith("mutation: passed:") for line in world.lines)
