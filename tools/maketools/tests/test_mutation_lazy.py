"""A test file's share is proved unmutated only when a trial first reaches it (board task 37ab1578)."""

from __future__ import annotations

from pathlib import Path

from platform_core.json_utils import JSONObject, JSONValue, dump_json_str

from maketools.mutation.context import Ran
from maketools.mutation.step import run_mutation_step

from ._mutation_scenario import coverage_report, junit_report
from ._mutation_world import COSMIC_RAY, PACKAGE, PYTHON, RUN_DIR, SUITE_REPORT, World, ok
from .test_mutation_trials import KILLED

MODULE = "\n".join(
    [
        "def fast(value: int) -> bool:",  # 1
        "    return value >= 3",  # 2
        "",
        "",
        "def slow(value: int) -> bool:",  # 5
        "    return value < 9",  # 6
        "",
    ]
)
DIFF = (
    "diff --git a/src/p/m.py b/src/p/m.py\nnew file mode 100644\n--- /dev/null\n"
    "+++ b/src/p/m.py\n@@ -0,0 +1,6 @@\n+def fast\n+    return\n+\n+\n+def slow\n+    return\n"
)

SLOW = "tests/test_drawing.py::test_drawing"
FAST = "tests/test_fast.py::test_fast"
SUITE = junit_report({"tests/test_drawing.py": "1800.0", "tests/test_fast.py": "0.5"})

ON_BOTH = ("src/p/m.py", "core/ReplaceComparisonOperator_GtE_Gt", 0, 2, 17)
ON_SLOW = ("src/p/m.py", "core/ReplaceComparisonOperator_Lt_LtE", 0, 6, 17)
ON_SLOW_NUMBER = ("src/p/m.py", "core/NumberReplacer", 0, 6, 19)

CONTEXTS = {"1": [""], "2": [f"{FAST}|run", f"{SLOW}|run"], "5": [""], "6": [f"{SLOW}|run"]}


def _dump(sites: list[tuple[str, str, int, int, int]]) -> str:
    lines: list[str] = []
    for path, operator, occurrence, line, column in sites:
        mutation: JSONObject = {
            "module_path": path,
            "operator_name": operator,
            "occurrence": occurrence,
            "start_pos": [line, column],
            "end_pos": [line, column + 1],
            "operator_args": {},
            "definition_name": "x",
        }
        work_item: JSONObject = {"job_id": "j", "mutations": [mutation]}
        dumped: list[JSONValue] = [work_item, None]
        lines.append(dump_json_str(dumped, compact=False))
    return "\n".join(lines)


class Commands:
    """Answers for the module above, keeping the clock each command advances."""

    def __init__(self, files: dict[Path, str], sites: list[tuple[str, str, int, int, int]]) -> None:
        self.files = files
        self.dump = _dump(sites)
        self.clock = 0.0

    def __call__(self, argv: list[str]) -> Ran:
        self.clock += 1800.0 if any(SLOW in word for word in argv) else 1.0
        if argv[:2] == ["git", "merge-base"]:
            return ok("base123\n")
        if argv[:2] == ["git", "diff"]:
            return ok(DIFF)
        if argv[:2] == [COSMIC_RAY, "dump"]:
            return ok(self.dump)
        if argv[:3] == [PYTHON, "-m", "coverage"]:
            self.files[RUN_DIR / "coverage.json"] = coverage_report(CONTEXTS)
        written = [word for word in argv[-1].split() if word.startswith("--junitxml=")]
        for word in written:
            self.files[Path(word.removeprefix("--junitxml="))] = SUITE
        if argv[:2] == [COSMIC_RAY, "mutate-and-test"]:
            return ok(KILLED)
        return ok()


class ClockedWorld(World):
    """A world whose clock reads what its commands have cost so far."""

    def __init__(self, sites: list[tuple[str, str, int, int, int]]) -> None:
        files: dict[Path, str] = {}
        self.commands = Commands(files, sites)
        super().__init__(self.commands, [])
        files.update(self.files)
        self.files = files
        files[PACKAGE / "src/p/m.py"] = MODULE
        files[SUITE_REPORT] = SUITE

    def _now(self) -> float:
        return self.commands.clock

    def proofs(self) -> list[str]:
        return [argv[2] for argv in self.argvs() if argv[:2] == ["sh", "-c"]]

    def trials(self) -> list[str]:
        return [argv[-1] for argv in self.argvs() if argv[1:2] == ["mutate-and-test"]]


def test_a_mutant_a_cheap_file_kills_never_proves_or_runs_the_slow_file() -> None:
    world = ClockedWorld([ON_BOTH])
    assert run_mutation_step(world.context()) == 0
    assert [(FAST in script, SLOW in script) for script in world.proofs()] == [(True, False)]
    assert [(FAST in tests, SLOW in tests) for tests in world.trials()] == [(True, False)]
    assert not any(SLOW in " ".join(argv) for argv in world.argvs())
    assert "mutation timing: baseline selected runs=1 seconds=1.000" in world.lines


def test_a_slow_proof_does_not_discard_the_trials_it_prepares() -> None:
    world = ClockedWorld([ON_BOTH, ON_SLOW, ON_SLOW_NUMBER])
    assert run_mutation_step(world.context()) == 0
    assert [(FAST in script, SLOW in script) for script in world.proofs()] == [
        (True, False),
        (False, True),
    ]
    assert [(FAST in tests, SLOW in tests) for tests in world.trials()] == [
        (True, False),
        (False, True),
        (False, True),
    ]
    assert world.commands.clock > 5400
    assert world.lines[-1].startswith("mutation: passed: 0 of 3 mutant(s)")
