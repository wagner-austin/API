"""The mutation step's outcome on the verdict line (MCPs board task 637f648f).

Every tail here is lines copied from a real check's transcript on its node,
colours stripped, each named by its fleet job and log; long paths inside a
stack trace are shortened and nothing else is changed. Each expected field
is worked by hand from those lines: the summary's two counts, the error's
code and the check budget line's span.
"""

from __future__ import annotations

from fleet.core import verdict
from fleet.core.mutation_verdict import read_mutation, read_outcome, read_span

#: Fleet job a5feffe9, packages/db at 626fa0d7 on pendragon
#: (MCPs-packages-db-pendragon-1794104941.log): every test passed at 100
#: percent coverage and the step found 8 of 453 mutants surviving.
FAILED_TAIL = (
    "stryker: 18:43:59 (713756) INFO MutationTestExecutor Done in 13 minutes and 19 seconds.\n"
    "MUTANT SURVIVED src/agent-tasks/definition-references.ts:65:7 "
    'ConditionalExpression -> "true"\n'
    'MUTANT SURVIVED src/types/agent-task-definition.ts:64:50 ArrowFunction -> "() => undefined"\n'
    "mutation: FAILED: 8 of 453 mutant(s) made in 18 src file(s) changed against origin/main "
    "(merge base 603a6306cac7020691024f8d486748d5c024ad79) survived. Kill each with a test, or "
    "rewrite the code so the mutation cannot change what it does.\n"
    "make[1]: *** [Makefile:46: _test-unlocked] Error 1\n"
    "fleet-phase test ended 2026-11-08T02:43:59Z after 868 s, exit 2\n"
    "CHECK BUDGET: packages/db took 68s of 300s (setup 0s, suite 868s, queued 0s (not counted); "
    "mutation testing 801s of its own 900s bound (not counted)).\n"
    "make: *** [Makefile:49: check] Error 2\n"
)

#: Fleet job 5c879052, packages/db at 1505fa77 on sedona
#: (MCPs-packages-db-sedona-1794105035.log): 275 mutants, none survived.
PASSED_TAIL = (
    "mutation: 275 mutant(s) in 40 src file(s); StrykerJS runs 56 of the package's 852 test "
    "file(s) (31 the change adds or changes, 25 beside a changed source)\n"
    "stryker: 18:40:40 (1158606) INFO MutationTestExecutor Done in 8 minutes and 27 seconds.\n"
    "mutation: passed: 0 of 275 mutant(s) made in 40 src file(s) changed against origin/main "
    "(merge base 5b9123a1e40f90f0f4d8b7505995137050414ad7) survived\n"
    "CHECK BUDGET: packages/db took 51s of 300s (setup 1s, suite 559s, queued 0s (not counted); "
    "mutation testing 509s of its own 900s bound (not counted)).\n"
)

#: tools/fleet's own check on colossus (tools-fleet-colossus-1794090910.log):
#: its commit added no src line, and API's step records a 0 s span.
NOT_APPLICABLE_TAIL = (
    "mutation: not applicable: 0 lines added to src files against origin/main (merge base "
    "c6b228f01419c5bc7e12f663621ac788fc7b8e6e), so 0 mutants were made\n"
    "mutation: 0s, recorded as the check's mutation testing\n"
    "CHECK BUDGET: tools/fleet took 112s of 300s (the whole make check, run by check-budget with "
    "no lock to queue on; mutation testing 0s of its own 900s bound (not counted)).\n"
)

#: Fleet job 0a1c6bce, packages/db at 4c9ff953 on sedona
#: (MCPs-packages-db-sedona-1794087831.log): StrykerJS's initial test run
#: timed out and the TypeScript step raised its named error.
STRYKER_FAILED_TAIL = (
    "stryker: 13:51:24 (3438049) ERROR DryRunExecutor Initial test run timed out!\n"
    "stryker: Error: Something went wrong in the initial test run\n"
    "\n"
    "MutationStepError: MUTATION_STRYKER_FAILED: stryker run exited 1; its log is the stryker: "
    "lines above\n"
    "    at runMutationStep (file:///.../mcp-shared/dist/src/mutation/step.js:373:15)\n"
    "fleet-phase lint ended 2026-11-07T21:45:02Z after 32 s, exit 0\n"
    "CHECK BUDGET: packages/db took 62s of 300s (setup 1s, suite 415s, queued 0s (not counted); "
    "mutation testing 355s of its own 900s bound (not counted)).\n"
)

#: packages/maketools on lacrymal (MCPs-packages-maketools-lacrymal-1794108046.log):
#: the Python step's unmutated baseline failed, and the step recorded no
#: span, so the budget line names none.
BASELINE_FAILED_TAIL = (
    '  File ".../mcp-shared-py/src/mcp_shared_py/mutation/trials.py", line 142, in run_baseline\n'
    "    raise MutationStepError(\n"
    "mcp_shared_py.mutation.context.MutationStepError: MUTATION_BASELINE_FAILED: "
    "tests/test_fleet_proof_routing.py::test_each_named_task_is_told_once_with_its_commits\n"
    "fleet-phase lint ended 2026-11-08T03:21:30Z after 31 s, exit 0\n"
    "CHECK BUDGET: packages/maketools took 97s of 300s (setup 7s, suite 90s, queued 0s (not "
    "counted)).\n"
)

#: Fleet job 217b306c, packages/db at 9124b39d on serendipity
#: (MCPs-packages-db-serendipity-1794106470.log): a test of the step failed
#: and vitest's diff printed the summary it expected; the suite failed before
#: any step ran.
TEST_DIFF_TAIL = (
    '+     "mutation: FAILED: 8 of 15 mutant(s) made in 3 src file(s) changed against origin/main '
    "(merge base 02b866a00d3470b1700300eff855d3d96341c64a) survived. Kill each with a test, or "
    'rewrite the code so the mutation cannot change what it does.",\n'
    "CHECK BUDGET: packages/db took 86s of 300s (setup 0s, suite 85s, queued 0s (not counted)).\n"
)


#: Fleet job 27baa025, osrs-lab/brain at f158a639 on loki
#: (osrs-lab-brain-loki-1795061440.log): PIT made 2041 mutants and detected
#: every one, its history for that digest was new so none was reused, and the
#: task ran 289 s (PIT's own total read 4 minutes and 48 seconds).
OSRS_TAIL = (
    "MUTATION_HISTORY :mutationTest: kept "
    "osrs-brain-f949a23c4c7d765bc5646bacdc0226b87276e8499c7fe043963f998168562f37.history\n"
    "MUTATION TOTAL :mutationTest: 2041 of 2041 detected (KILLED 2039, TIMED_OUT 2); "
    "0 verdicts reused from kept history; threshold 100%\n"
    "\n"
    "> Task :check\n"
    "mutation: passed: 0 of 2041 mutant(s) made in 1 mutation step(s): :mutationTest; "
    "289s mutation testing, 0 verdict(s) reused from kept history\n"
    "TESTS :input-policy:test: 7 passed, 0 failed, 0 skipped of 7\n"
    "TESTS :mutation-history:test: 19 passed, 0 failed, 0 skipped of 19\n"
    "TESTS :test: 572 passed, 0 failed, 0 skipped of 572\n"
    "FLEET_RUN: generation=1794418226 began=no phases=check:326s stores=unread\n"
)


def test_a_step_keeping_a_history_reads_its_own_seconds_and_its_reuse() -> None:
    assert read_span(OSRS_TAIL) == "289s"
    assert read_mutation(OSRS_TAIL) == "passed:0/2041,289s,reused:0"


def test_a_reuse_count_is_the_summary_s_own() -> None:
    # OSRS_TAIL with its count changed, as a warm check of the same digest
    # prints it: the count is read, not assumed.
    warm = OSRS_TAIL.replace("0 verdict(s) reused", "1946 verdict(s) reused")
    assert read_mutation(warm) == "passed:0/2041,289s,reused:1946"


def test_reuse_is_read_only_off_the_line_the_step_ended_on() -> None:
    # A step keeping no history ended the check: no reuse is reported for it,
    # and the span is the later budget line's.
    assert read_mutation(OSRS_TAIL + PASSED_TAIL) == "passed:0/275,509s/900s"
    assert read_mutation(PASSED_TAIL + OSRS_TAIL) == "passed:0/2041,289s,reused:0"
    # A step that refused after the history's summary ended the check.
    assert read_mutation(OSRS_TAIL + BASELINE_FAILED_TAIL) == "error:MUTATION_BASELINE_FAILED,289s"


def test_a_history_summary_inside_a_test_s_output_is_not_read() -> None:
    summary = OSRS_TAIL.splitlines()[4]
    assert summary.startswith("mutation: passed: 0 of 2041 ")
    quoted = '+     "' + summary + '",\n'
    assert read_mutation(quoted) == "unread"
    trailing = summary + " and more\n"
    assert read_mutation(trailing) == "passed:0/2041,unread"


def test_a_step_that_found_survivors_reads_failed_with_its_count_and_span() -> None:
    assert read_mutation(FAILED_TAIL) == "failed:8/453,801s/900s"


def test_a_step_that_killed_every_mutant_reads_passed() -> None:
    assert read_mutation(PASSED_TAIL) == "passed:0/275,509s/900s"


def test_a_change_with_nothing_to_mutate_reads_not_applicable() -> None:
    assert read_mutation(NOT_APPLICABLE_TAIL) == "not-applicable,0s/900s"


def test_a_step_that_raised_reads_its_code_with_the_span_it_recorded() -> None:
    assert read_mutation(STRYKER_FAILED_TAIL) == "error:MUTATION_STRYKER_FAILED,355s/900s"


def test_a_python_step_s_error_is_read_through_its_module_path_without_a_span() -> None:
    assert read_mutation(BASELINE_FAILED_TAIL) == "error:MUTATION_BASELINE_FAILED,unread"


def test_a_summary_inside_a_test_s_diff_is_not_the_step_s_outcome() -> None:
    assert read_outcome(TEST_DIFF_TAIL) == "unread"
    assert read_mutation(TEST_DIFF_TAIL) == "unread"


def test_a_tail_with_neither_line_reads_unread() -> None:
    assert read_outcome("=== ALL CHECKS PASSED ===\n") == "unread"
    assert read_span("=== ALL CHECKS PASSED ===\n") == "unread"
    assert read_mutation("=== ALL CHECKS PASSED ===\n") == "unread"


def test_a_span_with_no_outcome_keeps_the_span() -> None:
    # A step stopped after it recorded its span and before its summary: the
    # budget line alone is left of PASSED_TAIL's step.
    budget = PASSED_TAIL.splitlines()[-1]
    assert read_span(budget) == "509s/900s"
    assert read_mutation(budget) == "unread,509s/900s"


def test_the_last_of_the_step_s_lines_is_the_outcome() -> None:
    assert read_outcome(FAILED_TAIL + PASSED_TAIL) == "passed:0/275"
    assert read_outcome(PASSED_TAIL + FAILED_TAIL) == "failed:8/453"
    assert read_outcome(PASSED_TAIL + STRYKER_FAILED_TAIL) == "error:MUTATION_STRYKER_FAILED"
    assert read_outcome(STRYKER_FAILED_TAIL + NOT_APPLICABLE_TAIL) == "not-applicable"
    assert read_span(FAILED_TAIL + PASSED_TAIL) == "509s/900s"


def test_the_verdict_line_carries_the_field_before_the_results_path() -> None:
    judged = verdict.judge(
        job_id="a5feffe9-9a34-4b0e-8f62-1c3f4b2b9f10",
        project="MCPs/packages/db",
        sha="626fa0d7" + "0" * 32,
        node="pendragon",
        exit_code=2,
        tail="\x1b[32m" + FAILED_TAIL + "\x1b[39m",
        ended_unix=1794104639,
        log_path="/home/corvis/fleet/stage/logs/MCPs-packages-db-pendragon-1794104941.log",
        results_path="/home/corvis/fleet/stage/logs/MCPs-packages-db-pendragon-1794104941.results",
        run_id="MCPs-packages-db-pendragon-1794104941",
        workers=3,
    )
    assert judged["mutation"] == "failed:8/453,801s/900s"
    assert verdict.render_verdict(judged).endswith(
        " artifact=unread mutation=failed:8/453,801s/900s stalls=unread containers=unread "
        "results=pendragon:/home/corvis/fleet/stage/logs/MCPs-packages-db-pendragon-1794104941.results"
    )


#: Fleet job 97bc70f3, coax-drone at b0e296fe on serendipity
#: (coax-drone-serendipity-1795872426.log lines 441-454): MCPs' Python step
#: ran its 896 mutants on five workers, none by the whole suite, and printed
#: no maketools budget line, so its span is unread (MCPs board task b9bf5690).
WHOLE_SUITE_TAIL = (
    ".../check-env/bin/python3 -m mcp_shared_py.mutation lease-bounded --bound-seconds 3600 "
    "--suite-report exports/verification/pytest.junit.xml\n"
    "mutation timing: baseline selected runs=138 seconds=487.277\n"
    "mutation timing: baseline whole-suite runs=0 seconds=0.000\n"
    "mutation timing: mutant selected runs=1187 seconds=4013.587\n"
    "mutation timing: mutant whole-suite runs=0 seconds=0.000\n"
    "mutation timing: slow mutant selected seconds=26.579 calc/budget/dc_link.py:253:69 "
    "core/ReplaceBinaryOperator_Div_FloorDiv occurrence=3 tests=20\n"
    "mutation timing: slow baseline selected seconds=23.578 tests=5\n"
    "mutation: trials ran on 5 worker(s) of the 5 PYTEST_XDIST_AUTO_NUM_WORKERS granted, 4 in a "
    "detached worktree of HEAD beside the package itself\n"
    "mutation: the step took 919 s, bounded by the fleet lease of the check that ran it, not by a "
    "maketools check lock\n"
    "mutation: 896 mutant(s): 896 run by the tests covering their line, 0 by the whole suite "
    "(lines run only at import), 0 by no test; 194 more in annotations, parameter markers and "
    "typing-only decorators are not code\n"
    "mutation: passed: 0 of 896 mutant(s) made in 13 source file(s) changed against origin/main "
    "(merge base dbd4af8a6ae33275b4d39c90be939e649e27abca) survived\n"
)

#: Fleet job afb54e6a, coax-drone at 903f70d7 on loki
#: (coax-drone-loki-1795780797.log lines 261-270 and 1111, the MUTANT NOT RUN
#: lines between them left out): one decorator's mutant ran the whole suite
#: for 2691 s and the step stopped at its bound (MCPs board task b9bf5690).
OVER_BOUND_TAIL = (
    "mutation timing: baseline selected runs=13 seconds=546.516\n"
    "mutation timing: baseline whole-suite runs=1 seconds=1319.661\n"
    "mutation timing: mutant selected runs=298 seconds=765.287\n"
    "mutation timing: mutant whole-suite runs=1 seconds=2691.325\n"
    "mutation timing: slow mutant whole-suite seconds=2691.325 "
    "calc/budget/quantity_electric.py:208:5 core/RemoveDecorator occurrence=30 tests=0\n"
    "mutation: the step took 5335 s, bounded by the fleet lease of the check that ran it, not by "
    "a maketools check lock\n"
    "mutation: 1160 mutant(s): 1145 run by the tests covering their line, 15 by the whole suite "
    "(lines run only at import), 0 by no test; 187 more in annotations and parameter markers are "
    "not code\n"
    "MUTANT NOT RUN, THE BOUND CAME calc/budget/quantity_electric.py:321:35 "
    'ReplaceBinaryOperator_Mul_LShift -> "return Charge(self.si * other.si)"\n'
    "mcp_shared_py.mutation.context.MutationStepError: MUTATION_OVER_BOUND: 299 of the 1160 "
    "mutant(s) the tests run in 18 source file(s) had been run when the step's 3600 s bound "
    "came, so 861 were not run, beside 1 already uncaught, each named above; HEAD's bytes are "
    "back in each file it mutates and its span is recorded. A change too large to mutate inside "
    "the bound is one to split\n"
)


def test_a_python_step_reads_how_many_mutants_ran_the_whole_suite() -> None:
    # Board task e2231560: only the transcript said no decorator mutant ran
    # the whole suite, so no query on the queue's post could decide it.
    assert read_mutation(WHOLE_SUITE_TAIL) == "passed:0/896,unread,whole-suite:0"
    assert read_mutation(OVER_BOUND_TAIL) == "error:MUTATION_OVER_BOUND,unread,whole-suite:1"


def test_the_whole_suite_count_is_the_mutants_line_s_own() -> None:
    # The baseline's whole-suite line is not the mutants', and the count is
    # read, not assumed.
    baseline = WHOLE_SUITE_TAIL.replace(
        "baseline whole-suite runs=0 seconds=0.000", "baseline whole-suite runs=7 seconds=1.000"
    )
    assert read_mutation(baseline) == "passed:0/896,unread,whole-suite:0"
    fifteen = WHOLE_SUITE_TAIL.replace(
        "mutant whole-suite runs=0 seconds=0.000", "mutant whole-suite runs=15 seconds=2691.325"
    )
    assert read_mutation(fifteen) == "passed:0/896,unread,whole-suite:15"


def test_a_python_summary_whose_timing_the_tail_lost_reads_the_count_unread() -> None:
    summary = WHOLE_SUITE_TAIL.splitlines()[-1] + "\n"
    assert read_mutation(summary) == "passed:0/896,unread,whole-suite:unread"


def test_the_whole_suite_count_is_read_only_for_the_run_that_ended_the_check() -> None:
    # StrykerJS ended the check after the Python step: it prints no such
    # line, so the earlier run's count is not reported as its own.
    assert read_mutation(WHOLE_SUITE_TAIL + PASSED_TAIL) == "passed:0/275,509s/900s"
    assert read_mutation(PASSED_TAIL + WHOLE_SUITE_TAIL) == "passed:0/896,509s/900s,whole-suite:0"
    # A timing line a test printed inside an assertion is not the step's.
    quoted = '+     "mutation timing: mutant whole-suite runs=4 seconds=1.000",\n'
    assert read_mutation(quoted + WHOLE_SUITE_TAIL.splitlines()[-1]) == (
        "passed:0/896,unread,whole-suite:unread"
    )


def test_the_verdict_line_carries_the_whole_suite_count() -> None:
    judged = verdict.judge(
        job_id="97bc70f3-e2df-4a6f-920a-848a053276b8",
        project="coax-drone",
        sha="b0e296fed4e6ad93c98fb3b80bcd10a2c2dc25d2",
        node="serendipity",
        exit_code=0,
        tail=WHOLE_SUITE_TAIL,
        ended_unix=1795872162,
        log_path="/home/corvis/fleet/stage/logs/coax-drone-serendipity-1795872426.log",
        results_path="/home/corvis/fleet/stage/logs/coax-drone-serendipity-1795872426.results",
        run_id="coax-drone-serendipity-1795872426",
        workers=5,
    )
    assert judged["mutation"] == "passed:0/896,unread,whole-suite:0"
    assert " mutation=passed:0/896,unread,whole-suite:0 " in verdict.render_verdict(judged)
