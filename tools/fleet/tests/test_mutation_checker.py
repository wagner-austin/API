"""A project's mutation step memory, declared in the registry (MCPs board task 330b0465, board task 0d315e08).

Each booking below is worked by hand from the rule: a run is booked its
workers times ``worker_ram_gb``, or, for a project that declares a mutation
step, the step's smallest run when that is more. That run peaks at the
larger of two phases: while it checks, StrykerJS's own process (one worker),
one checker (its ``ram_gb``) and one test runner (the runner's ``ram_gb``);
once the checker is freed, its own process and two runners.
"""

from __future__ import annotations

import pytest
from platform_core.json_utils import JSONObject, JSONTypeError, JSONValue

from fleet.contracts.mutation_checker import (
    MutationChecker,
    MutationStep,
    decode_mutation_checker,
    decode_mutation_step,
    encode_mutation_checker,
    encode_mutation_step,
    mutation_floor_gb,
)
from fleet.contracts.mutation_runner import MutationRunner
from fleet.contracts.project import (
    decode_project_config,
    encode_project_config,
    run_ram_gb,
)

#: How the declaration below was measured.
MEASURED = "checker_peak.py, 0.86 GB at 700 MB"

#: A declaration as the registry writes it: a 700 MB cap charged 1.0 GB.
DECLARED: JSONObject = {"heap_mb": 700, "ram_gb": 1.0, "measurement": MEASURED}

#: Its decoded form.
CHECKER = MutationChecker(heap_mb=700, ram_gb=1.0, measurement=MEASURED)

#: A runner declaration as the registry writes it: one worker's 0.5 GB.
RUNNER_DECLARED: JSONObject = {"ram_gb": 0.5, "measurement": "runner_peak, 0.32 GB"}

#: Its decoded form.
RUNNER = MutationRunner(ram_gb=0.5, measurement="runner_peak, 0.32 GB")


def _checker(heap_mb: int, ram_gb: float) -> JSONObject:
    """A declaration of a cap and a charge.

    Args:
        heap_mb: The cap.
        ram_gb: The charge.

    Returns:
        The declaration as the registry writes it.
    """
    return {"heap_mb": heap_mb, "ram_gb": ram_gb, "measurement": "m"}


def _runner(ram_gb: float) -> JSONObject:
    """A runner declaration of a charge.

    Args:
        ram_gb: The charge.

    Returns:
        The declaration as the registry writes it.
    """
    return {"ram_gb": ram_gb, "measurement": "m"}


def _step(checker_gb: float, runner_gb: float) -> MutationStep:
    """A decoded step of a checker charge and a runner charge.

    Args:
        checker_gb: The checker's charge; its cap is 1 MB, which no rule here reads.
        runner_gb: The runner's charge.

    Returns:
        The step.
    """
    return MutationStep(
        checker=MutationChecker(heap_mb=1, ram_gb=checker_gb, measurement="m"),
        runner=MutationRunner(ram_gb=runner_gb, measurement="m"),
    )


def _project(**fields: JSONValue) -> JSONObject:
    """One project row, packages/db's worker and expected time, with the given fields over it.

    Args:
        **fields: The fields to set or replace.

    Returns:
        The row as the registry writes it.
    """
    row: JSONObject = {
        "worker_ram_gb": 0.5,
        "minimum_workers": 3,
        "expected_minutes": 25,
        "required_tags": [],
        "source": None,
    }
    row.update(fields)
    return row


class TestTheDeclaration:
    def test_it_decodes_encodes_and_is_absent_as_none(self) -> None:
        assert decode_mutation_checker(DECLARED) == CHECKER
        assert encode_mutation_checker(CHECKER) == DECLARED
        assert decode_mutation_checker(None) is None
        assert encode_mutation_checker(None) is None

    @pytest.mark.parametrize(
        ("value", "named"),
        [
            (1.0, "exactly heap_mb, ram_gb and measurement"),
            ({"heap_mb": 700, "ram_gb": 1.0}, "exactly heap_mb, ram_gb and measurement"),
            ({**DECLARED, "runners": 2}, "exactly heap_mb, ram_gb and measurement"),
            ({**DECLARED, "heap_mb": 700.5}, "heap_mb"),
            ({**DECLARED, "heap_mb": 0}, "positive whole number of MB, got 0"),
            ({**DECLARED, "heap_mb": -1}, "positive whole number of MB, got -1"),
            ({**DECLARED, "ram_gb": "1.0"}, "ram_gb"),
            ({**DECLARED, "ram_gb": 0.68}, "ram_gb 0.68 is under its heap_mb 700 MB"),
            # 1.0 GB is 1024 MB, one under a 1025 MB cap.
            ({**DECLARED, "heap_mb": 1025}, "ram_gb 1.0 is under its heap_mb 1025 MB"),
            ({**DECLARED, "measurement": 7}, "measurement"),
            ({**DECLARED, "measurement": "  "}, "must name the run that measured heap_mb"),
        ],
    )
    def test_a_misspelt_declaration_is_refused(self, value: JSONValue, named: str) -> None:
        with pytest.raises(JSONTypeError, match=named):
            decode_mutation_checker(value)

    def test_a_charge_equal_to_its_cap_and_a_cap_of_one_mb_are_accepted(self) -> None:
        # 1024 MB is 1.0 GB; 1 MB is the least whole cap.
        assert decode_mutation_checker(_checker(1024, 1.0)) == MutationChecker(
            heap_mb=1024, ram_gb=1.0, measurement="m"
        )
        assert decode_mutation_checker(_checker(1, 0.001)) == MutationChecker(
            heap_mb=1, ram_gb=0.001, measurement="m"
        )


class TestTheStep:
    def test_it_decodes_and_encodes_both_halves_and_is_absent_as_none(self) -> None:
        step = MutationStep(checker=CHECKER, runner=RUNNER)
        assert decode_mutation_step(DECLARED, RUNNER_DECLARED) == step
        assert encode_mutation_step(step) == {
            "mutation_checker": DECLARED,
            "mutation_runner": RUNNER_DECLARED,
        }
        assert decode_mutation_step(None, None) is None
        assert encode_mutation_step(None) == {"mutation_checker": None, "mutation_runner": None}

    @pytest.mark.parametrize(
        ("checker", "runner", "missing"),
        [(DECLARED, None, "mutation_runner"), (None, RUNNER_DECLARED, "mutation_checker")],
    )
    def test_one_half_without_the_other_is_refused_by_name(
        self, checker: JSONValue, runner: JSONValue, missing: str
    ) -> None:
        with pytest.raises(JSONTypeError, match=f"project.{missing} is absent beside"):
            decode_mutation_step(checker, runner)

    def test_the_floor_is_one_checker_beside_stryker_and_one_runner(self) -> None:
        # Checking: 0.5 + 1.0 + 0.5 = 2.0; testing: 0.5 + 2 x 0.5 = 1.5.
        assert mutation_floor_gb(_step(1.0, 0.5), worker_ram_gb=0.5) == 2.0
        # Checking: 0.4 + 1.7 + 0.4 = 2.5; testing: 0.4 + 2 x 0.4 = 1.2.
        assert mutation_floor_gb(_step(1.7, 0.4), worker_ram_gb=0.4) == 2.5

    def test_a_checker_lighter_than_a_runner_floors_at_the_two_runners_after_it(self) -> None:
        # Checking holds 0.5 + 0.3 + 0.5 = 1.3; the two runners after it, beside
        # StrykerJS, hold 0.5 + 2 x 0.5 = 1.5, the larger.
        assert mutation_floor_gb(_step(0.3, 0.5), worker_ram_gb=0.5) == 1.5

    def test_a_runner_is_charged_its_own_declaration_not_a_worker(self) -> None:
        # centipede's browser runner: checking holds 1.5 + 0.87 + 4.5 = 6.87;
        # the two runners after it hold 1.5 + 2 x 4.5 = 10.5, the larger. Charged
        # one 1.5 GB worker each, the runners would have floored at 4.5.
        assert mutation_floor_gb(_step(0.87, 4.5), worker_ram_gb=1.5) == 10.5
        # A runner lighter than a worker: checking holds 0.5 + 1.0 + 0.25 = 1.75,
        # testing 0.5 + 2 x 0.25 = 1.0.
        assert mutation_floor_gb(_step(1.0, 0.25), worker_ram_gb=0.5) == 1.75

    def test_the_project_row_round_trips_with_and_without_a_step(self) -> None:
        declared = decode_project_config(
            _project(mutation_checker=DECLARED, mutation_runner=RUNNER_DECLARED)
        )
        assert declared["mutation"] == MutationStep(checker=CHECKER, runner=RUNNER)
        encoded = encode_project_config(declared)
        assert encoded["mutation_checker"] == DECLARED
        assert encoded["mutation_runner"] == RUNNER_DECLARED
        assert decode_project_config(encoded) == declared
        bare = decode_project_config(_project())
        assert bare["mutation"] is None
        assert encode_project_config(bare)["mutation_checker"] is None
        assert encode_project_config(bare)["mutation_runner"] is None

    def test_a_row_with_a_checker_and_no_runner_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="project.mutation_runner is absent beside"):
            decode_project_config(_project(mutation_checker=DECLARED))

    def test_minimum_workers_is_not_held_against_the_floor(self) -> None:
        # 3 x 0.5 = 1.5 under the 2.0 floor: admission books the floor as
        # memory instead, so the row decodes as written.
        row = decode_project_config(
            _project(mutation_checker=DECLARED, mutation_runner=RUNNER_DECLARED)
        )
        assert row["minimum_workers"] == 3


class TestTheBooking:
    @pytest.mark.parametrize(
        ("workers", "booked"),
        [
            # 1.5 GB of workers under the 2.0 floor: the floor.
            (3, 2.0),
            # Exactly the floor either way.
            (4, 2.0),
            # 3.5 GB of workers over the floor: the workers.
            (7, 3.5),
        ],
    )
    def test_a_project_with_a_step_is_booked_at_least_its_floor(
        self, workers: int, booked: float
    ) -> None:
        project = decode_project_config(
            _project(mutation_checker=DECLARED, mutation_runner=RUNNER_DECLARED)
        )
        assert run_ram_gb(project, workers) == booked

    @pytest.mark.parametrize(("workers", "booked"), [(1, 0.5), (3, 1.5), (7, 3.5)])
    def test_a_project_without_one_is_booked_its_workers(self, workers: int, booked: float) -> None:
        project = decode_project_config(_project())
        assert run_ram_gb(project, workers) == booked

    def test_the_booking_is_the_larger_of_the_workers_and_the_floor_over_a_grid(self) -> None:
        # The reference: each phase of the smallest run summed by hand, the
        # larger taken, then compared with the workers by hand.
        for worker_ram_gb in (0.25, 0.3, 0.5, 0.75, 1.5):
            for ram_gb in (0.65, 1.05, 2.0):
                for runner_gb in (0.25, 0.5, 4.5):
                    row = _project(
                        worker_ram_gb=worker_ram_gb,
                        mutation_checker=_checker(int(ram_gb * 1024) - 200, ram_gb),
                        mutation_runner=_runner(runner_gb),
                    )
                    project = decode_project_config(row)
                    # Summed own process, first runner, then the checker or
                    # the second runner, in the order each phase starts them.
                    checking = worker_ram_gb + runner_gb + ram_gb
                    testing = worker_ram_gb + runner_gb + runner_gb
                    floor = checking if checking > testing else testing
                    for workers in range(1, 17):
                        workers_gb = workers * worker_ram_gb
                        expected = floor if floor > workers_gb else workers_gb
                        assert run_ram_gb(project, workers) == expected
