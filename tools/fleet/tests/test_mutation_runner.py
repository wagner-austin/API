"""A project's mutation test runner memory, declared in the registry (board task 0d315e08)."""

from __future__ import annotations

import pytest
from platform_core.json_utils import JSONObject, JSONTypeError, JSONValue

from fleet.contracts.mutation_runner import (
    MutationRunner,
    decode_mutation_runner,
    encode_mutation_runner,
)

#: A declaration as the registry writes it.
DECLARED: JSONObject = {"ram_gb": 4.5, "measurement": "sedona OOM dump, 4.46 GB"}

#: Its decoded form.
RUNNER = MutationRunner(ram_gb=4.5, measurement="sedona OOM dump, 4.46 GB")


def test_it_decodes_encodes_and_is_absent_as_none() -> None:
    assert decode_mutation_runner(DECLARED) == RUNNER
    assert encode_mutation_runner(RUNNER) == DECLARED
    assert decode_mutation_runner(None) is None
    assert encode_mutation_runner(None) is None


def test_the_least_positive_charge_is_accepted() -> None:
    assert decode_mutation_runner({"ram_gb": 0.001, "measurement": "m"}) == MutationRunner(
        ram_gb=0.001, measurement="m"
    )


@pytest.mark.parametrize(
    ("value", "named"),
    [
        (4.5, "exactly ram_gb and measurement"),
        ({"ram_gb": 4.5}, "exactly ram_gb and measurement"),
        ({**DECLARED, "reuse": 10}, "exactly ram_gb and measurement"),
        ({**DECLARED, "ram_gb": "4.5"}, "ram_gb"),
        ({**DECLARED, "ram_gb": 0.0}, "must be above zero, got 0.0"),
        ({**DECLARED, "ram_gb": -1.0}, "must be above zero, got -1.0"),
        ({**DECLARED, "measurement": 7}, "measurement"),
        ({**DECLARED, "measurement": "  "}, "must name the run that measured ram_gb"),
    ],
)
def test_a_misspelt_declaration_is_refused(value: JSONValue, named: str) -> None:
    with pytest.raises(JSONTypeError, match=named):
        decode_mutation_runner(value)
