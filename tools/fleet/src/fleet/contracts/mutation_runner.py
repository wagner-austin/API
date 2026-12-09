"""The memory a project's mutation step charges each StrykerJS test runner, as declared.

Board task 0d315e08. A project's mutation step (MCPs
``mcp-shared/src/mutation``) runs StrykerJS, which starts ``floor(c/2)``
test runners beside its checkers and then ``c`` runners once checking ends.
A runner is a vitest host with its own pool, and what it holds is the
project's to measure: for a Node package it is a host and one fork, measured
on ziggurat on 2026-11-26 over packages/wiki-check at 0.26 to 0.32 GB, under
the 0.5 GB test worker each package declares; for a project whose tests run
in a browser it is that plus a whole headless Chromium.

Fleet job e11cc868 (centipede at 372237e on sedona, 15.3 GB) was booked
10.5 GB for 7 workers of 1.5 GB, and the step, charging each runner one test
worker, asked StrykerJS for a concurrency of 6. Eighteen minutes into the
mutants the kernel killed a Chromium renderer: the unit had peaked at 11.8
GB of memory and 6.7 GB of swap, and its task dump held six runners of six
Chromium processes each, the largest renderer at 4.01 GB. A test worker of
the ordinary check is not a mutation runner, so each is declared on its own.

The declaration is required beside a ``mutation_checker``: a project whose
check runs the step says what each of its runners costs, and no default
stands in for a measurement it did not make.
"""

from __future__ import annotations

from typing import ReadOnly

from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    require_float,
    require_str,
)
from typing_extensions import TypedDict

#: The fields a declaration carries, exactly.
MUTATION_RUNNER_FIELDS: frozenset[str] = frozenset({"ram_gb", "measurement"})


class MutationRunner(TypedDict):
    """What one StrykerJS test runner of a project's mutation step is charged.

    Attributes:
        ram_gb: The memory one runner holds at its peak, in GB: its vitest
            host and pool and, for browser tests, its Chromium.
        measurement: The run that measured it, so the number a reader meets
            in the registry carries where it came from.
    """

    ram_gb: ReadOnly[float]
    measurement: ReadOnly[str]


def decode_mutation_runner(value: JSONValue) -> MutationRunner | None:
    """Decode a project's optional ``mutation_runner``.

    Args:
        value: The key's value, or None when the key is absent.

    Returns:
        The runner, or None for a project that declares none.

    Raises:
        JSONTypeError: When the value is not an object of exactly ``ram_gb``
            and ``measurement``, ``ram_gb`` is not above zero, or the
            measurement is empty.
    """
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != MUTATION_RUNNER_FIELDS:
        raise JSONTypeError(
            "project.mutation_runner must be an object of exactly ram_gb and measurement, "
            f"got {value!r}"
        )
    ram_gb = require_float(value, "ram_gb")
    if ram_gb <= 0:
        raise JSONTypeError(
            f"project.mutation_runner.ram_gb must be above zero, got {ram_gb}; a runner charged "
            "nothing would let the step start runners without end"
        )
    measurement = require_str(value, "measurement")
    if not measurement.strip():
        raise JSONTypeError(
            "project.mutation_runner.measurement must name the run that measured ram_gb, "
            "got empty text"
        )
    return MutationRunner(ram_gb=ram_gb, measurement=measurement)


def encode_mutation_runner(runner: MutationRunner | None) -> JSONObject | None:
    """Encode a project's ``mutation_runner``.

    Args:
        runner: The runner, or None.

    Returns:
        Its JSON object, or None for a project that declares none.
    """
    if runner is None:
        return None
    return {"ram_gb": runner["ram_gb"], "measurement": runner["measurement"]}


__all__ = [
    "MUTATION_RUNNER_FIELDS",
    "MutationRunner",
    "decode_mutation_runner",
    "encode_mutation_runner",
]
