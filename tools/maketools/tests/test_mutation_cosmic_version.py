"""The step refuses a cosmic-ray that mutates dotted exception names wrongly (board task 9edd3631)."""

from __future__ import annotations

import random
import subprocess
import sys

import pytest

from maketools.mutation.context import MutationErrorCode, MutationStepError
from maketools.mutation.cosmic import require_version, version_argv
from maketools.mutation.step import enumerate_sites

from ._mutation_world import PYTHON, World, ok


@pytest.mark.parametrize(
    ("printed", "version"),
    [("8.9.0\n", "8.9.0"), ("8.9.1", "8.9.1"), ("8.10.0", "8.10.0"), ("9.0.0\n", "9.0.0")],
)
def test_a_version_from_8_9_0_on_is_accepted(printed: str, version: str) -> None:
    assert require_version(printed) == version


@pytest.mark.parametrize("printed", ["8.7.0\n", "8.8.99", "7.99.99", "0.0.0"])
def test_a_version_before_8_9_0_is_refused_naming_it_and_the_fix(printed: str) -> None:
    with pytest.raises(MutationStepError) as refused:
        require_version(printed)

    assert refused.value.code is MutationErrorCode.COSMIC_RAY_TOO_OLD
    assert refused.value.detail == (
        f"the package runs cosmic-ray {printed.strip()}, before 8.9.0, whose ExceptionReplacer "
        "mutates a dotted exception name wrongly; move its pin to 8.9.0 with poetry add"
    )


@pytest.mark.parametrize("printed", ["", "8.9", "8.9.0rc1", "v8.9.0", "8.9.0 8.7.0"])
def test_a_reading_that_is_not_a_release_version_is_refused(printed: str) -> None:
    with pytest.raises(MutationStepError) as refused:
        require_version(printed)

    assert refused.value.code is MutationErrorCode.COSMIC_RAY_FAILED


def _at_least_8_9_0(major: int, minor: int, patch: int) -> bool:
    """The oracle: number by number, the way a release reads."""
    if major != 8:
        return major > 8
    if minor != 9:
        return minor > 9
    return patch >= 0


def test_every_generated_version_is_accepted_exactly_when_it_is_8_9_0_or_later() -> None:
    rng = random.Random(9)
    verdicts: list[tuple[str, bool, bool]] = []
    for _ in range(400):
        major, minor, patch = (rng.randrange(0, 12) for _ in range(3))
        printed = f"{major}.{minor}.{patch}"
        try:
            accepted = require_version(printed) == printed
        except MutationStepError as refused:
            assert refused.code is MutationErrorCode.COSMIC_RAY_TOO_OLD
            accepted = False
        verdicts.append((printed, accepted, _at_least_8_9_0(major, minor, patch)))

    assert [row for row in verdicts if row[1] != row[2]] == []
    assert {row[2] for row in verdicts} == {True, False}


def test_the_step_asks_the_package_s_interpreter_before_it_enumerates_a_mutant() -> None:
    world = World(lambda argv: ok(), [])
    world.cosmic_ray_version = "8.7.0"

    with pytest.raises(MutationStepError) as refused:
        enumerate_sites(world.context(), ["src/p/m.py"])

    assert refused.value.code is MutationErrorCode.COSMIC_RAY_TOO_OLD
    assert world.argvs() == [version_argv(PYTHON)]


def test_an_unreadable_version_stops_the_step_before_init() -> None:
    world = World(lambda argv: ok(), [])
    world.cosmic_ray_version = ""

    with pytest.raises(MutationStepError) as refused:
        enumerate_sites(world.context(), ["src/p/m.py"])

    assert refused.value.code is MutationErrorCode.COSMIC_RAY_FAILED
    assert world.argvs() == [version_argv(PYTHON)]


def test_the_real_interpreter_prints_the_cosmic_ray_this_package_locks() -> None:
    printed = subprocess.run(
        version_argv(sys.executable), check=True, capture_output=True, text=True, timeout=60
    ).stdout

    assert require_version(printed) == "8.9.0"


def test_a_real_interpreter_without_cosmic_ray_fails_the_command() -> None:
    ended = subprocess.run(
        [sys.executable, "-I", "-S", *version_argv(sys.executable)[1:]],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert ended.returncode == 1
    assert (
        ended.stderr.splitlines()[-1]
        == "importlib.metadata.PackageNotFoundError: No package metadata was found for cosmic-ray"
    )
