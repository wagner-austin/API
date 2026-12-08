"""Diagnostic quick-probe contract: target/filter validation and make rendering.

Board task fbda6232. Leaf contract module with zero imports from ``fleet.core``.
Twins MCPs migration 1126's ``probe_target`` and ``test_filter`` grammars so the
fleet runner validates every probe job before staging and renders
``make <probe_target> TESTS=<shlex.quote(test_filter)>`` through one helper
across plain Linux, loopback-only, and isolated-docker builds.
"""

from __future__ import annotations

import re
import shlex
from typing import Final

from platform_core.json_utils import JSONTypeError, JSONValue

#: Registry-declared make target grammar (MCPs mig 1126 CHECK twin).
PROBE_TARGET_PATTERN: Final[re.Pattern[str]] = re.compile(r"\A[a-z][a-z0-9-]*\Z")

#: Maximum length of ``test_filter`` (MCPs mig 1126 CHECK twin).
TEST_FILTER_MAX_CHARS: Final[int] = 512

#: Safe targeted test filter grammar (MCPs mig 1126 CHECK twin).
TEST_FILTER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\A[A-Za-z0-9][A-Za-z0-9._/-]*(::[A-Za-z0-9_][A-Za-z0-9._-]*)*"
    r"(,[A-Za-z0-9][A-Za-z0-9._/-]*(::[A-Za-z0-9_][A-Za-z0-9._-]*)*){0,15}\Z"
)

#: Make variable carrying the validated targeted filter into ``make <probe_target>``.
PROBE_TESTS_VARIABLE: Final = "TESTS"

#: Refusal code when a probe job names a project with no declared ``probe_target``.
PROBE_TARGET_UNDECLARED_CODE: Final = "PROBE_TARGET_UNDECLARED"

#: Refusal code when a probe job carries no valid ``test_filter``.
PROBE_FILTER_INVALID_CODE: Final = "PROBE_FILTER_INVALID"


def decode_probe_target(value: JSONValue) -> str | None:
    """Decode optional ``project.probe_target`` from a project JSON file.

    Args:
        value: Raw JSON value, or None when absent.

    Returns:
        Validated lowercase hyphenated make target name, or None.

    Raises:
        JSONTypeError: When non-null and not a string matching
            :data:`PROBE_TARGET_PATTERN`.
    """
    if value is None:
        return None
    if not isinstance(value, str) or PROBE_TARGET_PATTERN.fullmatch(value) is None:
        raise JSONTypeError(
            f"project.probe_target must be a lowercase hyphenated make target name "
            f"(matching {PROBE_TARGET_PATTERN.pattern}) or null/absent, got {value!r}"
        )
    return value


def is_valid_test_filter(value: str) -> bool:
    """Return True iff ``value`` satisfies MCPs mig 1126's full test_filter invariant.

    Args:
        value: Candidate test filter string.

    Returns:
        True iff <= 512 chars, matches :data:`TEST_FILTER_PATTERN`, and contains
        neither ``..`` nor ``//``.
    """
    return (
        len(value) <= TEST_FILTER_MAX_CHARS
        and TEST_FILTER_PATTERN.fullmatch(value) is not None
        and ".." not in value
        and "//" not in value
    )


def make_invocation(make_target: str, test_filter: str | None) -> str:
    """Render the make invocation for a check or diagnostic probe recipe.

    Args:
        make_target: Validated make target name (e.g. ``check`` or ``probe``).
        test_filter: Validated targeted test filter for a probe, else None.

    Returns:
        ``make <target>`` when ``test_filter`` is None, else
        ``make <target> TESTS=<shlex.quote(test_filter)>``.

    Raises:
        ValueError: When ``make_target`` or ``test_filter`` is outside its grammar.
    """
    if PROBE_TARGET_PATTERN.fullmatch(make_target) is None:
        raise ValueError(f"make_target {make_target!r} is outside {PROBE_TARGET_PATTERN.pattern}")
    if test_filter is None:
        return f"make {make_target}"
    if not is_valid_test_filter(test_filter):
        raise ValueError(f"test_filter {test_filter!r} is outside the safe probe grammar")
    return f"make {make_target} {PROBE_TESTS_VARIABLE}={shlex.quote(test_filter)}"


def probe_refusal(
    *, project: str, probe_target: str | None, test_filter: str | None
) -> str | None:
    """Validate a claimed probe job against its project's registry declaration.

    Args:
        project: Registry project key.
        probe_target: The project's declared ``probe_target``, or None.
        test_filter: The job's ``test_filter``, or None.

    Returns:
        A ``CODE: message`` refusal line when the probe cannot run, else None.
    """
    if probe_target is None:
        return (
            f"{PROBE_TARGET_UNDECLARED_CODE}: registry/projects/{project}.json declares no "
            "probe_target; declare one before submitting diagnostic probes"
        )
    if test_filter is None or not is_valid_test_filter(test_filter):
        return (
            f"{PROBE_FILTER_INVALID_CODE}: probe job for {project} carries invalid "
            f"test_filter {test_filter!r}"
        )
    return None


__all__ = [
    "PROBE_FILTER_INVALID_CODE",
    "PROBE_TARGET_PATTERN",
    "PROBE_TARGET_UNDECLARED_CODE",
    "PROBE_TESTS_VARIABLE",
    "TEST_FILTER_MAX_CHARS",
    "TEST_FILTER_PATTERN",
    "decode_probe_target",
    "is_valid_test_filter",
    "make_invocation",
    "probe_refusal",
]
