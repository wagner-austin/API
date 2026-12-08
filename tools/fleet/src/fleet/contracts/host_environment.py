"""Host environment identity facts carried on runner ticks and check results.

MCPs board task 97d8a313 (part 2 of bacbfbc6, paired with MCPs mig 1127 /
751bf8cb): a host-reading check's verdict depends on both the commit's inputs
and the node environment it ran under (``system-generation`` and
``docker-engine``). Each fact is a canonical key-value pair validated at this
single contract boundary so ticks, run records and check results share one
grammar with MCPs' ``corvis-db`` (``fleet-host-environment.ts``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Final

from platform_core.json_utils import JSONObject, JSONTypeError, JSONValue

#: Fact name for the node's active NixOS system generation (or OS kernel fallback).
SYSTEM_GENERATION_FACT: Final = "system-generation"

#: Fact name for the node's Docker engine server version.
DOCKER_ENGINE_FACT: Final = "docker-engine"

#: Every host fact the runner knows how to read on a Linux fleet node.
KNOWN_HOST_FACTS: Final[frozenset[str]] = frozenset({SYSTEM_GENERATION_FACT, DOCKER_ENGINE_FACT})

#: Default facts recorded when a manifest declares ``readsHost`` without an explicit list.
DEFAULT_HOST_FACTS: Final[tuple[str, ...]] = (DOCKER_ENGINE_FACT, SYSTEM_GENERATION_FACT)

#: Key grammar matching MCPs ``HOST_FACT_KEY_PATTERN``.
HOST_FACT_KEY_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9-]{0,63}$")

#: Value grammar matching MCPs ``HOST_FACT_VALUE_PATTERN``: non-blank single line.
HOST_FACT_VALUE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[^\n\r]*[^ \n\r][^\n\r]*$")

#: Maximum characters in a single host fact value.
HOST_FACT_VALUE_MAX_CHARS: Final = 512

#: Maximum facts carried in one environment reading.
HOST_ENVIRONMENT_MAX_FACTS: Final = 32


def encode_host_environment(env: Mapping[str, str] | None) -> JSONObject | None:
    """Encode a host environment map for the wire, sorted by fact name.

    Args:
        env: Mapping of fact name to value, or None when absent.

    Returns:
        JSON object with sorted keys, or None when ``env`` is None.
    """
    if env is None:
        return None
    return {key: env[key] for key in sorted(env)}


def decode_host_environment(
    value: JSONValue, *, field: str = "hostEnvironment"
) -> dict[str, str] | None:
    """Decode and validate a host environment map from JSON.

    Args:
        value: Raw JSON value (object or None).
        field: Field name for error messages.

    Returns:
        Key-sorted mapping of fact names to values, or None when ``value`` is None.

    Raises:
        JSONTypeError: When ``value`` is not a non-empty object within bounds or
            carries an invalid key or value.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise JSONTypeError(f"{field} must be a JSON object or null, got {type(value).__name__}")
    keys = sorted(value)
    if not keys or len(keys) > HOST_ENVIRONMENT_MAX_FACTS:
        raise JSONTypeError(
            f"{field} must carry 1 to {HOST_ENVIRONMENT_MAX_FACTS} host fact(s), got {len(keys)}"
        )
    decoded: dict[str, str] = {}
    for key in keys:
        if HOST_FACT_KEY_PATTERN.fullmatch(key) is None:
            raise JSONTypeError(
                f"{field} key {key!r} must match {HOST_FACT_KEY_PATTERN.pattern!r}"
            )
        raw_val = value[key]
        if not isinstance(raw_val, str):
            raise JSONTypeError(f"{field}.{key} must be a string, got {type(raw_val).__name__}")
        if (
            len(raw_val) > HOST_FACT_VALUE_MAX_CHARS
            or HOST_FACT_VALUE_PATTERN.fullmatch(raw_val) is None
        ):
            raise JSONTypeError(
                f"{field}.{key} must be a non-blank single line of at most "
                f"{HOST_FACT_VALUE_MAX_CHARS} characters"
            )
        decoded[key] = raw_val
    return decoded


def require_declared_host_facts(
    recorded: Mapping[str, str] | None,
    declared: Sequence[str],
    *,
    context: str,
) -> dict[str, str]:
    """Verify every declared host fact was recorded and return the declared subset.

    Args:
        recorded: Host environment facts recorded on the node, or None.
        declared: Host fact names declared by the project's manifest.
        context: Project or run identifier for error messages.

    Returns:
        Sorted mapping containing each declared fact and its recorded value.

    Raises:
        ValueError: ``MISSING_HOST_FACT`` when any declared fact is absent from
            ``recorded`` or ``declared`` is empty.
    """
    if not declared:
        raise ValueError(f"MISSING_HOST_FACT: {context} declared no host facts")
    present = {} if recorded is None else recorded
    missing = sorted(fact for fact in set(declared) if fact not in present)
    if missing:
        raise ValueError(
            f"MISSING_HOST_FACT: {context} did not record declared host fact(s): "
            f"{', '.join(missing)}"
        )
    return {fact: present[fact] for fact in sorted(set(declared))}


__all__ = [
    "DEFAULT_HOST_FACTS",
    "DOCKER_ENGINE_FACT",
    "HOST_ENVIRONMENT_MAX_FACTS",
    "HOST_FACT_KEY_PATTERN",
    "HOST_FACT_VALUE_MAX_CHARS",
    "HOST_FACT_VALUE_PATTERN",
    "KNOWN_HOST_FACTS",
    "SYSTEM_GENERATION_FACT",
    "decode_host_environment",
    "encode_host_environment",
    "require_declared_host_facts",
]
