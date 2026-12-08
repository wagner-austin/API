"""Contracts for the bounded FIFO-1 live-run lane on loki (MCPs mig 1130).

Twins MCPs migration 1130 and ``packages/db/src/types/fleet-dispatch-live-run.ts``
so the fleet runner decodes ``liveRunRequest`` strictly and reads ``loki``'s
managed desktop configuration from ``registry/machines/loki.json``.
"""

from __future__ import annotations

import re
from typing import Final

from platform_core.json_utils import JSONObject, JSONTypeError, JSONValue, require_str
from typing_extensions import TypedDict

from fleet.contracts.queue_answer import (
    malformed,
    require_count,
    require_optional_count,
    require_optional_str,
)
from fleet.contracts.queue_answer import (
    require_str as require_answer_str,
)

#: Managed desktop container on loki (MCPs mig 1130 CHECK twin).
LIVE_RUN_DESKTOP: Final[str] = "osrs-manual-desktop-1"

#: Allowed watched-run recording modes (MCPs mig 1130 twin).
LIVE_RUN_RECORD_MODES: Final[frozenset[str]] = frozenset({"controller", "both", "login"})

#: Bounds matching MCPs mig 1130 1:1.
LIVE_RUN_STAND_MIN_SECONDS: Final[int] = 1
LIVE_RUN_STAND_MAX_SECONDS: Final[int] = 1800
LIVE_RUN_WORLD_MIN: Final[int] = 301
LIVE_RUN_WORLD_MAX: Final[int] = 600
LIVE_RUN_RUNS_MIN: Final[int] = 1
LIVE_RUN_RUNS_MAX: Final[int] = 10
LIVE_RUN_PROFILE_MAX_ENTRIES: Final[int] = 16
LIVE_RUN_PROFILE_ENTRY_MAX_CHARS: Final[int] = 128

#: Safe grammars mirroring MCPs mig 1130 1:1 (zero shell metacharacters).
LIVE_RUN_FILE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\A[a-z0-9][a-z0-9-]{0,63}\Z")
LIVE_RUN_CHARACTER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,31}\Z"
)
LIVE_RUN_OBJECTIVE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\A[A-Z][A-Z0-9_]{0,63}\Z")
LIVE_RUN_PROFILE_ENTRY_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\A[A-Za-z0-9._-]+=[A-Za-z0-9._:,@-]+\Z"
)
_ABSOLUTE_PATH_PATTERN: Final[re.Pattern[str]] = re.compile(r"\A/[A-Za-z0-9._/-]+\Z")
_SAFE_IDENT_PATTERN: Final[re.Pattern[str]] = re.compile(r"\A[a-z0-9][a-z0-9._:-]{0,63}\Z")


class LiveRunDesktopConfig(TypedDict):
    """Managed OSRS desktop configuration declared on a node's machine file.

    Attributes:
        container: Docker container name (e.g. ``osrs-manual-desktop-1``).
        host_home: Absolute path of the desktop home on the run host.
        desktop_home: Absolute path of that same home inside the container.
        tree_dir: Absolute host path under ``host_home`` where the runner
            stages the requested ``osrs-lab`` commit.
        desktop_user: Non-root user inside the container running RuneLite.
        pulse_server: ``PULSE_SERVER`` address forwarded into ``docker exec``.
    """

    container: str
    host_home: str
    desktop_home: str
    tree_dir: str
    desktop_user: str
    pulse_server: str


class LiveRunRequest(TypedDict):
    """One validated bounded live-run job payload from ``fleet-mcp``.

    Attributes:
        desktop: Managed desktop container name.
        run_file: Optional ``quick-run/run-files/<name>.mk`` stem.
        character: Optional saved character name override.
        objective: Optional watched-run objective override.
        stand_seconds: Bounded run duration in seconds (1..1800).
        record: Optional recording mode (``controller``, ``both``, ``login``).
        profile: Validated ``key=value`` RuneLite profile overrides.
        world: Optional OSRS world number (301..600).
        runs: Optional objective run count (1..10).
    """

    desktop: str
    run_file: str | None
    character: str | None
    objective: str | None
    stand_seconds: int
    record: str | None
    profile: tuple[str, ...]
    world: int | None
    runs: int | None


def _require_abs_path(obj: JSONObject, key: str) -> str:
    """Validate an absolute shell-safe path in ``live_run_desktop``.

    Args:
        obj: Decoded ``live_run_desktop`` JSON object.
        key: Field name.

    Returns:
        Validated absolute path.

    Raises:
        JSONTypeError: When missing, not a string, or outside safe path chars.
    """
    value = require_str(obj, key)
    if _ABSOLUTE_PATH_PATTERN.fullmatch(value) is None:
        raise JSONTypeError(
            f"live_run_desktop.{key} must be a shell-safe absolute path, got {value!r}"
        )
    return value


def _require_ident(obj: JSONObject, key: str) -> str:
    """Validate a safe identifier in ``live_run_desktop``.

    Args:
        obj: Decoded ``live_run_desktop`` JSON object.
        key: Field name.

    Returns:
        Validated identifier string.

    Raises:
        JSONTypeError: When missing or outside safe identifier characters.
    """
    value = require_str(obj, key)
    if _SAFE_IDENT_PATTERN.fullmatch(value) is None:
        raise JSONTypeError(f"live_run_desktop.{key} must be a safe identifier, got {value!r}")
    return value


def decode_live_run_desktop(value: JSONValue) -> LiveRunDesktopConfig | None:
    """Decode an optional ``dispatch.live_run_desktop`` machine declaration.

    Args:
        value: Raw JSON value (None or JSON object).

    Returns:
        Validated :class:`LiveRunDesktopConfig`, or None when null.

    Raises:
        JSONTypeError: When not null/object, missing a field, invalid path, or
            ``tree_dir`` is not nested inside ``host_home``.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise JSONTypeError(
            f"live_run_desktop must be null or a JSON object, got {type(value).__name__}"
        )
    host_home = _require_abs_path(value, "host_home")
    desktop_home = _require_abs_path(value, "desktop_home")
    tree_dir = _require_abs_path(value, "tree_dir")
    if not tree_dir.startswith(host_home.rstrip("/") + "/"):
        raise JSONTypeError(
            f"live_run_desktop.tree_dir {tree_dir!r} must live inside host_home {host_home!r}"
        )
    pulse = require_str(value, "pulse_server")
    if re.fullmatch(r"unix:/[A-Za-z0-9._/-]+", pulse) is None:
        raise JSONTypeError(
            f"live_run_desktop.pulse_server must be a unix:/... socket path, got {pulse!r}"
        )
    return LiveRunDesktopConfig(
        container=_require_ident(value, "container"),
        host_home=host_home,
        desktop_home=desktop_home,
        tree_dir=tree_dir,
        desktop_user=_require_ident(value, "desktop_user"),
        pulse_server=pulse,
    )


def encode_live_run_desktop(desktop: LiveRunDesktopConfig) -> JSONObject:
    """Encode a :class:`LiveRunDesktopConfig` for machine-file JSON.

    Args:
        desktop: Validated desktop declaration.

    Returns:
        JSON-serialisable object carrying every field.
    """
    return {
        "container": desktop["container"],
        "host_home": desktop["host_home"],
        "desktop_home": desktop["desktop_home"],
        "tree_dir": desktop["tree_dir"],
        "desktop_user": desktop["desktop_user"],
        "pulse_server": desktop["pulse_server"],
    }


def _check_optional_pattern(
    row: dict[str, JSONValue],
    key: str,
    pattern: re.Pattern[str],
    *,
    answer: str,
) -> str | None:
    """Decode an optional string field and enforce its regex grammar.

    Args:
        row: Decoded ``liveRunRequest`` JSON object.
        key: Wire key name.
        pattern: Required full-match regex.
        answer: Full raw queue answer for error messages.

    Returns:
        Validated string or None.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` on wrong type or bad pattern.
    """
    value = require_optional_str(row, key, answer=answer)
    if value is not None and pattern.fullmatch(value) is None:
        raise malformed(
            f"liveRunRequest.{key} {value!r} does not match {pattern.pattern}", answer=answer
        )
    return value


def _check_optional_bounded(
    row: dict[str, JSONValue],
    key: str,
    *,
    minimum: int,
    maximum: int,
    answer: str,
) -> int | None:
    """Decode an optional bounded integer field from ``liveRunRequest``.

    Args:
        row: Decoded ``liveRunRequest`` JSON object.
        key: Wire key name.
        minimum: Inclusive lower bound.
        maximum: Inclusive upper bound.
        answer: Full raw queue answer for error messages.

    Returns:
        Validated integer or None.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when out of range.
    """
    value = require_optional_count(row, key, least=minimum, answer=answer)
    if value is not None and value > maximum:
        raise malformed(
            f"liveRunRequest.{key} {value} exceeds maximum {maximum}", answer=answer
        )
    return value


def decode_live_run_request(value: JSONValue, *, answer: str) -> LiveRunRequest:
    """Decode and strictly validate ``liveRunRequest`` from a dispatch wire row.

    Args:
        value: Raw ``liveRunRequest`` JSON value.
        answer: Full raw queue answer for error context.

    Returns:
        Validated :class:`LiveRunRequest`.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` on missing/invalid fields.
    """
    if not isinstance(value, dict):
        raise malformed(
            f"a live-run job's liveRunRequest is {type(value).__name__}, not an object",
            answer=answer,
        )
    desktop = require_answer_str(value, "desktop", answer=answer)
    if desktop != LIVE_RUN_DESKTOP:
        raise malformed(
            f"liveRunRequest.desktop {desktop!r} is not {LIVE_RUN_DESKTOP!r}", answer=answer
        )
    run_file = _check_optional_pattern(value, "runFile", LIVE_RUN_FILE_PATTERN, answer=answer)
    character = _check_optional_pattern(
        value, "character", LIVE_RUN_CHARACTER_PATTERN, answer=answer
    )
    if run_file is None and character is None:
        raise malformed(
            "liveRunRequest must specify runFile or character (or both)", answer=answer
        )
    objective = _check_optional_pattern(
        value, "objective", LIVE_RUN_OBJECTIVE_PATTERN, answer=answer
    )
    stand_seconds = require_count(
        value, "standSeconds", least=LIVE_RUN_STAND_MIN_SECONDS, answer=answer
    )
    if stand_seconds > LIVE_RUN_STAND_MAX_SECONDS:
        raise malformed(
            f"liveRunRequest.standSeconds {stand_seconds} exceeds {LIVE_RUN_STAND_MAX_SECONDS}",
            answer=answer,
        )
    record = require_optional_str(value, "record", answer=answer)
    if record is not None and record not in LIVE_RUN_RECORD_MODES:
        raise malformed(
            f"liveRunRequest.record {record!r} is not one of {sorted(LIVE_RUN_RECORD_MODES)}",
            answer=answer,
        )
    raw_profile = value.get("profile")
    if not isinstance(raw_profile, list) or len(raw_profile) > LIVE_RUN_PROFILE_MAX_ENTRIES:
        raise malformed(
            f"liveRunRequest.profile must be an array of at most {LIVE_RUN_PROFILE_MAX_ENTRIES} "
            "entries",
            answer=answer,
        )
    profile: list[str] = []
    for index, entry in enumerate(raw_profile):
        if (
            not isinstance(entry, str)
            or len(entry) > LIVE_RUN_PROFILE_ENTRY_MAX_CHARS
            or LIVE_RUN_PROFILE_ENTRY_PATTERN.fullmatch(entry) is None
        ):
            raise malformed(
                f"liveRunRequest.profile[{index}] {entry!r} is outside the safe profile grammar",
                answer=answer,
            )
        profile.append(entry)
    world = _check_optional_bounded(
        value, "world", minimum=LIVE_RUN_WORLD_MIN, maximum=LIVE_RUN_WORLD_MAX, answer=answer
    )
    runs = _check_optional_bounded(
        value, "runs", minimum=LIVE_RUN_RUNS_MIN, maximum=LIVE_RUN_RUNS_MAX, answer=answer
    )
    return LiveRunRequest(
        desktop=desktop,
        run_file=run_file,
        character=character,
        objective=objective,
        stand_seconds=stand_seconds,
        record=record,
        profile=tuple(profile),
        world=world,
        runs=runs,
    )


__all__ = [
    "LIVE_RUN_CHARACTER_PATTERN",
    "LIVE_RUN_DESKTOP",
    "LIVE_RUN_FILE_PATTERN",
    "LIVE_RUN_OBJECTIVE_PATTERN",
    "LIVE_RUN_PROFILE_ENTRY_MAX_CHARS",
    "LIVE_RUN_PROFILE_ENTRY_PATTERN",
    "LIVE_RUN_PROFILE_MAX_ENTRIES",
    "LIVE_RUN_RECORD_MODES",
    "LIVE_RUN_RUNS_MAX",
    "LIVE_RUN_RUNS_MIN",
    "LIVE_RUN_STAND_MAX_SECONDS",
    "LIVE_RUN_STAND_MIN_SECONDS",
    "LIVE_RUN_WORLD_MAX",
    "LIVE_RUN_WORLD_MIN",
    "LiveRunDesktopConfig",
    "LiveRunRequest",
    "decode_live_run_desktop",
    "decode_live_run_request",
    "encode_live_run_desktop",
]
