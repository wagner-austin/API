"""Linux node host environment probe and per-run manifest fact recorder.

MCPs board task 97d8a313 (part 2 of bacbfbc6):
- Every capacity probe runs :data:`HOST_ENV_PROBE_PART`, printing the node's
  current ``system-generation`` and (when Docker is available) ``docker-engine``
  so each runner tick reports the node's live environment identity to the queue.
- Every run launch for a project whose staged manifest declares ``readsHost``
  records the declared host facts beside the run in ``host-environment.json``
  (:func:`sh_record_host_environment`), and ``log_tail_script`` emits them on a
  ``FLEET_HOST_ENV: {...}`` line (:func:`sh_host_environment_tail_line`) that
  :func:`read_run_host_environment` decodes for ``dispatch_report``.

The roots (``host_env_system_link``, ``host_env_docker_cmd``) sit on their own
lines so tests can override them or run the unaltered script against a live host.
"""

from __future__ import annotations

import pathlib
import re
import shlex
from collections.abc import Mapping
from typing import Final

from platform_core.json_utils import InvalidJsonError, JSONTypeError, load_json_str

from fleet.contracts.host_environment import (
    DEFAULT_HOST_FACTS,
    DOCKER_ENGINE_FACT,
    KNOWN_HOST_FACTS,
    SYSTEM_GENERATION_FACT,
    decode_host_environment,
)
from fleet.core import names

#: Probe field printed for the node's active system generation.
SYSTEM_GENERATION_FIELD: Final = "host_env_system_generation"

#: Probe field printed for the node's Docker engine ServerVersion.
DOCKER_ENGINE_FIELD: Final = "host_env_docker_engine"

#: Where the probe reads the active NixOS system generation; tests may replace it.
SYSTEM_LINK_LINE: Final = "host_env_system_link=/run/current-system\n"

#: Command reading the rootless execdocker (or fallback system) Docker ServerVersion.
DOCKER_CMD_LINE: Final = (
    "host_env_docker_cmd='if id execdocker >/dev/null 2>&1; then "
    'sudo -n -u execdocker docker -H "unix:///run/user/$(id -u execdocker)/docker.sock" '
    'info --format "{{.ServerVersion}}" 2>/dev/null || true; '
    "elif command -v docker >/dev/null 2>&1; then "
    'docker info --format "{{.ServerVersion}}" 2>/dev/null || true; fi\'\n'
)

#: Capacity probe lines emitting the node's current host environment facts.
HOST_ENV_PROBE_PART: Final = (
    SYSTEM_LINK_LINE
    + DOCKER_CMD_LINE
    + 'if [ -e "$host_env_system_link" ]; then\n'
    + '  host_env_gen="$(readlink -f "$host_env_system_link")"\n'
    + "else\n"
    + '  host_env_gen="$(uname -sr)"\n'
    + "fi\n"
    + 'if [ -n "$host_env_gen" ]; then\n'
    + f"  printf '{SYSTEM_GENERATION_FIELD}=%s\\n' \"$host_env_gen\"\n"
    + "fi\n"
    + 'host_env_docker="$(sh -c "$host_env_docker_cmd" | head -n 1 | tr -d \'\\r\')"\n'
    + 'if [ -n "$host_env_docker" ]; then\n'
    + f"  printf '{DOCKER_ENGINE_FIELD}=%s\\n' \"$host_env_docker\"\n"
    + "fi\n"
)

#: File written beside a host-reading run holding its recorded host facts.
HOST_ENV_FILENAME: Final = "host-environment.json"

#: Marker printed by ``log_tail_script`` when ``host-environment.json`` exists.
HOST_ENV_MARKER: Final = "FLEET_HOST_ENV"

#: Regex matching the tail line carrying a run's host environment JSON.
HOST_ENV_LINE: Final[re.Pattern[str]] = re.compile(
    rf"^{HOST_ENV_MARKER}: (\{{.*\}})$", re.MULTILINE
)

#: Mapping from capacity probe field names to canonical host fact names.
_PROBE_FIELD_TO_FACT: Final[dict[str, str]] = {
    SYSTEM_GENERATION_FIELD: SYSTEM_GENERATION_FACT,
    DOCKER_ENGINE_FIELD: DOCKER_ENGINE_FACT,
}


def host_environment_path(target: str) -> str:
    """Where a run's host environment JSON is written beside the run.

    Args:
        target: The run's absolute remote directory.

    Returns:
        ``<target>/host-environment.json``.
    """
    return f"{target}/{HOST_ENV_FILENAME}"


def read_host_environment(
    host: str, fields: Mapping[str, str]
) -> tuple[dict[str, str] | None, str]:
    """Read host environment facts from capacity probe ``fields``.

    Args:
        host: The node, for error messages.
        fields: The probe's parsed key=value pairs.

    Returns:
        ``(facts, "")`` where ``facts`` is a sorted dict or None when no host-env
        field was emitted; or ``(None, reason)`` if an emitted field is malformed.
    """
    raw: dict[str, str] = {}
    for field_name, fact_name in _PROBE_FIELD_TO_FACT.items():
        if field_name in fields:
            raw[fact_name] = fields[field_name]
    if not raw:
        return None, ""
    try:
        decoded = decode_host_environment(dict(raw), field=f"{host} host_environment")
    except JSONTypeError as fault:
        return None, f"{host} reported unreadable host environment: {fault}"
    return decoded, ""


def manifest_declared_host_facts(manifest_path: pathlib.Path) -> tuple[str, ...]:
    """Read the host facts declared by a workspace's ``package.json`` manifest.

    Returns an empty tuple when ``manifest_path`` does not exist or declares no
    ``corvis.readsHost``. When ``corvis.readsHost`` is set without an explicit
    ``corvis.hostFacts`` list, defaults to :data:`DEFAULT_HOST_FACTS`.

    Args:
        manifest_path: Path to the workspace's ``package.json``.

    Returns:
        Sorted tuple of declared host fact names, or empty tuple if not host-reading.

    Raises:
        ValueError: When ``corvis.hostFacts`` is malformed or names an unknown fact.
    """
    if not manifest_path.is_file():
        return ()
    loaded = load_json_str(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return ()
    corvis = loaded.get("corvis")
    if not isinstance(corvis, dict) or not corvis.get("readsHost"):
        return ()
    raw_facts = corvis.get("hostFacts")
    if raw_facts is None:
        return DEFAULT_HOST_FACTS
    if not isinstance(raw_facts, list) or not raw_facts:
        raise ValueError(f"{manifest_path}: corvis.hostFacts must be a non-empty list of strings")
    facts: list[str] = []
    for entry in raw_facts:
        if not isinstance(entry, str) or entry not in KNOWN_HOST_FACTS:
            raise ValueError(
                f"{manifest_path}: unknown host fact {entry!r}; "
                f"expected one of {sorted(KNOWN_HOST_FACTS)}"
            )
        facts.append(entry)
    return tuple(sorted(set(facts)))


def sh_record_host_environment(target: str, project_path: str) -> str:
    """Shell snippet run on the node at launch time to record declared host facts.

    Inspects the staged workspace's ``package.json``; if it declares
    ``corvis.readsHost``, reads every declared fact (defaulting to
    ``system-generation`` and ``docker-engine``) on the node and writes
    ``<target>/host-environment.json``. Exits non-zero with
    ``MISSING_HOST_FACT`` if any declared fact cannot be read on the node.

    Args:
        target: Absolute remote run directory.
        project_path: Repo-relative project directory inside ``<target>/repo``,
            or empty string for repo root.

    Returns:
        POSIX shell snippet.
    """
    recipe_dir = names.recipe_directory(target, project_path)
    manifest = f"{recipe_dir}/package.json"
    out_path = host_environment_path(target)
    helper = (
        "import json, pathlib, sys; "
        "p = pathlib.Path(sys.argv[1]); "
        "d = json.loads(p.read_text('utf-8')) if p.is_file() else {}; "
        "c = d.get('corvis') if isinstance(d, dict) else None; "
        "rh = isinstance(c, dict) and bool(c.get('readsHost')); "
        "explicit = c.get('hostFacts') if rh else None; "
        "mode = 'explicit' if explicit is not None else ('default' if rh else 'none'); "
        "facts = sorted(set(explicit)) if explicit is not None else "
        f"({list(DEFAULT_HOST_FACTS)!r} if rh else []); "
        "print(mode + ' ' + ' '.join(facts) if mode != 'none' else '')"
    )
    writer = (
        "import json, pathlib, sys; "
        "vals = {'system-generation': sys.argv[2], 'docker-engine': sys.argv[3]}; "
        "mode = sys.argv[4]; wanted = sys.argv[5:]; "
        "missing = [k for k in wanted if not vals.get(k)] if mode == 'explicit' "
        "else (['system-generation'] if not vals.get('system-generation') else []); "
        "sys.exit('MISSING_HOST_FACT: ' + ', '.join(missing)) if missing else None; "
        "out = {k: vals[k] for k in sorted(wanted) if vals.get(k)}; "
        "pathlib.Path(sys.argv[1]).write_text("
        "json.dumps(out, separators=(',', ':')) + '\\n', encoding='utf-8')"
    )
    return (
        f"host_env_spec=\"$(python3 -c {shlex.quote(helper)} '{manifest}')\"\n"
        'if [ -n "$host_env_spec" ]; then\n'
        + SYSTEM_LINK_LINE
        + DOCKER_CMD_LINE
        + '  if [ -e "$host_env_system_link" ]; then '
        + 'host_env_gen="$(readlink -f "$host_env_system_link")"; '
        + 'else host_env_gen="$(uname -sr)"; fi\n'
        + '  host_env_docker="$(sh -c "$host_env_docker_cmd" | head -n 1 | tr -d \'\\r\')"\n'
        + f"  python3 -c {shlex.quote(writer)} "
        + f"'{out_path}' \"$host_env_gen\" \"$host_env_docker\" $host_env_spec\n"
        + "fi\n"
    )


def sh_host_environment_tail_line(target: str) -> str:
    """One shell line printing ``FLEET_HOST_ENV: <json>`` when recorded beside the run.

    Args:
        target: Absolute remote run directory.

    Returns:
        One POSIX shell line for :func:`fleet.core.run_registry.log_tail_script`.
    """
    recorded = host_environment_path(target)
    return (
        f"if [ -f '{recorded}' ]; then "
        f"host_env=\"$(tr -d '\\n' < '{recorded}')\"; "
        f"printf '{HOST_ENV_MARKER}: %s\\n' \"$host_env\"; fi"
    )


def read_run_host_environment(tail: str) -> dict[str, str] | None:
    """Read a run's recorded host environment off the tail read's output.

    Args:
        tail: What :func:`fleet.core.run_registry.log_tail_script` printed.

    Returns:
        Validated key-sorted dict of host facts, or None when no ``FLEET_HOST_ENV``
        line was printed.

    Raises:
        ValueError: When a printed ``FLEET_HOST_ENV`` line is not valid JSON or
            fails :func:`decode_host_environment`.
    """
    last: re.Match[str] | None = None
    for match in HOST_ENV_LINE.finditer(tail):
        last = match
    if last is None:
        return None
    try:
        parsed = load_json_str(last.group(1))
        return decode_host_environment(parsed, field=HOST_ENV_MARKER)
    except (InvalidJsonError, JSONTypeError) as fault:
        raise ValueError(f"unreadable {HOST_ENV_MARKER} line: {fault}") from fault


__all__ = [
    "DOCKER_CMD_LINE",
    "DOCKER_ENGINE_FIELD",
    "HOST_ENV_FILENAME",
    "HOST_ENV_LINE",
    "HOST_ENV_MARKER",
    "HOST_ENV_PROBE_PART",
    "SYSTEM_GENERATION_FIELD",
    "SYSTEM_LINK_LINE",
    "host_environment_path",
    "manifest_declared_host_facts",
    "read_host_environment",
    "read_run_host_environment",
    "sh_host_environment_tail_line",
    "sh_record_host_environment",
]
