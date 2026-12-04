"""What a node's MCPs build store holds, as a runner reads it and reports it.

MCPs board task 5d55c2e1. On 2026-12-04 at 07:09Z lenovold claimed
MCPs/wiki-check-mcp at 2 workers (fleet job 3ebeb953) and compiled 10 of its
plan's 12 packages cold in 193 s, so the check stopped at its 300 s budget:
its store had evicted that project's build overnight while another node held
it whole, and the claim could not tell the two apart. Each tick now carries
what the node's store holds, and the claim (MCPs ``claim-warmth.ts``) leaves
a check to a node asking for it that holds more of its plan.

THE INVENTORY IS MAKETOOLS'. Every row of an MCPs project that saves or
restores a build rewrites ``fleet-prepare.inventory.json`` beside the node's
store, under the node's cache root (MCPs
``packages/maketools/src/maketools/fleet/prepare_inventory.py``): when it was
written, every complete build with the packages whose outputs it keeps, and
per fleet workspace the build that workspace last saved or restored with the
packages its plan compiles. :func:`decode_store_inventory` reads that file as
maketools writes it, with exact keys, and refuses anything else, so a store
that is not maketools' cannot pass for one. A node whose store holds no
inventory reports none, which the claim reads as unknown, never as empty.

A WORKSPACE IS NAMED BY THE PROJECTS THAT BUILD IT. A row names its workspace
by its project's ``source.path`` (:data:`fleet.core.names.WORKSPACE_VARIABLE`),
and the claim compares jobs, which name projects, so :func:`tick_prepare`
names each workspace's build by every registry project whose source is the
store's repository at that path (:func:`store_projects`). Several projects can
share a path (MCPs's execution lanes), and all of them build the same plan.
Only the repository the fleet's ``prepare_store_remote`` names writes an
attribution: a row of another repository builds MCPs packages by named roots,
which maketools records no workspace for.

ORDER. ``observed`` is when the probe read the store, on the node's clock,
and the queue keeps a reading only over one observed earlier (MCPs mig 1087):
a tick whose request the runner gave up on can still commit after the next
tick's, so its arrival does not order it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Final

from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    load_json_str,
    require_int,
    require_list,
    require_str,
)
from typing_extensions import TypedDict

from fleet.contracts.source import ProjectSource

#: The inventory's file name under the node's cache root, as maketools'
#: ``prepare_inventory.INVENTORY_NAME`` writes it.
INVENTORY_NAME: Final = "fleet-prepare.inventory.json"

#: A build's key: maketools' sha256 of its inputs, in hex.
KEY_PATTERN: Final = re.compile(r"[0-9a-f]{64}")

#: A package directory as maketools' planner spells it, ``packages/db``.
PACKAGE_PATTERN: Final = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*")

_INVENTORY_KEYS: Final = frozenset({"written", "entries", "workspaces"})
_ENTRY_KEYS: Final = frozenset({"key", "packages", "size"})
_WORKSPACE_KEYS: Final = frozenset({"workspace", "key", "planned"})
_PREPARE_KEYS: Final = frozenset({"observed", "inventory"})
_TICK_INVENTORY_KEYS: Final = frozenset({"written", "builds", "projects"})
_BUILD_KEYS: Final = frozenset({"key", "packages"})
_PROJECT_KEYS: Final = frozenset({"project", "key", "planned"})


class StoredBuild(TypedDict):
    """One complete build the store holds.

    Attributes:
        key: :data:`KEY_PATTERN`.
        packages: The packages whose compiled outputs it keeps.
    """

    key: str
    packages: tuple[str, ...]


class WorkspaceBuild(TypedDict):
    """The build a fleet workspace last saved or restored on the node.

    Attributes:
        workspace: The project directory, empty for the whole repository.
        key: Its build's key, one of the inventory's builds.
        planned: The packages its plan compiles.
    """

    workspace: str
    key: str
    planned: tuple[str, ...]


class StoreInventory(TypedDict):
    """The store's inventory as maketools wrote it.

    Attributes:
        written: When it was written, in epoch seconds on the node's clock.
        builds: Every complete build.
        workspaces: Each workspace's own build.
    """

    written: int
    builds: tuple[StoredBuild, ...]
    workspaces: tuple[WorkspaceBuild, ...]


class StoreReading(TypedDict):
    """One probe's reading of the node's store.

    Attributes:
        observed: When the probe read it, in epoch seconds on the node's clock.
        inventory: The inventory, or None when the store held none.
    """

    observed: int
    inventory: StoreInventory | None


class ProjectBuild(TypedDict):
    """A registry project's own build on the node.

    Attributes:
        project: The registry project, ``MCPs/wiki-check-mcp``.
        key: Its build's key, one of the reading's builds.
        planned: The packages that build's plan compiles.
    """

    project: str
    key: str
    planned: tuple[str, ...]


class TickInventory(TypedDict):
    """The inventory as a tick carries it, its workspaces named by project.

    Attributes:
        written: As :attr:`StoreInventory.written`.
        builds: As :attr:`StoreInventory.builds`.
        projects: Each registry project's own build.
    """

    written: int
    builds: tuple[StoredBuild, ...]
    projects: tuple[ProjectBuild, ...]


class TickPrepare(TypedDict):
    """A reading as a tick carries it to MCPs ``dispatch_tick``.

    Attributes:
        observed: As :attr:`StoreReading.observed`.
        inventory: The inventory, or None when the store held none.
    """

    observed: int
    inventory: TickInventory | None


def _object(value: JSONValue, keys: frozenset[str], field: str) -> JSONObject:
    """Narrow a value to an object with exactly ``keys``.

    Args:
        value: The value.
        keys: The keys it must carry, and no others.
        field: Its name, for the error.

    Returns:
        The object.

    Raises:
        JSONTypeError: When it is not an object or its keys differ.
    """
    if not isinstance(value, dict):
        raise JSONTypeError(f"{field} must be a JSON object, got {type(value).__name__}")
    if set(value) != keys:
        raise JSONTypeError(f"{field} must carry exactly {sorted(keys)}, got {sorted(value)}")
    return value


def _epoch(obj: JSONObject, key: str, field: str) -> int:
    """Read whole epoch seconds above 0.

    Args:
        obj: The object holding it.
        key: Its key.
        field: The object's name, for the error.

    Returns:
        The instant.

    Raises:
        JSONTypeError: When it is not a whole number above 0.
    """
    seconds = require_int(obj, key)
    if seconds <= 0:
        raise JSONTypeError(f"{field}.{key} must be epoch seconds above 0, got {seconds}")
    return seconds


def _key(obj: JSONObject, field: str) -> str:
    """Read a build key.

    Args:
        obj: The object holding it under ``key``.
        field: The object's name, for the error.

    Returns:
        The key.

    Raises:
        JSONTypeError: When it is not :data:`KEY_PATTERN`.
    """
    key = require_str(obj, "key")
    if KEY_PATTERN.fullmatch(key) is None:
        raise JSONTypeError(f"{field}.key must be 64 lower-case hex digits, got {key!r}")
    return key


def _packages(obj: JSONObject, name: str, field: str) -> tuple[str, ...]:
    """Read a list of package directories, each once.

    Args:
        obj: The object holding it.
        name: Its key.
        field: The object's name, for the error.

    Returns:
        The packages, in their order.

    Raises:
        JSONTypeError: When it is not a list of :data:`PACKAGE_PATTERN`
            strings, or one repeats.
    """
    packages: list[str] = []
    for index, value in enumerate(require_list(obj, name)):
        if not isinstance(value, str) or PACKAGE_PATTERN.fullmatch(value) is None:
            raise JSONTypeError(
                f"{field}.{name}[{index}] must be a package directory, got {value!r}"
            )
        if value in packages:
            raise JSONTypeError(f"{field}.{name} repeats {value!r}")
        packages.append(value)
    return tuple(packages)


def _builds(values: list[JSONValue], keys: frozenset[str], field: str) -> tuple[StoredBuild, ...]:
    """Read every build, each key once.

    Args:
        values: The encoded builds.
        keys: The keys each must carry.
        field: Their name, for the error.

    Returns:
        The builds.

    Raises:
        JSONTypeError: When one is malformed or a key repeats.
    """
    builds: list[StoredBuild] = []
    for index, value in enumerate(values):
        at = f"{field}[{index}]"
        entry = _object(value, keys, at)
        key = _key(entry, at)
        if any(build["key"] == key for build in builds):
            raise JSONTypeError(f"{at}.key repeats {key}")
        builds.append(StoredBuild(key=key, packages=_packages(entry, "packages", at)))
    return tuple(builds)


def _require_held(key: str, builds: tuple[StoredBuild, ...], field: str) -> None:
    """Refuse a key that names none of the builds.

    Args:
        key: The key.
        builds: The builds the reading holds.
        field: Where it was read, for the error.

    Raises:
        JSONTypeError: When no build carries it.
    """
    if all(build["key"] != key for build in builds):
        raise JSONTypeError(f"{field}.key {key} is none of the store's builds")


def decode_store_inventory(text: str) -> StoreInventory:
    """Read the inventory file as maketools writes it.

    Args:
        text: The file's text.

    Returns:
        The inventory.

    Raises:
        InvalidJsonError: When it is not JSON.
        JSONTypeError: When a key is missing or extra, an instant is not epoch
            seconds above 0, a key or package is malformed or repeats, a
            workspace is not a project directory or repeats, or a workspace's
            build is none of the store's.
    """
    raw = _object(load_json_str(text), _INVENTORY_KEYS, "inventory")
    builds = _builds(require_list(raw, "entries"), _ENTRY_KEYS, "inventory.entries")
    workspaces: list[WorkspaceBuild] = []
    for index, value in enumerate(require_list(raw, "workspaces")):
        at = f"inventory.workspaces[{index}]"
        record = _object(value, _WORKSPACE_KEYS, at)
        workspace = require_str(record, "workspace")
        if workspace and PACKAGE_PATTERN.fullmatch(workspace) is None:
            raise JSONTypeError(f"{at}.workspace must be a project directory, got {workspace!r}")
        if any(own["workspace"] == workspace for own in workspaces):
            raise JSONTypeError(f"{at}.workspace repeats {workspace!r}")
        key = _key(record, at)
        _require_held(key, builds, at)
        workspaces.append(
            WorkspaceBuild(workspace=workspace, key=key, planned=_packages(record, "planned", at))
        )
    return StoreInventory(
        written=_epoch(raw, "written", "inventory"), builds=builds, workspaces=tuple(workspaces)
    )


def store_projects(
    sources: Mapping[str, ProjectSource | None], remote: str
) -> dict[str, tuple[str, ...]]:
    """Name each workspace of the store's repository by the projects that build it.

    Args:
        sources: Each registry project's source, by project name; None for a
            project with none.
        remote: The fleet's ``prepare_store_remote``.

    Returns:
        Each ``source.path`` of a project fetched from ``remote``, mapped to
        those projects' names in name order.
    """
    named: dict[str, list[str]] = {}
    for name in sorted(sources):
        source = sources[name]
        if source is not None and source["remote"] == remote:
            named.setdefault(source["path"], []).append(name)
    return {path: tuple(names) for path, names in named.items()}


def tick_prepare(reading: StoreReading, named: Mapping[str, tuple[str, ...]]) -> TickPrepare:
    """Name a reading's workspaces by their projects, as a tick carries it.

    Args:
        reading: The probe's reading.
        named: :func:`store_projects`' answer.

    Returns:
        The reading with one project build per project naming a workspace
        the store holds a build of its own for; a workspace no project names
        is left out.
    """
    inventory = reading["inventory"]
    if inventory is None:
        return TickPrepare(observed=reading["observed"], inventory=None)
    owned = tuple(
        ProjectBuild(project=project, key=own["key"], planned=own["planned"])
        for own in inventory["workspaces"]
        for project in named.get(own["workspace"], ())
    )
    return TickPrepare(
        observed=reading["observed"],
        inventory=TickInventory(
            written=inventory["written"], builds=inventory["builds"], projects=owned
        ),
    )


def encode_tick_prepare(prepare: TickPrepare) -> JSONObject:
    """Encode a reading as ``dispatch_tick``'s ``load.prepare``.

    Args:
        prepare: The reading.

    Returns:
        ``observed`` and ``inventory``, the latter null when the store held none.
    """
    inventory = prepare["inventory"]
    encoded: JSONValue = None
    if inventory is not None:
        encoded = {
            "written": inventory["written"],
            "builds": [
                {"key": build["key"], "packages": list(build["packages"])}
                for build in inventory["builds"]
            ],
            "projects": [
                {"project": own["project"], "key": own["key"], "planned": list(own["planned"])}
                for own in inventory["projects"]
            ],
        }
    return {"observed": prepare["observed"], "inventory": encoded}


def decode_tick_prepare(value: JSONValue) -> TickPrepare:
    """Decode a reading from the shape :func:`encode_tick_prepare` writes.

    Args:
        value: The encoded reading.

    Returns:
        The reading.

    Raises:
        JSONTypeError: When a key is missing or extra, an instant is not epoch
            seconds above 0, a key or package is malformed or repeats, or a
            project repeats or names a build the reading does not hold.
    """
    raw = _object(value, _PREPARE_KEYS, "prepare")
    observed = _epoch(raw, "observed", "prepare")
    if raw["inventory"] is None:
        return TickPrepare(observed=observed, inventory=None)
    held = _object(raw["inventory"], _TICK_INVENTORY_KEYS, "prepare.inventory")
    builds = _builds(require_list(held, "builds"), _BUILD_KEYS, "prepare.inventory.builds")
    owned: list[ProjectBuild] = []
    for index, entry in enumerate(require_list(held, "projects")):
        at = f"prepare.inventory.projects[{index}]"
        record = _object(entry, _PROJECT_KEYS, at)
        project = require_str(record, "project")
        if any(own["project"] == project for own in owned):
            raise JSONTypeError(f"{at}.project repeats {project!r}")
        key = _key(record, at)
        _require_held(key, builds, at)
        owned.append(
            ProjectBuild(project=project, key=key, planned=_packages(record, "planned", at))
        )
    return TickPrepare(
        observed=observed,
        inventory=TickInventory(
            written=_epoch(held, "written", "prepare.inventory"),
            builds=builds,
            projects=tuple(owned),
        ),
    )


__all__ = [
    "INVENTORY_NAME",
    "KEY_PATTERN",
    "PACKAGE_PATTERN",
    "ProjectBuild",
    "StoreInventory",
    "StoreReading",
    "StoredBuild",
    "TickInventory",
    "TickPrepare",
    "WorkspaceBuild",
    "decode_store_inventory",
    "decode_tick_prepare",
    "encode_tick_prepare",
    "store_projects",
    "tick_prepare",
]
