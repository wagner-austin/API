"""Every project the rolled fleet registry declares, published to the queue.

WHY (MCPs board tasks 1915b042 and 0be88a36). A node runner claims only the
projects it fits this tick, and those come from the registry, so a queued job
naming a key the registry does not declare was claimed by nobody and closed
by nobody. Measured 2026-10-14: a check submitted as ``MCPs/wiki-check``,
whose key is ``MCPs/packages/wiki-check``, sat queued about 80 minutes until
it was cancelled by hand. And every submitter read the registry from an API
checkout beside it to learn a project's ``required_tags``, so a submitter
with no API checkout, CI's gateway among them, could not submit at all. So
the hub tick publishes what it read, every project with its tags
(``dispatch_registry_publish``): the queue keeps it, and in the same
transaction refuses each queued make-target job queued before the read whose
key is not among them.

READ AT THE REF, NOT FROM THE EXTRACTION. A serve runs the registry it was
extracted with, and a roll made between that extraction and the serve's
first read of the ref keeps it on the older code until its time is up
(:func:`fleet.cli.node_serve.handover_policy`). A publication of that
registry would put back what the roll had just changed. So the projects are
read from the commit :data:`fleet.core.rolled.ROLLED_REF` names at the read
itself, and the instant sent with them is taken before the ref is resolved:
a job queued before it named a key the rolled registry did not declare at a
moment after the job existed.

ONE GIT PROCESS FOR EVERY FILE. The registry declared 144 projects on
2026-10-15, and the hub tick runs every three minutes; one ``git cat-file
--batch`` answers every file at the commit, where a ``git show`` per file
would spawn 144 processes a tick.

AND EVERY NODE RUNNER THE ROSTER DECLARES (MCPs board task 1e9ab738). The
same read takes the machine files and names each runner the hub runs:
``fleet-node-<machine>`` for a machine whose dispatch is enabled and not
held, the rule MCPs session-audit's ``fleet_lanes`` lays the hub's lanes by.
The queue deletes the tick of every runner the publication does not name
(MCPs mig 824): until then fleet-node-lavender-wsl stayed on
``fleet_status`` a day after lavender's reimage took its machine.

AND EVERY ROW A RENDERING REPOSITORY RENDERS (MCPs board task 304d16c4).
MCPs' services and osrs-lab's modules have no registry file: each
repository renders them into its own ``scripts/fleet/fleet-projects.json``
(:mod:`fleet.core.rendered`). Their rows are published beside the files',
marked ``rendered``, so the queue's catalog names them for the task board's
scope check, red spells, claim fairness and the served-lane gate, and the
queue admits only a job of one that carries its spec.

AND EVERY MACHINE (MCPs board task dcf8b536). The publication names each
roster machine with whether it is a client and whether it is enabled
(:func:`declared_machines`); the queue keeps them (MCPs mig 989) and its one
writer refuses an inspect job of a machine they do not admit.
"""

from __future__ import annotations

import datetime
import pathlib
from collections.abc import Mapping, Sequence
from typing import Final, TypedDict

from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    load_json_str,
    require_int,
    require_str_list,
)
from platform_core.mcp_client import McpCredentials, call_mcp_tool

from fleet.contracts.machine import Machine, MachineRole, decode_machine
from fleet.contracts.project import decode_project_config
from fleet.contracts.tags import NodeTag, encode_tags
from fleet.core import _test_hooks, commit_tree, names, rolled
from fleet.core.checkout import repository_name
from fleet.core.workspace_files import (
    JSON_SUFFIX,
    MACHINES_DIRECTORY,
    PROJECTS_DIRECTORY,
    project_key,
)

#: The registry's per-project files, as paths in the API repository.
PROJECTS_PATH: Final = f"{rolled.REGISTRY_DIRECTORY}/{PROJECTS_DIRECTORY}"

#: The roster's per-machine files, as paths in the API repository.
MACHINES_PATH: Final = f"{rolled.REGISTRY_DIRECTORY}/{MACHINES_DIRECTORY}"

#: The roles the fleet never reaches over ssh, which the publication names a
#: machine a client for: a client alone. A set, so a role is read by
#: membership and no ordering of the vocabulary can answer for it.
UNREACHED_ROLES: Final = frozenset({MachineRole.CLIENT})

#: The queue's tool a publication calls.
PUBLISH_TOOL: Final = "dispatch_registry_publish"

#: Detail prefix when the registry's files could not be listed.
LIST_FAILED_CODE: Final = "FLEET_REGISTRY_LIST_FAILED"

#: Detail prefix when the listing named no project.
EMPTY_CODE: Final = "FLEET_REGISTRY_EMPTY"

#: Detail prefix when the roster declared no node runner.
NO_RUNNER_CODE: Final = "FLEET_ROSTER_NO_RUNNER"

#: Detail prefix when the files could not be read at the commit.
READ_FAILED_CODE: Final = "FLEET_REGISTRY_READ_FAILED"

#: Detail prefix when ``git cat-file --batch`` answered something not a blob.
BATCH_UNREADABLE_CODE: Final = "FLEET_REGISTRY_BATCH_UNREADABLE"

#: Detail prefix when a rendered key is a registry file's too.
DUPLICATE_CODE: Final = "FLEET_REGISTRY_RENDERED_DUPLICATE"


class DeclaredSource(TypedDict):
    """Source coordinates from a rolled project declaration, independent of its key.

    Attributes:
        repository: Repository identity of the declared source remote.
        directory: Exact source path, empty for the repository root.
        remote: The declared remote itself, which the hub fetches the
            repository's default branch from (:mod:`fleet.core.main_history`);
            the queue's publication sends only the repository and directory.
    """

    repository: str
    directory: str
    remote: str


class DeclaredProject(TypedDict):
    """One project as the rolled registry declares it.

    Attributes:
        project: Its key, the file's path under ``projects`` without the suffix.
        required_tags: The tags its file names, decoded by the project contract.
        dispatch_nodes: Enabled, unheld dispatching lanes; probes decide capacity.
        source: Explicit source coordinates, or None when no source is declared.
        reads_host: Whether check reuse requires matching node host environment
            identity (MCPs mig 1127).
        probe_target: Declared make target for diagnostic ``probe`` jobs, or None.
        rendered: Whether its own repository's commit renders it
            (:mod:`fleet.core.rendered`) rather than a registry file: the
            queue then admits only a job carrying its spec (MCPs mig 1143).
    """

    project: str
    required_tags: tuple[NodeTag, ...]
    dispatch_nodes: tuple[str, ...]
    source: DeclaredSource | None
    reads_host: bool
    probe_target: str | None
    rendered: bool


class DeclaredMachine(TypedDict):
    """One roster machine as the queue's inspect admission reads it.

    Attributes:
        name: The machine's name, its file's stem.
        client: Whether its role is :attr:`MachineRole.CLIENT`, which the
            fleet never reaches over ssh.
        enabled: Whether the roster enables it.
    """

    name: str
    client: bool
    enabled: bool


class RegistryRead(TypedDict):
    """The registry as one read of the rolled ref found it.

    Attributes:
        commit: The full commit id :data:`fleet.core.rolled.ROLLED_REF` named.
        projects: Every project that commit declares, sorted by key.
        runners: Every node runner its roster declares, in machine order
            (:func:`declared_runners`).
        machines: Every machine its roster declares, in machine order
            (:func:`declared_machines`).
        checked_at: An ISO-8601 instant in UTC taken before the ref was
            resolved, floored to the second.
    """

    commit: str
    projects: tuple[DeclaredProject, ...]
    runners: tuple[str, ...]
    machines: tuple[DeclaredMachine, ...]
    checked_at: str


class RegistryPublication(TypedDict):
    """What the queue did with one publication.

    Attributes:
        published: How many projects it now holds, all from the publication.
        removed: How many the previous publication held and this one dropped.
        refused: How many queued jobs it refused as undeclared.
        retired: The runners whose ticks it deleted, as not declared.
    """

    published: int
    removed: int
    refused: int
    retired: tuple[str, ...]


def declared_files(listing: str) -> tuple[tuple[str, str], ...]:
    """Each project key and its file, from a ``git ls-tree`` listing.

    Args:
        listing: One repository path per line, as ``git ls-tree -r
            --name-only`` prints them.

    Returns:
        ``(key, path)`` for each per-project file, sorted by key, the key read
        with :func:`fleet.core.workspace_files.project_key` exactly as the
        workspace loader keys them; a path without the suffix is no project,
        and one outside :data:`PROJECTS_PATH` is a machine's.
    """
    projects = pathlib.Path(PROJECTS_PATH)
    return tuple(
        sorted(
            (project_key(projects, pathlib.Path(line)), line)
            for line in listing.splitlines()
            if line.startswith(f"{PROJECTS_PATH}/") and line.endswith(JSON_SUFFIX)
        )
    )


def machine_files(listing: str) -> tuple[tuple[str, str], ...]:
    """Each machine's name and its file, from the same ``git ls-tree`` listing.

    Args:
        listing: One repository path per line.

    Returns:
        ``(name, path)`` for each file directly under :data:`MACHINES_PATH`,
        sorted by name, the name its file's stem as the workspace loader
        reads it.
    """
    return tuple(
        sorted(
            (line.removeprefix(f"{MACHINES_PATH}/").removesuffix(JSON_SUFFIX), line)
            for line in listing.splitlines()
            if line.startswith(f"{MACHINES_PATH}/") and line.endswith(JSON_SUFFIX)
        )
    )


def declared_runners(machines: Sequence[Machine]) -> tuple[str, ...]:
    """Every node runner a roster declares, in the machines' order.

    A machine runs its node runner when its dispatch is enabled and not held
    (the node's ``enabled``): the rule MCPs session-audit's ``fleet_lanes``
    lays the hub's lanes by, so a label here is a runner the hub ticks.

    Args:
        machines: The roster's machines.

    Returns:
        Each runner's board label (:func:`fleet.core.names.node_runner_label`).
    """
    return tuple(
        names.node_runner_label(machine["name"])
        for machine in machines
        if (node := machine["dispatch"]) is not None and node["enabled"]
    )


def declared_machines(machines: Sequence[Machine]) -> tuple[DeclaredMachine, ...]:
    """Every machine a roster declares, as the queue admits an inspection by.

    The queue's one writer refuses an inspect job of a machine this list
    does not name, of a client and of a disabled machine (MCPs mig 989,
    board task dcf8b536), so every machine is sent, dispatching or not: the
    stack host and the hub dispatch nothing and are inspected all the same.

    Args:
        machines: The roster's machines.

    Returns:
        Each machine's name, whether it is a client and whether it is
        enabled, in the machines' order.
    """
    return tuple(
        DeclaredMachine(
            name=machine["name"],
            client=machine["role"] in UNREACHED_ROLES,
            enabled=machine["enabled"],
        )
        for machine in machines
    )


def dispatch_nodes(machines: Sequence[Machine]) -> tuple[str, ...]:
    """Candidates for a pin from the roster, without requiring a prior heartbeat.

    Every capability remains the runner's probe responsibility: installing a
    toolchain or test database makes a lane eligible on its next tick, even
    before its declaration changes. Held or disabled nodes never qualify
    (board task db88c5bb).

    Args:
        machines: Machines decoded from the same rolled commit as the projects.

    Returns:
        Candidate node names in the roster's stable order.
    """
    return tuple(
        machine["name"]
        for machine in machines
        if (node := machine["dispatch"]) is not None and node["enabled"]
    )


def split_batch(output: bytes, paths: Sequence[str]) -> tuple[str, ...] | str:
    """The blobs ``git cat-file --batch`` answered, one per requested path.

    Args:
        output: The command's standard output as bytes. Each object is a
            ``<oid> blob <size>`` line, ``size`` bytes of content and a
            newline, in the order the paths were asked for.
        paths: The paths asked for, for the refusal's message.

    Returns:
        Each blob's text in request order, or a ``CODE: message`` refusal when
        an answer is not a blob header (a path missing at the commit answers
        ``<name> missing``) or the output ends early.
    """
    blobs: list[str] = []
    offset = 0
    for path in paths:
        end = output.find(b"\n", offset)
        header = output[offset:end].decode("utf-8") if end >= 0 else ""
        parts = header.split(" ")
        if len(parts) != 3 or parts[1] != "blob" or not parts[2].isdigit():
            return (
                f"{BATCH_UNREADABLE_CODE}: git cat-file --batch answered {header!r} for "
                f"{path}, not a blob header"
            )
        start = end + 1
        size = int(parts[2])
        blobs.append(output[start : start + size].decode("utf-8"))
        offset = start + size + 1
    return tuple(blobs)


def _declared(
    key: str, document: JSONValue, nodes: tuple[str, ...], *, rendered: bool
) -> DeclaredProject:
    """One project's declaration, decoded by the project contract.

    Raises:
        JSONTypeError: When ``document`` does not decode as a project.
    """
    project = decode_project_config(document)
    source = project["source"]
    return DeclaredProject(
        project=key,
        required_tags=project["required_tags"],
        dispatch_nodes=nodes,
        source=None
        if source is None
        else DeclaredSource(
            repository=repository_name(source["remote"]),
            directory=source["path"],
            remote=source["remote"],
        ),
        reads_host=project["reads_host"],
        probe_target=project["probe_target"],
        rendered=rendered,
    )


def read_declared(
    checkout: pathlib.Path, *, rendered: Mapping[str, JSONObject]
) -> RegistryRead | str:
    """Read every project and node runner the rolled registry declares, now.

    Args:
        checkout: A directory inside the API checkout whose object store
            holds the ref: the agent's records directory.
        rendered: Every row the rendering repositories render, by key
            (:func:`fleet.core.rendered.read_rendered`), published beside the
            registry's files, marked ``rendered`` (MCPs board task 304d16c4).

    Returns:
        The read, or a ``CODE: message`` refusal when the ref names no
        commit, the listing or the read failed, it declared no project or
        no node runner, or a rendered key is a registry file's too; nothing
        is sent to the queue then.

    Raises:
        InvalidJsonError: When a project or machine file at the commit is
            not JSON.
        JSONTypeError: When one, or a rendered row, does not decode as a
            project or a machine: the rolled registry or a render is then
            broken, which every runner's extraction or spec decode meets too,
            so it is raised rather than published around.
    """
    checked_at = datetime.datetime.fromtimestamp(_test_hooks.now(), tz=datetime.UTC).isoformat()
    resolved = commit_tree.resolve_commit(checkout, rolled.ROLLED_REF, rolled.REF_UNRESOLVED_CODE)
    if isinstance(resolved, str):
        return resolved
    commit = resolved["commit"]
    listed = _test_hooks.run(
        (
            "git",
            "-C",
            str(checkout),
            "ls-tree",
            "-r",
            "--name-only",
            commit,
            "--",
            f"{PROJECTS_PATH}/",
            f"{MACHINES_PATH}/",
        ),
        timeout_seconds=commit_tree.TREE_STEP_TIMEOUT_SECONDS,
    )
    if listed["returncode"] != 0:
        return commit_tree.step_refusal(LIST_FAILED_CODE, f"git ls-tree {commit}", listed)
    files = declared_files(listed["stdout"])
    if not files:
        return (
            f"{EMPTY_CODE}: {PROJECTS_PATH} at {commit} declares no project; nothing was published"
        )
    machine_paths = machine_files(listed["stdout"])
    paths = [path for _, path in files] + [path for _, path in machine_paths]
    batch = _test_hooks.run(
        ("git", "-C", str(checkout), "cat-file", "--batch"),
        timeout_seconds=commit_tree.TREE_STEP_TIMEOUT_SECONDS,
        stdin_bytes="".join(f"{commit}:{path}\n" for path in paths).encode("utf-8"),
    )
    if batch["returncode"] != 0:
        return commit_tree.step_refusal(READ_FAILED_CODE, f"git cat-file --batch {commit}", batch)
    # The seam hands stdout back decoded; registry files are UTF-8 JSON, so
    # encoding it again restores the bytes the blob sizes count.
    blobs = split_batch(batch["stdout"].encode("utf-8"), paths)
    if isinstance(blobs, str):
        return blobs
    machines = tuple(
        decode_machine(name, load_json_str(blob))
        for (name, _), blob in zip(machine_paths, blobs[len(files) :], strict=True)
    )
    nodes = dispatch_nodes(machines)
    projects = [
        _declared(key, load_json_str(blobs[index]), nodes, rendered=False)
        for index, (key, _) in enumerate(files)
    ]
    for key, row in rendered.items():
        if any(project["project"] == key for project in projects):
            return (
                f"{DUPLICATE_CODE}: {key} is declared by {PROJECTS_PATH} at {commit} and "
                "rendered by its own repository; nothing was published"
            )
        projects.append(_declared(key, row, nodes, rendered=True))
    runners = declared_runners(machines)
    if not runners:
        return (
            f"{NO_RUNNER_CODE}: {MACHINES_PATH} at {commit} declares no node runner; "
            "nothing was published, since the queue would retire every runner"
        )
    return RegistryRead(
        commit=commit,
        projects=tuple(projects),
        runners=runners,
        machines=declared_machines(machines),
        checked_at=checked_at,
    )


def publish_registry(
    credentials: McpCredentials, read: RegistryRead, *, identity: JSONObject
) -> RegistryPublication:
    """Hand the queue a registry read, so it keeps it and refuses undeclared work.

    Args:
        credentials: The queue's endpoint and headers.
        read: What :func:`read_declared` found.
        identity: From :func:`fleet.core.queue.identity_arguments`; the
            publication and its refusals are this runner's.

    Returns:
        The queue's counts.

    Raises:
        AppError: Any transport or contract failure from the underlying call,
            the queue's refusal of a stale or malformed read among them.
        InvalidJsonError: If the answer is not JSON.
        JSONTypeError: If the answer is not an object carrying a whole
            ``published``, ``removed`` and ``refused`` and a ``retired`` list
            of labels.
    """
    arguments: JSONObject = {
        "projects": [
            {
                "project": project["project"],
                "requiredTags": encode_tags(project["required_tags"]),
                "dispatchNodes": list(project["dispatch_nodes"]),
                "source": None
                if project["source"] is None
                else {
                    "repository": project["source"]["repository"],
                    "directory": project["source"]["directory"],
                },
                "readsHost": project["reads_host"],
                "probeTarget": project["probe_target"],
                "rendered": project["rendered"],
            }
            for project in read["projects"]
        ],
        "runners": list(read["runners"]),
        "machines": [
            {"name": machine["name"], "client": machine["client"], "enabled": machine["enabled"]}
            for machine in read["machines"]
        ],
        "commit": read["commit"],
        "checkedAt": read["checked_at"],
        **identity,
    }
    body = load_json_str(call_mcp_tool(_test_hooks.http_post, credentials, PUBLISH_TOOL, arguments))
    if not isinstance(body, dict):
        raise JSONTypeError(f"{PUBLISH_TOOL} must answer an object, got {type(body).__name__}")
    return RegistryPublication(
        published=require_int(body, "published"),
        removed=require_int(body, "removed"),
        refused=require_int(body, "refused"),
        retired=tuple(require_str_list(body, "retired")),
    )


__all__ = [
    "BATCH_UNREADABLE_CODE",
    "DUPLICATE_CODE",
    "EMPTY_CODE",
    "LIST_FAILED_CODE",
    "MACHINES_PATH",
    "NO_RUNNER_CODE",
    "PROJECTS_PATH",
    "PUBLISH_TOOL",
    "READ_FAILED_CODE",
    "UNREACHED_ROLES",
    "DeclaredMachine",
    "DeclaredProject",
    "DeclaredSource",
    "RegistryPublication",
    "RegistryRead",
    "declared_files",
    "declared_machines",
    "declared_runners",
    "dispatch_nodes",
    "machine_files",
    "publish_registry",
    "read_declared",
    "split_batch",
]
