"""A queued check's project spec, read as a plan against the rolled registry.

WHY (MCPs board task 30ca8546). A check may carry its project's spec, this
package's project JSON rendered from the service's manifest, in place of a
file under ``registry/projects`` (:mod:`fleet.contracts.job_spec`). The
runner fits, admits, prepares, leases and launches such a job exactly as it
does a registered project's, so the spec has to be the same thing a
registered project is: a :class:`~fleet.contracts.project.ProjectConfig`
the workspace decoder accepted beside every other declaration.

SO A SPEC IS DECODED AS THE REGISTRY'S OWN FILE WOULD BE (:func:`spec_plan`):
the rolled workspace is encoded, the spec takes its project's place, and the
whole document is decoded again. Every cross-check the decoder runs over a
registry file runs over the spec: a tag, a remote's data paths or an
exclusive resource the rolled registry does not declare refuses it
``PROJECT_SPEC_INVALID``, the same words a registry edit would have met.

AND THE CHECK READS IT WHERE IT READS A REGISTERED PROJECT
(:func:`stage_registry`): the registry a launch stages as
``CORVIS_FLEET_REGISTRY`` is a copy of the rolled one with the spec written
as ``projects/<project>.json``, so a suite reading its own project's
declaration there reads the spec it was claimed by.
"""

from __future__ import annotations

import pathlib
import shutil
from collections.abc import Sequence
from typing import Final

from platform_core.error_codes_fleet import FleetErrorCode
from platform_core.errors import AppError
from platform_core.json_utils import (
    InvalidJsonError,
    JSONTypeError,
    dump_json_str,
    load_json_str,
    narrow_json_to_dict,
    require_dict,
)
from platform_core.logging import get_logger
from typing_extensions import TypedDict

from fleet.contracts.dispatch import DispatchJob
from fleet.contracts.job_spec import JobSpec, spec_digest
from fleet.contracts.project import ProjectConfig
from fleet.contracts.workspace import (
    FleetWorkspace,
    decode_fleet_workspace,
    encode_fleet_workspace,
    require_project,
)
from fleet.core import _test_hooks, mirror_fetch, names, served_gate
from fleet.core.checkout import repository_name
from fleet.core.queue_specs import QueuedSpec
from fleet.core.workspace_files import JSON_SUFFIX, PROJECTS_DIRECTORY

_log = get_logger(__name__)

#: Where a repository renders the projects its folders declare, as MCPs'
#: service-manifests and osrs-lab's ``scripts/fleet_projects.py`` write it.
RENDERED_PROJECTS: Final = "scripts/fleet/fleet-projects.json"


def spec_plan(workspace: FleetWorkspace, *, project: str, spec: JobSpec) -> ProjectConfig:
    """Decode a spec as the registry's file for its project, beside every other.

    Args:
        workspace: The rolled workspace.
        project: The job's project key, where the spec's file would sit.
        spec: The spec.

    Returns:
        The spec's plan, as the workspace decoder accepted it.

    Raises:
        AppError: ``PROJECT_SPEC_INVALID`` when the spec is not JSON, is not
            this package's project schema, or names what the rolled registry
            does not declare, with the decoder's own words; or when it
            declares a served lane, which checks a commit as its host runs it
            and is gated on that host's deploy (:mod:`fleet.core.served_gate`),
            so only the registry declares one.
    """
    named = f"the project spec {spec['digest'][:12]} of {project}"
    try:
        document = encode_fleet_workspace(workspace)
        narrow_json_to_dict(document["projects"])[project] = load_json_str(spec["text"])
        plan = require_project(decode_fleet_workspace(document), project)
    except (InvalidJsonError, JSONTypeError) as refused:
        raise AppError(
            FleetErrorCode.PROJECT_SPEC_INVALID,
            f"{named} does not decode against the rolled registry: {refused}",
        ) from refused
    if served_gate.is_served(plan):
        raise AppError(
            FleetErrorCode.PROJECT_SPEC_INVALID,
            f"{named} declares a {served_gate.SERVED_PHASE} install step; a served lane is "
            "gated on its host's deploy, so only the registry declares one",
        )
    return plan


def job_plan(workspace: FleetWorkspace, job: DispatchJob) -> ProjectConfig:
    """The plan a claimed job runs under: its spec's, or its registered project's.

    Args:
        workspace: The rolled workspace.
        job: The claimed job.

    Returns:
        The plan.

    Raises:
        AppError: ``PROJECT_SPEC_INVALID`` as :func:`spec_plan`, or
            ``WORKSPACE_PROJECT_UNKNOWN`` for a job with no spec whose
            project the workspace does not register.
    """
    spec = job["project_spec"]
    if spec is None:
        return require_project(workspace, job["project"])
    return spec_plan(workspace, project=job["project"], spec=spec)


def rendered_remote(workspace: FleetWorkspace, project: str) -> str:
    """The remote of the rendering repository a project's key begins with.

    Args:
        workspace: The rolled workspace.
        project: The project key, ``<repository>/<directory>``.

    Returns:
        The remote in ``rendered_remotes`` whose repository name is the key's
        first segment.

    Raises:
        AppError: ``WORKSPACE_PROJECT_UNKNOWN`` when no such remote is declared.
    """
    repository = project.partition("/")[0]
    for remote in workspace["rendered_remotes"]:
        if repository_name(remote) == repository:
            return remote
    raise AppError(
        FleetErrorCode.WORKSPACE_PROJECT_UNKNOWN,
        f"{project} is of no repository rendered_remotes names "
        f"({', '.join(workspace['rendered_remotes']) or 'none'}), so no render declares it",
    )


def rendered_plan(
    workspace: FleetWorkspace, mirror: pathlib.Path, *, head: str, project: str
) -> ProjectConfig:
    """A project's plan as a repository's commit renders it, decoded as a spec.

    A repository that declares its projects in its own folders renders them
    into :data:`RENDERED_PROJECTS` (osrs-lab, MCPs board task bdb69009), so a
    run with no queued job, a host target's, reads its row there at the
    commit it runs.

    Args:
        workspace: The rolled workspace.
        mirror: The hub's mirror holding the commit.
        head: The commit.
        project: The project key.

    Returns:
        The row, as :func:`spec_plan` decodes it.

    Raises:
        AppError: As :func:`fleet.core.mirror_fetch.read` says when the
            commit tracks no render; ``WORKSPACE_PROJECT_UNKNOWN`` when its
            render does not name the project; ``PROJECT_SPEC_INVALID`` when
            the render is not an object of projects, or as :func:`spec_plan`.
    """
    named = f"{RENDERED_PROJECTS} at {head[:12]}"
    try:
        document = narrow_json_to_dict(
            load_json_str(mirror_fetch.read(mirror, "show", f"{head}:{RENDERED_PROJECTS}"))
        )
        row = require_dict(document, "projects").get(project)
    except (InvalidJsonError, JSONTypeError) as refused:
        raise AppError(
            FleetErrorCode.PROJECT_SPEC_INVALID,
            f"{named} is not an object of projects under 'projects': {refused}",
        ) from refused
    if row is None:
        raise AppError(
            FleetErrorCode.WORKSPACE_PROJECT_UNKNOWN, f"{named} renders no project {project!r}"
        )
    text = dump_json_str(row)
    return spec_plan(workspace, project=project, spec=JobSpec(text=text, digest=spec_digest(text)))


class SpecCandidate(TypedDict):
    """A queued spec a runner may fit, read as a plan.

    Attributes:
        project: The project its checks are of, under whose name its width
            is offered and its tick reports it.
        plan: The spec as :func:`spec_plan` decoded it.
    """

    project: str
    plan: ProjectConfig


def spec_candidates(
    workspace: FleetWorkspace, specs: Sequence[QueuedSpec], *, alias: str
) -> dict[str, SpecCandidate]:
    """The queued specs a runner may fit, each under its digest.

    Args:
        workspace: The rolled workspace.
        specs: What the queue's claimable checks carry
            (:func:`fleet.core.queue_specs.queued_specs`).
        alias: This node's workspace name, for the log.

    Returns:
        Each spec that decodes, keyed by digest: the key the claim names it
        by. A spec that does not is logged with the reason and left out, so
        its checks wait for a render this runner can read while every other
        job is still claimed.
    """
    candidates: dict[str, SpecCandidate] = {}
    for queued in specs:
        try:
            plan = spec_plan(workspace, project=queued["project"], spec=queued["spec"])
        except AppError as refused:
            _log.info("%s leaves out a queued spec: %s", alias, refused.message)
            continue
        candidates[queued["spec"]["digest"]] = SpecCandidate(project=queued["project"], plan=plan)
    return candidates


def stage_registry(
    registry: pathlib.Path, into: pathlib.Path, *, project: str, spec: JobSpec
) -> pathlib.Path:
    """Copy the rolled registry with a spec written as its project's file.

    Args:
        registry: The rolled registry directory.
        into: An empty directory the copy is made in, which its caller
            removes however the launch ends.
        project: The job's project key.
        spec: Its spec.

    Returns:
        The copy, ``<into>/registry``, whose ``projects/<project>.json`` holds
        the spec's text.
    """
    copy = into / names.REGISTRY_DIRECTORY
    shutil.copytree(registry, copy)
    _test_hooks.write_text(copy / PROJECTS_DIRECTORY / f"{project}{JSON_SUFFIX}", spec["text"])
    return copy


__all__ = [
    "RENDERED_PROJECTS",
    "SpecCandidate",
    "job_plan",
    "rendered_plan",
    "rendered_remote",
    "spec_candidates",
    "spec_plan",
    "stage_registry",
]
