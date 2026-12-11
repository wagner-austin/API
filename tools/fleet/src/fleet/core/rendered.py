"""The fleet projects a repository's own commit renders.

MCPs renders its services from their manifests, and osrs-lab its modules from
each module's ``fleet.json`` (MCPs board task bdb69009), both into
:data:`RENDERED_PROJECTS`; the workspace's ``rendered_remotes`` names each
such repository, and no API registry file declares their projects. A check's
job carries its row as its project spec. Two readers have no job and read
the render itself, through :func:`rendered_rows`:

- the hub's publication (MCPs board task 304d16c4), which reads every row at
  each repository's default branch (:func:`read_rendered`), so the queue's one
  catalog, which the task board's scope check, red spells, claim fairness and
  the served-lane gate all read, names those projects too;
- a host target's run, which reads its project's row at the head it fetched
  (:func:`fleet.core.spec_plans.rendered_plan`).
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence
from typing import Final

from platform_core.error_codes_fleet import FleetErrorCode
from platform_core.errors import AppError
from platform_core.json_utils import (
    InvalidJsonError,
    JSONObject,
    JSONTypeError,
    load_json_str,
    narrow_json_to_dict,
    require_dict,
)

from fleet.core import export, mirror_fetch
from fleet.core.checkout import repository_name

#: Where a rendering repository's commit renders its projects.
RENDERED_PROJECTS: Final = "scripts/fleet/fleet-projects.json"

#: Detail prefix when a rendering repository's default branch or render could not be read.
READ_FAILED_CODE: Final = "FLEET_RENDER_READ_FAILED"

#: Detail prefix when a render names a project of another repository.
FOREIGN_CODE: Final = "FLEET_RENDER_FOREIGN_PROJECT"


def rendered_rows(mirror: pathlib.Path, head: str) -> dict[str, JSONObject]:
    """Every project row a commit renders, by key.

    Args:
        mirror: The hub's mirror holding the commit.
        head: The commit.

    Returns:
        Each row, keyed ``<repository>/<directory>``, in the render's order.

    Raises:
        AppError: As :func:`fleet.core.mirror_fetch.read` says when the commit
            tracks no render; ``PROJECT_SPEC_INVALID`` when the render is not
            an object of project objects under ``projects``.
    """
    named = f"{RENDERED_PROJECTS} at {head[:12]}"
    try:
        document = narrow_json_to_dict(
            load_json_str(mirror_fetch.read(mirror, "show", f"{head}:{RENDERED_PROJECTS}"))
        )
        projects = require_dict(document, "projects")
        return {key: narrow_json_to_dict(row) for key, row in projects.items()}
    except (InvalidJsonError, JSONTypeError) as refused:
        raise AppError(
            FleetErrorCode.PROJECT_SPEC_INVALID,
            f"{named} is not an object of projects under 'projects': {refused}",
        ) from refused


def read_rendered(
    mirrors_root: pathlib.Path, remotes: Sequence[str]
) -> dict[str, JSONObject] | str:
    """Fetch each rendering repository's default branch and read every row it renders.

    Args:
        mirrors_root: The hub's mirrors directory.
        remotes: The workspace's ``rendered_remotes``.

    Returns:
        Every row of every repository, keyed by project; or a ``CODE:
        message`` line when a fetch or a render failed, or a render names a
        project whose key is not of its own repository. Nothing is published
        then, since a publication without a repository's rows would retire
        its projects from the queue.
    """
    rows: dict[str, JSONObject] = {}
    for remote in remotes:
        repository = repository_name(remote)
        try:
            fetched = export.prepare_default_branch(mirrors_root, remote=remote)
            found = rendered_rows(fetched["mirror"], fetched["head"])
        except AppError as refused:
            return f"{READ_FAILED_CODE}: {remote}: {refused.code}: {refused.message}"
        for project, row in found.items():
            if project.partition("/")[0] != repository:
                return (
                    f"{FOREIGN_CODE}: {RENDERED_PROJECTS} at {fetched['head'][:12]} of {remote} "
                    f"renders {project}, which is not a project of {repository}"
                )
            rows[project] = row
    return rows


__all__ = [
    "FOREIGN_CODE",
    "READ_FAILED_CODE",
    "RENDERED_PROJECTS",
    "read_rendered",
    "rendered_rows",
]
