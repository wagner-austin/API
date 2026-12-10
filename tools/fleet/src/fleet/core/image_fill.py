"""The Dockerfile stages a project's suites build are built on its node before the lease.

WHY (MCPs board task 9c6ee77d). MCPs/pg-backup-sidecar's two container
suites build its Dockerfile's ``postgres-runtime`` stage in ``beforeAll``.
Its heavy layer installs PostgreSQL 16, pgvector, zstd and locales from apt,
and a node whose BuildKit cache lacks it builds it inside the check. Fleet
job 4525c66e on lenovold (workers=2) spent 132.6 s in one suite whose test
took 6.7 s and 130.1 s in the other whose test took 11.3 s, and was stopped
at 301 s of its 300 s budget. On 2026-12-10T04:59Z the same stage, cached,
built there in 17 s. The layer is cold on a node's first build of it and
again on every node whenever the stage's base image tag moves, since BuildKit
resolves the tag's metadata from the registry on every build.

SO THE NODE RUNNER BUILDS THEM FIRST. Before the job's lease, beside the
shared virtualenv's fill (:mod:`fleet.core.venv_fill`) and for the same
reasons (outside the budget, and before the project's exclusive resources
are held), the launch sends each declared Dockerfile at the job's commit to
the node and builds its stage with ``--output type=cacheonly`` from an empty
context. Nothing is exported, so a warm stage answers in about a second, and
the check's own build reads every layer from the node's BuildKit cache,
which one daemon holds for both: measured 2026-12-10 on lenovold, a layer a
cache-only build ran was ``CACHED`` in the tagged build after it.

ITS BOUND. A fill that outlives :data:`FILL_SECONDS` ends as
``NODE_UNREACHABLE``, which gives the job back to the queue, since nothing
ran. A layer BuildKit finished stays in its cache.
"""

from __future__ import annotations

import pathlib
import shlex
from typing import Final

from fleet.contracts.docker_stage import DockerStage
from fleet.contracts.project import ProjectConfig
from fleet.core import dialect, pre_lease

#: How long the stages' builds may run on their node, in seconds. Ten
#: minutes is five times lenovold's cold build of pg-backup-sidecar's
#: ``postgres-runtime`` (about 120 s inside fleet job 4525c66e, with a
#: second suite's build beside it), and with the shared virtualenv's fill it
#: stays inside the queue claim's hour.
FILL_SECONDS: Final = 600

#: The fill's script inside its directory, without the extension.
FILL_STEM: Final = "fill"

#: The empty build context inside the fill's directory.
CONTEXT_NAME: Final = "context"

#: Where the fill writes each build's output, inside its directory.
OUTPUT_NAME: Final = "build.log"

#: How the fill's own line opens.
FILL_LINE_PREFIX: Final = "docker-stages: "


def fill_directory(stage_root: str, job_id: str) -> str:
    """The directory on the node one job's image fill writes into and removes.

    Args:
        stage_root: The node's stage root.
        job_id: The queue's job, unique to one claim of it.

    Returns:
        ``<stage_root>/image-fill-<job_id>``.
    """
    return pre_lease.fill_directory(stage_root, "image", job_id)


def stage_name(stage: DockerStage) -> str:
    """A stage as the fill's lines name it.

    Args:
        stage: The declared stage.

    Returns:
        ``<dockerfile>#<target>``.
    """
    return f"{stage['dockerfile']}#{stage['target']}"


def fill_script(*, directory: str, stages: tuple[DockerStage, ...]) -> str:
    """The script that builds a project's stages into its node's cache.

    Args:
        directory: The fill's directory, holding each Dockerfile under its
            repository path; the script is written there and removes it.
        stages: The project's declared stages, in order.

    Returns:
        The script's text. It prints one line,
        ``docker-stages: built <stage>, ... before the check, in <n>s``, or
        on a build that fails, the stage and its output's tail on standard
        error, and exits 1.
    """
    output = f"{directory}/{OUTPUT_NAME}"
    built: list[str] = []
    for stage in stages:
        build = shlex.join(
            (
                "docker",
                "build",
                "--progress=plain",
                "--file",
                f"{directory}/{stage['dockerfile']}",
                "--target",
                stage["target"],
                "--output",
                "type=cacheonly",
                f"{directory}/{CONTEXT_NAME}",
            )
        )
        built.extend(
            (
                f"if ! {build} > '{output}' 2>&1; then",
                f"    printf '{FILL_LINE_PREFIX}%s failed:\\n' '{stage_name(stage)}' >&2",
                f"    tail -n 40 '{output}' >&2",
                "    exit 1",
                "fi",
            )
        )
    names = ", ".join(stage_name(stage) for stage in stages)
    lines = (
        f"fill='{directory}'",
        "trap 'rm -rf \"$fill\"' EXIT",
        "began=$(date +%s)",
        f'mkdir -p "$fill/{CONTEXT_NAME}"',
        *built,
        f"printf '{FILL_LINE_PREFIX}built %s before the check, in %ss\\n' "
        f"'{names}' \"$(($(date +%s) - began))\"",
    )
    return dialect.PROLOGUE + "\n".join(lines) + "\n"


def fill(
    host: str,
    *,
    stage_root: str,
    job_id: str,
    plan: ProjectConfig,
    mirror: pathlib.Path,
    sha: str,
) -> str | None:
    """Build a job's declared stages into its node's cache, before the job's lease.

    Args:
        host: The node's SSH destination.
        stage_root: Its stage root, under which the fill's directory goes.
        job_id: The queue's job, which names the fill's directory.
        plan: The project's declaration, naming its stages.
        mirror: The hub's mirror, holding the commit.
        sha: The job's commit.

    Returns:
        The fill's line, or None for a project that declares no stage.

    Raises:
        AppError: ``EXPORT_FAILED`` when the mirror cannot give a Dockerfile;
            ``NODE_UNREACHABLE`` when the node cannot be reached or the fill
            outlives :data:`FILL_SECONDS`; ``DISPATCH_FAILED`` when a build
            failed, carrying its output's tail.
    """
    stages = plan["docker_stages"]
    if not stages:
        return None
    directory = fill_directory(stage_root, job_id)
    dockerfiles: list[str] = []
    for stage in stages:
        if stage["dockerfile"] not in dockerfiles:
            dockerfiles.append(stage["dockerfile"])
    return pre_lease.run_fill(
        host,
        directory=directory,
        files=tuple(dockerfiles),
        mirror=mirror,
        sha=sha,
        purpose="the Dockerfile stages built before its check",
        stem=FILL_STEM,
        script=fill_script(directory=directory, stages=stages),
        timeout_seconds=FILL_SECONDS,
    )


__all__ = [
    "CONTEXT_NAME",
    "FILL_LINE_PREFIX",
    "FILL_SECONDS",
    "FILL_STEM",
    "OUTPUT_NAME",
    "fill",
    "fill_directory",
    "fill_script",
    "stage_name",
]
