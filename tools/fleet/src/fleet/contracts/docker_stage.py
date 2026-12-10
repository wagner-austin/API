"""The Dockerfile stages a project's suites build, which its node builds before the check.

WHY (MCPs board task 9c6ee77d). MCPs/pg-backup-sidecar's container suites
build the shipped Dockerfile's ``postgres-runtime`` stage, whose one heavy
layer installs PostgreSQL 16 from apt. A node whose BuildKit cache lacks that
layer builds it inside the check: on lenovold, fleet job 4525c66e spent about
120 s of each container suite's 130 s there and was stopped at 301 s of its
300 s budget, while a warm node builds the stage in 10 to 20 s. The layer goes
cold on a node's first build and again on every node whenever the stage's
base image tag moves, since BuildKit resolves the tag on every build. So a
project names the stages, and :mod:`fleet.core.image_fill` builds them on the
node before the job's lease, outside its budget, where the check's own build
then reads them from the cache.

A stage is named by the Dockerfile's path in the repository and its target.
The fill builds it from an empty context, so a declared stage copies nothing
from the build context: one that does fails the fill, loudly, naming it.
"""

from __future__ import annotations

import re
from typing import Final

from platform_core.json_utils import JSONTypeError, JSONValue, require_str
from typing_extensions import TypedDict

from fleet.contracts.source import decode_path

#: A Dockerfile stage name as BuildKit accepts it after ``AS``.
TARGET_PATTERN: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


class DockerStage(TypedDict):
    """One Dockerfile stage a project's suites build.

    Attributes:
        dockerfile: The Dockerfile's path in the project's repository.
        target: The stage's name, as ``docker build --target`` takes it.
    """

    dockerfile: str
    target: str


def decode_docker_stage(value: JSONValue, *, field: str) -> DockerStage:
    """Decode one declared stage.

    Args:
        value: The array element.
        field: The key it came from, for the message.

    Returns:
        The stage.

    Raises:
        JSONTypeError: If the element is not an object, a field is missing,
            the path names the repository root or leaves it, or the target
            is no stage name.
    """
    if not isinstance(value, dict):
        raise JSONTypeError(f"{field} must be an object, got {type(value).__name__}")
    dockerfile = decode_path(require_str(value, "dockerfile"), field=f"{field}.dockerfile")
    if dockerfile == "":
        raise JSONTypeError(f"{field}.dockerfile must name a file, not the repository root")
    target = require_str(value, "target")
    if TARGET_PATTERN.fullmatch(target) is None:
        raise JSONTypeError(
            f"{field}.target must be a stage name matching {TARGET_PATTERN.pattern}, got {target!r}"
        )
    return DockerStage(dockerfile=dockerfile, target=target)


def decode_docker_stages(value: JSONValue) -> tuple[DockerStage, ...]:
    """Decode a project's optional ``docker_stages``.

    Args:
        value: The key's value, or None when the key is absent.

    Returns:
        The stages in declared order; empty when the key is absent.

    Raises:
        JSONTypeError: If the value is not a list, an element is refused as
            :func:`decode_docker_stage` describes, or one stage is named
            twice, which would build it twice before every check.
    """
    if value is None:
        return ()
    field = "project.docker_stages"
    if not isinstance(value, list):
        raise JSONTypeError(f"{field} must be a list of stages, got {type(value).__name__}")
    stages: list[DockerStage] = []
    for index, element in enumerate(value):
        stage = decode_docker_stage(element, field=f"{field}[{index}]")
        if stage in stages:
            raise JSONTypeError(
                f"{field}[{index}] repeats {stage['dockerfile']} --target {stage['target']}"
            )
        stages.append(stage)
    return tuple(stages)


def encode_docker_stages(stages: tuple[DockerStage, ...]) -> list[JSONValue]:
    """Encode the stages as the registry declares them.

    Args:
        stages: The decoded stages.

    Returns:
        One object per stage, in order.
    """
    return [{"dockerfile": stage["dockerfile"], "target": stage["target"]} for stage in stages]


__all__ = [
    "TARGET_PATTERN",
    "DockerStage",
    "decode_docker_stage",
    "decode_docker_stages",
    "encode_docker_stages",
]
