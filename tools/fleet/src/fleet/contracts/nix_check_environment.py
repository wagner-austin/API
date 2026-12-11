"""Optional Nix check environment declared by a registered fleet project (MCPs task f66a394d).

A project whose check runs inside a custom Nix environment (such as coax-drone's
``freecad-check.nix``) declares its repo-relative ``.nix`` expression path here.
MCPs' ``nix-cache-push-projects`` reads this field from the registry to build
and sign the environment once on the control hub and retain it under
``project-environments/<project>`` across MCPs revision prunes.
"""

from __future__ import annotations

from pathlib import PurePosixPath

from platform_core.json_utils import JSONTypeError, JSONValue

from fleet.contracts.tags import NodeTag


def decode_nix_check_environment(
    value: JSONValue, *, reads_host: bool, required_tags: tuple[NodeTag, ...]
) -> str | None:
    """Decode and validate a project's optional ``nix_check_environment``.

    Args:
        value: The key's value, or None when absent or null.
        reads_host: Whether the project declares ``reads_host``.
        required_tags: The project's declared ``required_tags``.

    Returns:
        Normalized repo-relative ``.nix`` path, or None.

    Raises:
        JSONTypeError: When the value is not a valid repo-relative ``.nix``
            path or is declared beside ``reads_host`` or the ``gpu`` tag.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise JSONTypeError(
            f"project.nix_check_environment must be a string or null, got {type(value).__name__}"
        )
    pure = PurePosixPath(value)
    if (
        not value
        or pure.is_absolute()
        or any(part in ("", ".", "..") for part in pure.parts)
        or not value.endswith(".nix")
    ):
        raise JSONTypeError(
            f"project.nix_check_environment must be a repo-relative .nix file path without '..', "
            f"got {value!r}"
        )
    if reads_host:
        raise JSONTypeError(
            "project.nix_check_environment must not be declared beside reads_host: "
            "host-reading checks are never prebuilt into the fleet Nix cache"
        )
    if NodeTag.GPU in required_tags:
        raise JSONTypeError(
            "project.nix_check_environment must not be declared beside the gpu tag: "
            "GPU-bound environments are never prebuilt generically on the hub"
        )
    return pure.as_posix()


__all__ = ["decode_nix_check_environment"]
