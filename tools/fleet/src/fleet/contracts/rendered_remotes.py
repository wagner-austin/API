"""The repositories that declare their fleet projects in their own folders.

MCPs board task bdb69009. MCPs renders each service manifest's fleet block,
and osrs-lab each module's ``fleet.json``, into
``scripts/fleet/fleet-projects.json`` at every commit, and a check of theirs
carries its row from there as its project spec, so this registry holds no
file for those projects. Two readers have no queued job to carry a row: the
hub's main-history pass, which reads every repository the fleet checks
(:func:`fleet.core.main_history.source_remotes`), and a host target's run
(:func:`fleet.core.spec_plans.rendered_plan`). Each reads the repository's
remote here, the workspace's ``rendered_remotes``.
"""

from __future__ import annotations

from platform_core.json_utils import JSONObject, JSONTypeError

from fleet.contracts.source import decode_remote

#: The workspace key.
FIELD = "rendered_remotes"


def decode_rendered_remotes(value: JSONObject) -> tuple[str, ...]:
    """Read the remotes of the repositories that render their own projects.

    Args:
        value: The workspace object.

    Returns:
        Each remote, in declaration order.

    Raises:
        JSONTypeError: If the key is absent, it is not a list of remotes in
            :data:`fleet.contracts.source.REMOTE_PATTERN`'s grammar, or a
            remote repeats.
    """
    declared = value.get(FIELD)
    if not isinstance(declared, list):
        raise JSONTypeError(
            f"workspace must declare {FIELD}, the remotes of the repositories whose commits "
            "render their own fleet projects; [] says every project is a registry file"
        )
    remotes: list[str] = []
    for item in declared:
        if not isinstance(item, str):
            raise JSONTypeError(f"{FIELD} must hold remotes, got {item!r}")
        remote = decode_remote(item, field=FIELD)
        if remote in remotes:
            raise JSONTypeError(f"{FIELD} names {remote} twice")
        remotes.append(remote)
    return tuple(remotes)


__all__ = ["FIELD", "decode_rendered_remotes"]
