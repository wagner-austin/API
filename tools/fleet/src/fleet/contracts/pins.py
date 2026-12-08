"""The workspace's checks on a project that names its node (MCPs board tasks bf7a9460, f19d66a5).

A project may name the one node it runs on (``ProjectConfig.node``), for a
suite that reads what only that host holds: MCPs' served lanes compare what
one host's own search container serves on 127.0.0.1:8090 with the commit's
files. :func:`fleet.core.capacity.assess` refuses the project on every other
node by matching the pin against the weighing node's host, so the name must
be a node the workspace declares; anything else would be refused by every
node and wait for one that never claims it. A node's host is its machine
file's name (:mod:`fleet.contracts.machine`), so a declared pin always
matches its host.
"""

from __future__ import annotations

from platform_core.json_utils import JSONTypeError

from fleet.contracts.node import NodeConfig
from fleet.contracts.project import ProjectConfig


def check_pinned_nodes(
    projects: dict[str, ProjectConfig], nodes: dict[str, NodeConfig]
) -> dict[str, ProjectConfig]:
    """Refuse a project naming a node the workspace cannot match.

    A project names a node in two places: its pin, and the node its host
    target runs on (:mod:`fleet.contracts.host_target`, MCPs board task
    57791f39). Each must be a declared node, or the work it names runs
    nowhere.

    Args:
        projects: The decoded projects.
        nodes: The decoded nodes.

    Returns:
        ``projects``, unchanged.

    Raises:
        JSONTypeError: Naming the project, which declaration names the
            node, and the node, when it is not a declared node.
    """
    for path, project in sorted(projects.items()):
        host_target = project["host_target"]
        named = (
            ("is pinned to", project["node"], "no runner would ever claim it"),
            (
                "runs its host target on",
                None if host_target is None else host_target["node"],
                "no host could run it",
            ),
        )
        for declared_as, node, consequence in named:
            if node is not None and node not in nodes:
                raise JSONTypeError(
                    f"project {path} {declared_as} node {node!r}, which the workspace does not "
                    f"declare (it declares {', '.join(sorted(nodes))}); {consequence}"
                )
    return projects


__all__ = ["check_pinned_nodes"]
