"""How wide a check runs while other checks wait for the node (MCPs board task d8716b63).

WHY. :func:`fleet.core.capacity.job_ceiling` grants one check up to half
the cores its node's owner leaves, so a node holds about two checks however
many wait. More width buys a check little: over the 7 days to
2026-12-10T05:32Z (fleet_dispatch_jobs, passed and failed checks that ran,
not reused), the median seconds at 4, 7 and 9 workers were 67, 65 and 63 for
MCPs/wiki-mcp, 52, 55 and 56 for MCPs/taskboard-mcp, 44, 50 and 45 for
MCPs/document-vault and 139, 122 and 113 for MCPs/packages/db. While a
second check waits in the queue, the cores a wide grant holds would run it.

SO A CHECK RUNS NARROW WHILE ANOTHER WAITS. When the queue holds another
check the node fits now, besides the one its claim takes, the runner offers
and grants each project at most :data:`NARROW_WORKERS`, or the project's
declared minimum when that is larger; with none waiting it grants
:func:`~fleet.core.capacity.job_ceiling` as before. A project whose runs at
the narrow width miss its budget declares a minimum that keeps it where its
runs pass, in its registry row: of every project with 10 or more such runs
in that window, only osrs-lab/observer did, 4 of 21 over at four workers and
1 of 25 at five, so it declares five. A node that carries one check at once
is never narrowed, since no second check can come.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Final

from fleet.contracts.dispatch import DispatchJob, claim_key
from fleet.contracts.node import NodeConfig
from fleet.contracts.project import ProjectConfig
from fleet.contracts.tags import NodeTag

#: The most workers a check is granted while another check waits for its
#: node. The medians above flatten from 4 workers up for most projects.
NARROW_WORKERS: Final = 4


def claimable(
    jobs: Sequence[DispatchJob], *, fits: Collection[str], tags: frozenset[NodeTag]
) -> tuple[DispatchJob, ...]:
    """The queued jobs a node could take now: projects it fits, tags it carries.

    Args:
        jobs: Queued jobs naming this node or none.
        fits: The claim keys the node could launch now: project names, and
            the digests of the project specs it fits (MCPs board task 30ca8546).
        tags: The tags its runner claims with.

    Returns:
        Those jobs, matched by :func:`fleet.contracts.dispatch.claim_key` as
        the queue matches them, in listing order.
    """
    return tuple(
        job
        for job in jobs
        if claim_key(job) in fits and frozenset(job["required_tags"]).issubset(tags)
    )


def waiting(jobs: Sequence[DispatchJob], *, fits: Collection[str], tags: frozenset[NodeTag]) -> int:
    """How many checks the node could take would still wait once its claim takes one.

    Args:
        jobs: Queued jobs naming this node or none.
        fits: The claim keys the node could launch now, as :func:`claimable`.
        tags: The tags its runner claims with.

    Returns:
        One fewer than the :func:`claimable` jobs, never below 0.
    """
    return max(len(claimable(jobs, fits=fits, tags=tags)) - 1, 0)


def narrowed(node: NodeConfig, project: ProjectConfig, workers: int, *, others: int) -> int:
    """The workers a check is granted, given how many other checks wait for its node.

    Args:
        node: The node's declaration.
        project: The project the grant is for.
        workers: What :func:`fleet.core.capacity.assess` grants it.
        others: How many other checks the node could take wait (:func:`waiting`).

    Returns:
        ``workers`` when none waits or the node carries one check at once;
        otherwise at most :data:`NARROW_WORKERS`, or the project's minimum
        when that is larger.
    """
    if others == 0 or node["budget"]["checks_at_once"] == 1:
        return workers
    return min(workers, max(project["minimum_workers"], NARROW_WORKERS))


__all__ = ["NARROW_WORKERS", "claimable", "narrowed", "waiting"]
