"""What share of a machine somebody else is sitting at we are entitled to.

THE DIFFERENCE FROM ITS HPC3 SIBLING, because the two look alike and are not.
:mod:`hpc3.contracts.budget` caps our share of a cluster 102 other people use,
in GPU-hours and service units -- quantities a scheduler bills and an operator
never feels. Here the other user is one person, at the keyboard, and what they
feel is the machine becoming unusable. So nothing here is denominated in time
or money. Every cap is an instantaneous resource the owner would notice losing.

WHY MEMORY IS THE CAP AND CORES ARE ONLY A CEILING. ``pytest -n auto`` spawns
one worker per core and in the torch projects every worker RESERVES about
1.1 GB of commit on import, while its working set stays at a few megabytes.
Task Manager therefore shows a harmless-looking run holding tens of gigabytes.
Measured on two nodes on 2026-09-04:

* ``austinpc``: two overlapping suites left 66 processes holding 77.9 GB of
  commit with an aggregate CPU delta of 0.016 s over 5 s -- doing nothing, and
  leaving 22 GB of 179 GB free. Nothing else on the box could run.
* ``sedona``: 20 logical cores and 11.4 GB of free RAM. ``-n auto`` there asks
  for roughly 22 GB and would wedge the same way on a smaller machine.

A dispatcher that chose its worker count from the core count would have
reproduced the first incident on the second node. So :func:`admissible_workers`
divides memory and lets cores bound the answer, never the other way round.
"""

from __future__ import annotations

from platform_core.json_utils import (
    JSONObject,
    JSONTypeError,
    JSONValue,
    optional_int,
    require_bool,
    require_float,
    require_int,
)
from typing_extensions import TypedDict


class NodeBudget(TypedDict):
    """Instantaneous caps on what a dispatch may take from one node.

    Attributes:
        reserved_cores: Logical cores left for whoever is using the machine.
            Subtracted from the node's total before any worker count is
            computed, so a dispatch cannot take the last core. This is the
            cap with no cluster analogue at all: Slurm never has to leave a
            core for the person sitting at the node.
        reserved_ram_gb: Gigabytes of physical memory left alone, for the same
            reason and measured the same way.
        worker_ram_gb: Memory to assume each test worker will hold. Declared
            rather than measured, because it has to be known BEFORE the
            workers exist -- and a projection that guessed low is exactly how
            a box ends up holding 77.9 GB. ~1.1 GB is the measured figure for
            a worker that imports torch; a project whose suite does not is
            entitled to declare less and get more workers.
        max_disk_gb: Gigabytes the staged working trees may occupy in total.
            Counted because the first dispatch to a node is a cold stage of a
            whole monorepo, and a node that fills its system drive is a node
            its owner has to fix by hand.
        checks_at_once: How many budgeted checks the machine's CPUs carry at
            once, across every runner identity it has, or None where the
            cores pool alone bounds them. Declared from a measurement,
            because a check's install, build and lint phases run wider than
            its test workers, so the pool's worker count does not say what
            two checks cost together. Measured 2026-10-08 on serendipity
            (8 cores, 4 reserved; MCPs board task a85ef09e): a 2-worker
            check of a since-retired MCPs package took 162 s alone (build
            48.8 s, suite 109.5 s) and 306 s beside
            MCPs/execution-elevated with 2 + 2 workers inside the pool's 4
            (build 73.7 s, suite 195.6 s), over its 300 s budget.
        pinned_checks_only: Whether the node checks only the projects pinned
            to it, leaving every other project to the nodes whose own work
            leaves a check its margin. Declared for diphtheria (MCPs board
            task d577036f), which runs the production stack: in the 7 days to
            2026-10-18 it ran 10 of its 341 checks past the 300 s budget with
            their tests passing, against 3 of about 1,500 on the other nodes,
            meeting transcription running beside 85 percent of its large
            suites inside its reserved cores at CPU pressure of 2 to 4
            percent. Given 3 workers there on 2026-10-18, MCPs/watcher,
            doc-extract-api and mcp-shared took 192 s, 270 s and 302 s
            against their 218 s, 205 s and 244 s averages at 2, so no grant
            buys the margin back.
    """

    reserved_cores: int
    reserved_ram_gb: float
    worker_ram_gb: float
    max_disk_gb: float
    checks_at_once: int | None
    pinned_checks_only: bool


def admissible_workers(
    budget: NodeBudget, *, logical_cores: int, free_ram_gb: float, worker_cores: int
) -> int:
    """How many test workers this node can hold right now.

    MEMORY DIVIDES, CORES BOUND. The count is what the free memory affords
    after the owner's reservation, then clipped to the workers the cores left
    after theirs hold. Doing it the other way -- cores, clipped by memory --
    reads the same and is not: it makes the core count the number a caller
    sees when memory is plentiful, and the whole point is that memory is the
    quantity that ran out.

    Returns zero rather than raising. Zero is a real answer that
    :mod:`fleet.core.capacity` turns into a refusal naming a node with room;
    raising here would make "this node is busy" indistinguishable from "this
    budget is malformed", which is a decode-time question and already
    answered by :func:`decode_node_budget`.

    Args:
        budget: The node's declared caps.
        logical_cores: The node's total logical processors.
        free_ram_gb: Physical memory free on the node right now.
        worker_cores: The cores one worker occupies, the project's
            :attr:`~fleet.contracts.project.ProjectConfig.worker_cores`.

    Returns:
        Workers the node can take, at least zero.
    """
    spare_ram = free_ram_gb - budget["reserved_ram_gb"]
    spare_cores = logical_cores - budget["reserved_cores"]
    if spare_ram <= 0.0 or spare_cores <= 0:
        return 0
    return min(int(spare_ram / budget["worker_ram_gb"]), spare_cores // worker_cores)


def encode_node_budget(budget: NodeBudget) -> JSONObject:
    """Encode a node's caps.

    Args:
        budget: The budget to encode.

    Returns:
        JSON-serialisable mapping carrying every field.
    """
    return {
        "reserved_cores": budget["reserved_cores"],
        "reserved_ram_gb": budget["reserved_ram_gb"],
        "worker_ram_gb": budget["worker_ram_gb"],
        "max_disk_gb": budget["max_disk_gb"],
        "checks_at_once": budget["checks_at_once"],
        "pinned_checks_only": budget["pinned_checks_only"],
    }


def decode_node_budget(value: JSONValue) -> NodeBudget:
    """Decode and validate a node's caps.

    Args:
        value: Value produced by the JSON loader.

    Returns:
        The validated budget.

    Raises:
        JSONTypeError: If the value is not an object, a field is missing or
            mistyped, or a field holds a number that cannot describe a
            machine. ``worker_ram_gb`` must be positive because it is a
            divisor and a zero would make every node look infinite; the
            reservations must not be negative because a negative reservation
            reads as permission to take more than the machine has, which is
            the opposite of what this file is for.
    """
    if not isinstance(value, dict):
        raise JSONTypeError(f"node budget must be a JSON object, got {type(value).__name__}")
    worker_ram_gb = require_float(value, "worker_ram_gb")
    if worker_ram_gb <= 0.0:
        raise JSONTypeError(
            f"worker_ram_gb must be positive, got {worker_ram_gb}; it divides free memory to "
            "give a worker count, and a zero would report every node as having room for "
            "unlimited workers"
        )
    reserved_cores = require_int(value, "reserved_cores")
    reserved_ram_gb = require_float(value, "reserved_ram_gb")
    if reserved_cores < 0 or reserved_ram_gb < 0.0:
        raise JSONTypeError(
            f"reservations must not be negative, got reserved_cores={reserved_cores} and "
            f"reserved_ram_gb={reserved_ram_gb}; a negative reservation reads as permission "
            "to take more of the machine than it has"
        )
    max_disk_gb = require_float(value, "max_disk_gb")
    if max_disk_gb <= 0.0:
        raise JSONTypeError(f"max_disk_gb must be positive, got {max_disk_gb}")
    return NodeBudget(
        reserved_cores=reserved_cores,
        reserved_ram_gb=reserved_ram_gb,
        worker_ram_gb=worker_ram_gb,
        max_disk_gb=max_disk_gb,
        checks_at_once=_decode_checks_at_once(value),
        pinned_checks_only=require_bool(value, "pinned_checks_only"),
    )


def _decode_checks_at_once(value: JSONObject) -> int | None:
    """Read how many budgeted checks a node's CPUs carry at once.

    Args:
        value: The budget's declaration.

    Returns:
        The count, or None where the cores pool alone bounds them.

    Raises:
        JSONTypeError: If the key is absent, so a node nobody measured reads
            the same as one measured to need no cap, or holds a count under
            one, which would let the node take no check at all.
    """
    if "checks_at_once" not in value:
        raise JSONTypeError(
            "node budget must declare 'checks_at_once': how many budgeted checks the node's "
            "CPUs carry at once across its runners, measured, or null where the cores pool "
            "alone bounds them"
        )
    checks_at_once = optional_int(value, "checks_at_once")
    if checks_at_once is not None and checks_at_once < 1:
        raise JSONTypeError(
            f"checks_at_once must be at least 1 or null, got {checks_at_once}; a node that "
            "carries no check is held in its registry/machines file instead"
        )
    return checks_at_once


__all__ = [
    "NodeBudget",
    "admissible_workers",
    "decode_node_budget",
    "encode_node_budget",
]
