"""The production registry admits one check at a time where two were measured over budget.

A check runs wider than its test workers (lint, type checks, a build), so on
these nodes a second check fits the core pool and still pushes both past the
300 s budget. Each node's ``checks_at_once`` was set after that was measured:

- diphtheria, MCPs board task 18816b8f: the shared-library suite took 188 s
  alone and 410 s beside another check.
- serendipity, MCPs board task a85ef09e: two checks inside the pool's 4 cores
  pushed a 2-worker check from 162 s to 306 s on Windows. Its reimage to
  Ubuntu on 2026-10-20 (MCPs board task ac5e8a88) kept the same 4 physical
  cores, so the Linux worker it was provisioned as (MCPs board task 632b0802)
  keeps the bound until a check measured there says otherwise.
- lenovold, MCPs board task 6747753b: no second check was run there. It was
  provisioned as a Linux worker on 2026-10-21 with 2 physical cores (an
  i5-5200U, 4 threads), so its pool of 2 is half of serendipity's 4, where
  two checks were measured over budget. It takes one check at a time from its
  first dispatch, and that holds until a check measured there says otherwise.
  Its first job, a since-retired package's check (fleet job 1b910743), took 307 s of 300
  alone while its firmware's 65 C passive trip clamped the processor; with
  that trip moved to 85 C the same check took 165 s (MCPs board task
  5e59a3ae), and the bound stays. It does not take MCPs/mcp-shared at all
  (MCPs board task c2f29d21): at the 2 workers its cores afford, that check
  took 354 s of 300 there with every test passing (fleet job 7912af42: lint
  80 s, vitest 271 s), against 140 s at 3 workers on serendipity (97af0de3),
  so the suite declares a minimum of 3 workers and lenovold refuses it. Nor
  MCPs/execution-deploy (MCPs board task 21eda18b): fleet job f50bb675 ran it
  425 s of 300 there with every test passing, 305 s of them in mcp-proxy's
  Keycloak twin, whose two files run side by side, each with its own
  Keycloak and chromium and up to 5 cases at once. The twin took 59 to 61 s
  on lacrymal and sedona, 99 s on serendipity and 130 s on lavender, so the
  suite declares the 3 cores it runs on as 3 workers of 1.5 GB, its 4.5 GB
  unchanged, and lenovold's 2 refuse it. Nor MCPs/packages/db (MCPs board
  task 0a73ae23): its 14 checks there in the 3 days to 2026-10-24 took 193 to
  303 s of 300 at 2 workers, the last (fleet job 1f26ee54) over budget with
  all 5560 tests passing, against 92 to 139 s at 3 workers on serendipity and
  at most 166 s on every other node, so the suite declares a minimum of 3
  workers at the 0.5 GB each it ran with at that minimum from 2026-10-18's
  0da4b008e to cc032e9a9, and lenovold refuses it. Nor MCPs/execution-linux
  (MCPs board task 3828dbf5): at the minimum of 1 it declared, lenovold
  granted it 1 worker, and its five checks there from 2026-10-24T17:07Z
  took 316 to 331 s of 300 with every test passing (fleet job 2e64be23: lint
  and setup 30 s, vitest 297 s), against 129 to 200 s on every other node,
  168 s at serendipity's 3 workers, so the suite declares a minimum of 3
  workers at its 0.5 GB each, which every other linux node already granted
  it, and lenovold refuses it. Nor libs/covenant_ml (MCPs board task
  972ea464): at the minimum of 2 it declared, its check phase took 744 s and
  712 s of 300 at lenovold's 2 workers with all 5653 tests passing (fleet
  jobs f9e460f3 and 663ecf03), and 294 s at 2 on a busy colossus (6cbd499d),
  against 202 to 287 s at 4 workers on colossus and lavender and 106 to
  163 s at 7 and 8 on sedona and lacrymal, so the suite declares a minimum
  of 4, the fewest a measured run fitted the budget at, and lenovold
  refuses it. Nor MCPs/packages/claude-hooks-linux (MCPs board task
  fd0a92fe): the hooks tag stopped asking for a route file only lacrymal
  held, so lenovold took the lane for the first time on 2026-12-04, at the
  2 workers its cores afford against the minimum of 2 the lane declared,
  and fleet job 7f08690b was stopped at 301 s of 300 (install 5 s,
  workspace build 115 s, test database 8 s, setup 39 s, its tests still
  running 132 s later), against 105 s for the whole lane at 4 workers on
  colossus the same hour (fleet job 8c19d13b, 165 tests passing). So the
  suite declares a minimum of 4, the width it was measured inside the
  budget at, and lenovold refuses it.
lavender-wsl carried a fourth bound (MCPs board task 30dba6d7: MCPs/mcp-shared
took 130 s alone and 305 s beside two other checks on 2026-10-16) until it
went with lavender's reimage to Ubuntu on 2026-10-19 (MCPs board task
1e9ab738), and loki a fifth (MCPs board task f6c2451a:
MCPs/packages/session-audit at 350 s and corvis-stick both crossed the
budget, run side by side on 2026-10-09) until it left the roster on
2026-10-25 to be reinstalled as NixOS (board task e705f08c).

diphtheria also checks only the projects pinned to it (MCPs board task
d577036f): one check at a time, it still ran 10 of its 341 checks in the 7
days to 2026-10-18 past the budget with their tests passing, beside the
production stack, against 3 of about 1,500 on the other nodes.

demure carried both from 2026-10-24 (MCPs board task c036582e), when the
corvis stack moved onto it from diphtheria and the operator said "cuz
diptheria is too small. so demure*will be dedicated as the server pc. not a
worker." It carries neither since MCPs board task 843ed108: the operator,
2026-12-08, "also, can we allcoate more of demure i  the mean time to spedd
up overall development ?", and its stack measured 2.76 busy cores in its
busiest hour of 2026-12-07 against the 20 of 24 it reserved. Its role is
still server, and its budget leaves the stack 8 cores and 12 GB beyond
MemAvailable while it takes any check its tags fit, beside the five pinned
to it: MCPs/execution-served-demure, whose case reads its provisioning as the
stack host, MCPs/execution-deployed-demure (MCPs board task 43fa3a6c),
whose case reads the deploy that migrates and keeps the database it hosts,
MCPs/execution-egress-demure (MCPs board task b8230060), whose case
reaches an upstream from inside the stack's own containers, and the two
phone lanes, MCPs/phone-device-execution and MCPs/phone-release-execution
(MCPs board task 8d045e38), which drive the USB Pixel and the phone service
of the devices duty it holds.

MCPs/fleet-nixos, the fleet's NixOS flake, names no node and requires the
``nixos-test`` tool tag (MCPs board task 3268afdf): its checks build every
Linux worker configuration and boot one in a VM, which needs nix, a usable
/dev/kvm and the kvm and nixos-test system features, and a node's toolchain
probe finds those each tick. It was pinned to loki from 2026-10-28 (MCPs
board task 3d7a9b7d), loki then being the one dispatching NixOS worker with
kvm; by 2026-11-03 three more qualified while every flake check still
waited for loki, a laptop running them on battery. Every pool worker whose
probe finds the tag and whose owner leaves it the 8 cores the flake's one
worker occupies takes it (MCPs board task 51e3eac5), and the stack hosts
still refuse it unpinned. The 8 is measured: the worker is a nix daemon whose
max-jobs is the node's dispatch share, and in its flushed cold run on
lavender (fleet job 46eb328f, 2026-11-05) it built through all 8 of that
share, 1463.8 CPU-s of its own in 305 s, beside 386.5 CPU-s of two checks
placed into the same share because it was charged one core. Its need, 1463.8
CPU-s over the 300 s budget, is 4.9 cores averaged and the whole share at
its peak, so it is charged the share lavender has. Every node it can still
be placed on keeps it: its jobs finished on loki, lavender and lacrymal, and
serendipity, which started one (fleet job d7e8bd84) under the 8 GB
declaration, has held no worker of it since the declaration became 16 GB.

MCPs/execution-deploy and MCPs/mcp-shared are charged 2 cores a worker,
whose measurements and lavender's admission of them are
``test_shipped_worker_cores.py``'s.

Admission is exercised against the shipped registry, so removing a node's
bound restores the second admission that was measured, and a node gaining or
losing one is a change this file has to be told about.
"""

from __future__ import annotations

import pytest
from platform_core.errors import FleetErrorCode

from fleet.contracts.budget import NodeBudget, admissible_workers
from fleet.contracts.machine import MachineRole
from fleet.contracts.node import LiveLoad
from fleet.contracts.tags import TOOL_TAG, NodeTag, missing_tags, node_tags
from fleet.core.capacity import assess
from tests._registry import idle_state, shipped_workspace

#: Each bounded node, a project it checks, and the workers it grants that
#: project alone: every core its owner leaves, since a node that carries one
#: check at once has no second run to keep half for (MCPs board task
#: b96f9da1), with memory to spare at 24 GB free. diphtheria unpinned from
#: its legacy stack-host reservation under MCPs board task 35b7a44b and leaves
#: 6 of its 8 cores (matching serendipity).
#: serendipity leaves its owner only the operating system's 2 cores since
#: MCPs board task e447de72 (the operator, 2026-10-19: "i dont uze amt kf rhe
#: pcs perosnally rhwyre all workers"), so 6 cores are left to the fleet.
#: lenovold keeps the same 2 of its 4, which a declared minimum of 2 workers
#: takes whole (MCPs board task 6747753b): a since-retired package's until
#: it was retired, now MCPs/netfile-mcp's, whose row declares the same 0.5 GB, 2
#: workers and cxx tag (MCPs board task ed6b7418).
BOUNDED_GRANTS = {
    "diphtheria": ("MCPs/execution-served-diphtheria", 6),
    "lenovold": ("MCPs/kvm-mcp", 2),
    "serendipity": ("MCPs/mcp-shared", 3),
}

#: The run MCPs/fleet-nixos's registry row names beside its worker_cores 8.
FLAKE_CORES_MEASUREMENT = (
    "Fleet job dd26deef (MCPs d1cb13fc3, registry b082d2681, lavender's nix store flushed, "
    "2026-11-05) ran this check's cold build in 268 s with nothing else placed on lavender, and "
    "its verdict line records dispatch=1360s/268s: the CPU-seconds of lavender's 8-core "
    "dispatch share, which holds the check's unit and its nix daemon. That is 5.1 cores "
    "averaged over the run, within 8. Its one worker is the nix daemon, whose max-jobs is the "
    "node's dispatch share and whose build gate fills it, so it is charged lavender's whole "
    "share, 8. Charged one core, fleet job 46eb328f shared that share with two checks the fleet "
    "placed beside it, a sampled 386.5 CPU-s beside its own 1463.8, and took 306 s (MCPs board "
    "task 51e3eac5)."
)

#: The suites that need diphtheria's production stack or read what only it
#: holds, each pinned there, so it checks them and nothing else.
DIPHTHERIA_PINNED = (
    "MCPs/execution-served-diphtheria",
)


def test_the_measured_nodes_are_the_bounded_ones() -> None:
    bounds = {
        name: node["budget"]["checks_at_once"]
        for name, node in shipped_workspace()["nodes"].items()
        if node["budget"]["checks_at_once"] is not None
    }

    assert bounds == {"diphtheria": 1, "lenovold": 1, "serendipity": 1}


@pytest.mark.parametrize(("name", "measured"), sorted(BOUNDED_GRANTS.items()))
def test_a_bounded_node_waits_for_the_whole_check_to_end(
    name: str, measured: tuple[str, int]
) -> None:
    project_name, grant = measured
    workspace = shipped_workspace()
    node = workspace["nodes"][name]
    project = workspace["projects"][project_name]
    state = idle_state(node)
    assert assess(node, state, project, node_tags(node)) == {
        "workers": grant,
        "code": None,
        "reason": "",
    }

    state["live"] = LiveLoad(runs=1, workers=grant, cores=grant, ram_gb=1.0)
    refused = assess(node, state, project, node_tags(node))
    assert refused["workers"] == 0
    assert refused["code"] == FleetErrorCode.NODE_OWNER_RESERVED
    assert "1 budgeted check(s) at once" in refused["reason"]
    assert "1 are live or launching" in refused["reason"]

    state["live"] = LiveLoad(runs=0, workers=0, cores=0, ram_gb=0.0)
    assert assess(node, state, project, node_tags(node)) == {
        "workers": grant,
        "code": None,
        "reason": "",
    }


#: The suites lenovold refuses, each measured over the budget there with
#: every test passing (the module docstring), and each declaring a minimum
#: its 2 spare cores cannot afford: 3 workers, or
#: MCPs/packages/claude-hooks-linux's 4, the fewest each was measured inside
#: the budget at. libs/covenant_ml's row, also 4, left with API's ML research
#: on 2026-12-08 (MCPs board task 067cc19d). Every other node carrying its
#: tags admits it, demure too
#: since MCPs board task 843ed108 (it checks only its pinned suites no
#: longer). demure carries no testdb tag, so MCPs/packages/db never reaches it, and no docker
#: tag since MCPs board task ae130923 (it has no rootless execdocker lane), so
#: neither does MCPs/execution-deploy, and no netns tag since MCPs board task
#: 61983278 (it has no rootlesskit), so neither does MCPs/mcp-shared. Each
#: suite's row also names the workers lenovold's 2 spare cores afford it, the
#: minimum it declares and the workers serendipity's 6 grant it: one core
#: each, but 2 each for
#: MCPs/execution-deploy, whose workers' containers run in the dispatch share
#: (MCPs board task 34a9877f), and for MCPs/mcp-shared, whose workers' PDF
#: parsing and browsers do (MCPs board task 5cd7f739), each the registry row's
#: worker_cores_measurement.
LENOVOLD_REFUSED = {
    "MCPs/execution-deploy": (1, 3, 3),
    "MCPs/execution-linux": (2, 3, 7),
    "MCPs/mcp-shared": (1, 3, 3),
    "MCPs/packages/db": (2, 3, 7),
    "MCPs/packages/claude-hooks-linux": (2, 4, 7),
}


@pytest.mark.parametrize(("project_name", "measured"), sorted(LENOVOLD_REFUSED.items()))
def test_lenovold_refuses_the_suite_and_no_other_node_carrying_its_tags_does(
    project_name: str, measured: tuple[int, int, int]
) -> None:
    afforded, minimum, granted = measured
    workspace = shipped_workspace()
    project = workspace["projects"][project_name]
    lenovold = workspace["nodes"]["lenovold"]
    # The tool tags the suite requires, carried by every node here as its
    # toolchain probe answers them: no declaration holds a tool tag, and
    # MCPs/packages/claude-hooks-linux's hooks was found on lenovold once
    # the tag stopped asking for a route file (fleet job 7f08690b ran
    # there), so the refusal read is the width, not a missing tag.
    found = frozenset(TOOL_TAG.values()) & frozenset(project["required_tags"])

    assert assess(lenovold, idle_state(lenovold), project, node_tags(lenovold) | found) == {
        "workers": 0,
        "code": FleetErrorCode.NODE_MEMORY_EXHAUSTED,
        "reason": (
            f"lenovold affords {afforded} worker(s) for a suite that declares a minimum of "
            f"{minimum}: "
            f"4 cores against 2 reserved, 24.0 GB free, {project['worker_ram_gb']} GB per "
            "worker, 1.5 GB reserved for the node's owner. Dispatching anyway would run a suite "
            "at a fraction of its workers until its own lease expired underneath it."
        ),
    }
    # serendipity leaves the fewest cores of the nodes that admit these
    # suites, 6; 3 is the smallest minimum lenovold's 2 cores refuse, and
    # MCPs/packages/claude-hooks-linux declares 4 for its own measurement; serendipity, which
    # carries one check at once, grants every worker its 6 cores hold (MCPs
    # board task b96f9da1), at the cores each worker is charged.
    serendipity = workspace["nodes"]["serendipity"]
    serendipity_tags = node_tags(serendipity) | found
    assert assess(serendipity, idle_state(serendipity), project, serendipity_tags) == {
        "workers": granted,
        "code": None,
        "reason": "",
    }
    # Every other enabled pool node carrying the suite's tags admits it, read by
    # property rather than by each node's worker count: a netboot reimage
    # rewrites a worker's roster file with what its provision measured (MCPs
    # board task 9fa23d42), and it should fail here only if it makes that
    # node refuse. demure, the stack host, admits them too since it shares
    # what its stack leaves (MCPs board task 843ed108), while lacrymal, the
    # hub, checks only its pinned suites (MCPs board task bab57258). lenovold's
    # own refusal is the first assertion, read whether or
    # not its dispatch is held: a held node decodes not enabled (MCPs board
    # task 73417df8 held it for its NixOS reinstall).
    refused = {
        name: verdict["code"]
        for name, node in workspace["nodes"].items()
        if name != "lenovold"
        and node["enabled"]
        and not node["budget"]["pinned_checks_only"]
        and not missing_tags(node_tags(node) | found, project["required_tags"])
        for verdict in (assess(node, idle_state(node), project, node_tags(node) | found),)
        if verdict["code"] is not None
    }
    assert refused == {}


def test_every_hub_checks_only_its_pinned_projects() -> None:
    """MCPs board task bab57258: a hub claims no ordinary check and keeps its pinned lanes."""
    workspace = shipped_workspace()
    hubs = {
        name
        for name, machine in workspace["machines"].items()
        if machine["role"] is MachineRole.HUB
    }
    declared = {
        name
        for name, node in workspace["nodes"].items()
        if node["budget"]["pinned_checks_only"]
    }

    assert hubs == {"lacrymal"}
    assert declared == hubs
    for hub_name in hubs:
        node = workspace["nodes"][hub_name]
        state = idle_state(node)
        admitted_pinned: list[str] = []
        for project_name, project in workspace["projects"].items():
            found = frozenset(TOOL_TAG.values()) & frozenset(project["required_tags"])
            verdict = assess(node, state, project, node_tags(node) | found)
            if project["node"] is None:
                assert verdict["code"] is FleetErrorCode.NODE_NOT_PINNED, project_name
            elif project["node"] == hub_name:
                assert verdict["code"] is None, project_name
                admitted_pinned.append(project_name)
        assert admitted_pinned


def test_demure_shares_what_its_stack_leaves() -> None:
    """MCPs board task 843ed108: the stack host takes any check its tags fit.

    Its budget leaves the stack 8 of 24 cores, its busiest 1-minute load
    (9.21 on 2026-12-07, the roster note's measurement) with no check
    discounted, now that its slices rank by CPUWeight instead of a hard
    quota (MCPs c55de61f94), and 12 GB beyond MemAvailable, so an idle demure
    with 24 GB free grants a 1-core suite the 10 workers 12 GB holds at
    1.1 GB each, fewer than the 16 cores left to dispatch, and still refuses
    what it cannot run: a suite pinned to another node, and one needing the
    test database it does not host.
    """
    workspace = shipped_workspace()
    node = workspace["nodes"]["demure"]
    machine = workspace["machines"]["demure"]

    def code(project_name: str) -> FleetErrorCode | None:
        project = workspace["projects"][project_name]
        return assess(node, idle_state(node), project, node_tags(node))["code"]

    assert machine["role"] is MachineRole.SERVER
    assert (node["budget"]["reserved_cores"], node["budget"]["reserved_ram_gb"]) == (8, 12.0)
    # Worked by hand: memory allows int(12 / 1.1) = 10 workers, cores 24 - 8 = 16.
    assert (
        admissible_workers(node["budget"], logical_cores=24, free_ram_gb=24.0, worker_cores=1) == 10
    )
    for project_name in (
        "MCPs/execution-deployed-demure",
        "MCPs/execution-egress-demure",
        "MCPs/execution-served-demure",
        "MCPs/execution-linux",
        "MCPs/mcp-shared-py",
        "MCPs/phone-device-execution",
        "MCPs/phone-release-execution",
    ):
        assert code(project_name) is None, project_name
    assert code("MCPs/execution-served-lacrymal") is FleetErrorCode.NODE_NOT_PINNED
    assert code("MCPs/packages/db") is FleetErrorCode.NODE_LACKS_TAG


@pytest.mark.parametrize(
    "project_name", ["MCPs/execution-served-lacrymal", "MCPs/execution-netboot-lacrymal"]
)
def test_a_lacrymal_lane_is_admitted_only_on_lacrymal(project_name: str) -> None:
    """The control served lane, and the netboot lane since the tailnet policy
    denied diphtheria its build's ssh to citrine (MCPs board task cbf5ac4e)."""
    workspace = shipped_workspace()
    project = workspace["projects"][project_name]
    codes = {
        name: assess(node, idle_state(node), project, node_tags(node))["code"]
        for name, node in workspace["nodes"].items()
    }
    assert codes == {
        **dict.fromkeys(workspace["nodes"], FleetErrorCode.NODE_NOT_PINNED),
        "lacrymal": None,
    }


def test_diphtheria_admits_general_pool_suites_and_its_pinned_suites() -> None:
    workspace = shipped_workspace()
    node = workspace["nodes"]["diphtheria"]
    taken = {
        name
        for name, project in workspace["projects"].items()
        if assess(node, idle_state(node), project, node_tags(node))["code"] is None
    }

    assert set(DIPHTHERIA_PINNED) <= taken
    for suite in (
        "MCPs/watcher",
        "MCPs/mcp-shared",
        "MCPs/packages/db",
        "MCPs/doc-extract-api",
        "MCPs/transcriber-api",
        "MCPs/pg-backup-sidecar",
    ):
        admitted = assess(node, idle_state(node), workspace["projects"][suite], node_tags(node))
        assert admitted["code"] is None
        assert admitted["workers"] >= workspace["projects"][suite]["minimum_workers"]


def test_any_pool_worker_whose_probe_found_nixos_test_checks_the_nixos_flake() -> None:
    """MCPs board task 3268afdf: the flake check names no node, only the tag."""
    workspace = shipped_workspace()
    project = workspace["projects"]["MCPs/fleet-nixos"]
    enabled = {name: node for name, node in workspace["nodes"].items() if node["enabled"]}
    pool = {name for name, node in enabled.items() if not node["budget"]["pinned_checks_only"]}

    assert project["node"] is None
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.NIXOS_TEST)
    carried = {NodeTag.NIXOS_TEST}
    with_tag = {
        name: assess(node, idle_state(node), project, node_tags(node) | carried)["code"]
        for name, node in enabled.items()
    }
    without_tag = {
        name: assess(node, idle_state(node), project, node_tags(node))["code"]
        for name, node in enabled.items()
    }

    # Every pool worker whose toolchain probe found the tag takes it when its
    # owner leaves the cores its one worker occupies, and a node declaring
    # pinned_checks_only (lacrymal, the hub, since MCPs board task bab57258)
    # refuses it unpinned.
    # Roomy is cores and memory both: demure leaves its stack 12 GB beyond
    # MemAvailable (MCPs board task 843ed108), so at the 24 GB an idle case
    # gives every node it cannot hold the flake's 16 GB worker.
    roomy = {
        name
        for name in pool
        if enabled[name]["logical_cores"] - enabled[name]["budget"]["reserved_cores"]
        >= project["worker_cores"]
        and idle_state(enabled[name])["free_ram_gb"] - enabled[name]["budget"]["reserved_ram_gb"]
        >= project["worker_ram_gb"] * project["minimum_workers"]
    }
    assert {name for name, code in with_tag.items() if code is None} == roomy
    assert {name: code for name, code in with_tag.items() if name not in pool} == dict.fromkeys(
        set(enabled) - pool, FleetErrorCode.NODE_NOT_PINNED
    )
    # No node is declared with it: it is a tool tag, present only when found.
    assert {name: code for name, code in without_tag.items() if name in pool} == dict.fromkeys(
        pool, FleetErrorCode.NODE_LACKS_TAG
    )
    # Every pool node its jobs finished on keeps it (loki and lavender),
    # lacrymal leaves the pool as the hub (bab57258), and serendipity's 7 cores
    # hold no worker, as its 15.4 GB already held none.
    assert {"lavender", "loki"} <= roomy
    assert "lacrymal" not in pool
    assert "serendipity" in pool - roomy


def test_the_nixos_flake_declares_the_dispatch_share_its_nix_daemon_fills() -> None:
    """MCPs board task 51e3eac5: charged one core, its cold run 46eb328f on
    lavender shared the node's 8-core share with two checks placed beside it.
    Charged 8, lavender takes it idle and places nothing beside it."""
    workspace = shipped_workspace()
    project = workspace["projects"]["MCPs/fleet-nixos"]
    node = workspace["nodes"]["lavender"]
    carried = node_tags(node) | {NodeTag.NIXOS_TEST}
    state = idle_state(node)

    assert project["worker_cores"] == 8
    assert project["worker_cores_measurement"] == FLAKE_CORES_MEASUREMENT
    assert assess(node, state, project, carried) == {"workers": 1, "code": None, "reason": ""}
    state["live"] = LiveLoad(runs=1, workers=1, cores=8, ram_gb=16.0)
    # With lavender's 14 dispatch cores (board task 609e83f4), 6 cores remain beside the
    # 8-core flake check: another 8-core suite (execution-twin) does not fit, while a 6-core
    # suite (mcp-shared at 3 workers) fits cleanly.
    twin = workspace["projects"]["MCPs/execution-twin"]
    beside = assess(node, state, twin, node_tags(node) | frozenset(twin["required_tags"]))
    assert (beside["workers"], beside["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)
    assert "its 1 live fleet run(s) hold 1 worker(s) on 8 core(s) and 16.0 GB" in beside["reason"]


def test_a_node_without_the_flake_check_s_memory_refuses_it_before_it_starts() -> None:
    """Fleet job d7e8bd84 (MCPs board task 3268afdf): serendipity, 13 GB free,
    took the flake check under an 8 GB declaration and was OOM-killed after
    6 min 50 s; loki's passing run peaked at 15.3 GB."""
    workspace = shipped_workspace()
    project = workspace["projects"]["MCPs/fleet-nixos"]
    node = workspace["nodes"]["serendipity"]
    carried = node_tags(node) | {NodeTag.NIXOS_TEST}

    assert project["worker_ram_gb"] == 16.0
    refused = assess(node, idle_state(node, free_ram_gb=13.0), project, carried)
    assert (refused["workers"], refused["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)
    assert refused["reason"].startswith("serendipity has 13.0 GB free against a reservation")
    # With memory to spare its owner's 1 reserved core leaves 7, fewer than
    # the 8 the flake's one worker occupies (MCPs board task 51e3eac5, updated 609e83f4).
    roomy = assess(node, idle_state(node), project, carried)
    assert (roomy["workers"], roomy["code"]) == (0, FleetErrorCode.NODE_OWNER_RESERVED)
    assert roomy["reason"].endswith(
        "one worker of this project occupies 8 cores and its owner's reservation leaves 7, so "
        "it never takes this project."
    )


def test_serendipity_left_the_flake_s_placement_with_its_memory_not_its_cores() -> None:
    """MCPs board task 51e3eac5's audit a6179a34: serendipity started the
    flake check once (fleet job d7e8bd84, 2026-11-03), under its 8 GB
    declaration. Since the declaration became 16 GB its whole 15.4 GB holds
    no worker, even charged one core, so declaring the worker's 8 cores
    drops no node the project could still be placed on."""
    workspace = shipped_workspace()
    project = workspace["projects"]["MCPs/fleet-nixos"]
    node = workspace["nodes"]["serendipity"]
    budget: NodeBudget = {**node["budget"], "worker_ram_gb": project["worker_ram_gb"]}

    assert node["ram_gb"] == 15.4
    for worker_cores in (1, project["worker_cores"]):
        assert (
            admissible_workers(
                budget,
                logical_cores=node["logical_cores"],
                free_ram_gb=node["ram_gb"],
                worker_cores=worker_cores,
            )
            == 0
        )
