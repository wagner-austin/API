"""The fleet runs tools/fleet's host cases on a node (board task 465689f5).

API's deploy refuses a commit unless the fleet queue records a passed run of
tools/fleet-execution-linux at it (the root Makefile's ``executed``, pinned
in tools/maketools' execution-gate wiring test). That verdict means the host
cases ran only if the registry stages the one directory whose check runs
them, which is what this decodes the real registry to require. Its Windows
twin, tools/fleet-execution, left with the Windows dialect (board task
e705f08c).

The project requires ``docker``: its host cases include one that runs
a docker project's build as the node's execdocker user against that user's
rootless daemon (MCPs board task a8ee9b21), which only a node carrying the
tag has.
"""

from __future__ import annotations

import pathlib
from typing import Final

import pytest

from fleet.cli.runners import load_runner_spec
from fleet.contracts.source import InstallStep, ProjectSource
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import decode_fleet_workspace, require_node, require_project
from tests._host import RUNNER_HOST_OPTION
from tests._registry import shipped_document


@pytest.mark.parametrize(
    ("name", "directory", "tags"),
    [
        ("phone-device-execution", "phone-companion/device-execution", (NodeTag.LINUX,)),
        ("phone-release-execution", "execution/phone", (NodeTag.LINUX, NodeTag.CXX)),
    ],
)
def test_phone_lanes_use_the_declared_usb_route_and_serialize_device_access(
    name: str, directory: str, tags: tuple[NodeTag, ...]
) -> None:
    """Actual Android execution and S23 release checks share one device lease.

    Both run on demure, the devices duty's holder in MCPs
    fleet-mcp/nixos/roster.json, where the USB test Pixel is attached (MCPs
    phone-companion/java.json's deviceTestTarget.host since MCPs board task
    b43ca6be) and where the S23 release case calls the phone service
    locally. Pinned to diphtheria, the release case reached demure over an
    ssh the tailnet policy has refused diphtheria since b43ca6be made it a
    leaf worker (MCPs board task 8d045e38). The S23 subdirectory runs
    execution's explicit phone config, so its build selects that parent npm
    workspace rather than treating the subdirectory as a new package.
    """
    project = require_project(decode_fleet_workspace(shipped_document()), f"MCPs/{name}")
    assert project["node"] == "demure"
    assert project["required_tags"] == tags
    assert project["exclusive_resources"] == ("corvis-phone-device-tests",)
    install = (
        ()
        if name == "phone-device-execution"
        else (
            InstallStep(phase="install", argv=("npm", "ci", "--ignore-scripts")),
            InstallStep(
                phase="workspace-build",
                argv=(
                    "node",
                    "scripts/ci-build-consumed-workspaces.mjs",
                    "execution",
                ),
            ),
            InstallStep(phase="workspace-build", argv=("npm", "rebuild", "mcp-shared")),
        )
    )
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/MCPs.git",
        path=directory,
        install=install,
        companions=(),
    )


#: This package, whose recipe and roster the runner host's suite reads.
PACKAGE: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parent.parent


def test_the_execution_directory_runs_isolated_on_a_rootless_daemon() -> None:
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "tools/fleet-execution-linux")
    assert "tools/fleet-execution" not in workspace["projects"]
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.DOCKER)
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/API.git",
        path="tools/fleet-execution",
        install=(),
        companions=(),
    )


def test_the_runner_host_s_cases_run_on_its_node_as_the_fleet_user() -> None:
    """tools/fleet-execution-runners reads lavender's live runner units.

    It is pinned to the node its recipe names to the cases, one of the hosts
    ``runners.json`` declares, and it requires no ``docker`` tag: that would
    isolate it as execdocker, while its full-slice case runs under the fleet
    user's own systemd manager (MCPs board task 715b9ec5). It ran pinned to
    lavender-wsl, the WSL guest that held the runners, until lavender's
    reimage to Ubuntu on 2026-10-19, and returned pinned to lavender once
    the runners were laid there (MCPs board task 1e9ab738).
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "tools/fleet-execution-runners")
    assert (project["required_tags"], project["node"]) == ((NodeTag.LINUX,), "lavender")
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/API.git",
        path="tools/fleet-execution-runners",
        install=(),
        companions=(),
    )
    assert require_node(workspace, "lavender")["enabled"]
    recipe = (PACKAGE / "Makefile").read_text(encoding="utf-8")
    given = f"{RUNNER_HOST_OPTION}="
    named = [word.removeprefix(given) for word in recipe.split() if word.startswith(given)]
    declared = [each["name"] for each in load_runner_spec(str(PACKAGE / "runners.json"))["hosts"]]
    assert (named, declared) == (["lavender"], ["lavender", "sedona", "lacrymal"])
    assert set(named) <= set(declared)


def test_the_deploy_cases_run_isolated_on_a_rootless_daemon() -> None:
    """tools/maketools' deploy cases reach only execdocker's daemon.

    Each case builds a service's image and starts and removes its container
    through the real compose path (board task 465689f5), so the project
    requires ``docker``, which makes the runner isolate it, and ``linux``,
    the only platform that tag is carried on. Each service's images are
    built first, one install step each outside the timed check, so the
    check's own builds read a warm cache and the verdict's phases= names
    every build's seconds (MCPs board task eb6586e4). Since API's second wave
    (MCPs board task e990a28b, test claim 94129067) the one case is the
    fixture service tools/maketools-execution holds.
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "tools/maketools-execution")
    services = ("deploy-fixture",)
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.DOCKER)
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/API.git",
        path="tools/maketools-execution",
        install=tuple(
            InstallStep(
                phase=f"image-{service}",
                argv=("make", "-C", "tools/maketools-execution", f"image-{service}"),
            )
            for service in services
        ),
        companions=(),
    )


@pytest.mark.parametrize("host", ["demure", "lacrymal"])
def test_each_served_lane_runs_on_its_declared_host_alone(host: str) -> None:
    """MCPs/execution-served-<host> reads that host's live services and duties.

    Its last install step writes the marker that makes the execution
    workspace collect tests/served alone (MCPs board tasks b456a3cb and
    bf7a9460), and its case reads 127.0.0.1:8090, which only that host's
    build reaches: a run on any other node would read nothing, and one run
    through the public tunnel reads whichever origin its node's route
    reaches. demure's lane reads the host's own provisioning as the stack
    host, its boot target, daemon, GPU runtime and load sampler (MCPs board
    task c036582e), which no other node holds either. Lacrymal's lane reads
    the control runner and primary sessions after the cutover (MCPs board
    task 927bbd25). So each project names its host, and every other node refuses it.
    It holds no test database and no companion, so it takes the npm workspace
    build's tags and nothing more.

    It declares ``base_branch`` main (MCPs board task 8038e292): the
    served-lane phase waits until its host has deployed the queued commit as
    main carries it, ``git merge-base HEAD origin/main`` in the export, which
    only a stage placed on the commit's history beside main's tip can answer
    (:func:`fleet.core.stage_repository.base_branch_commands`). Fleet job
    91ea3d40 ran demure's lane while the hub deployed the same commit, and 13
    cases died on the services it restarted.
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, f"MCPs/execution-served-{host}")
    assert project["node"] == host
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.CXX)
    assert project["exclusive_resources"] == ()
    prepare = ("make", "-s", "-C", "scripts/fleet-prepare")
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/MCPs.git",
        path="execution",
        install=(
            InstallStep(phase="install", argv=(*prepare, "install")),
            InstallStep(phase="workspace-build", argv=(*prepare, "workspace-build")),
            InstallStep(phase="served-lane", argv=(*prepare, "served-lane")),
        ),
        companions=(),
        base_branch="main",
    )


def test_the_gateway_hosts_served_lane_prepares_a_test_database() -> None:
    """MCPs/execution-served-diphtheria is the served lane of the SMS gateway's host.

    Besides what every served lane reads, its usage-limit case drives the
    installed gateway release's notifier and pcsession-mcp's usage-limit pass
    through a fleet halt and its resumption against a test database, and
    reads both texts the board recorded (MCPs board task ea46a7a4, A3). So
    it prepares a run database on the node's test cluster before the
    served-lane marker is written, which stays the last step. The run
    database is its own (MCPs board task 42784b8e), so it holds no exclusive
    resource (MCPs board task f50e40ea). It declares ``base_branch`` main as
    every served lane does (MCPs board task 8038e292).
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "MCPs/execution-served-diphtheria")
    assert project["node"] == "diphtheria"
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.TESTDB, NodeTag.CXX)
    assert project["exclusive_resources"] == ()
    prepare = ("make", "-s", "-C", "scripts/fleet-prepare")
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/MCPs.git",
        path="execution",
        install=(
            InstallStep(phase="install", argv=(*prepare, "install")),
            InstallStep(phase="workspace-build", argv=(*prepare, "workspace-build")),
            InstallStep(
                phase="test-database",
                argv=(*prepare, "test-database", "CONTAINER=corvis-fleet-testdb"),
            ),
            InstallStep(phase="served-lane", argv=(*prepare, "served-lane")),
        ),
        companions=(),
        base_branch="main",
    )


def test_the_deployed_lane_runs_on_the_database_host_alone() -> None:
    """MCPs/execution-deployed-demure reads that host's newest deploy.

    Its last install step writes the marker that makes the execution
    workspace collect tests/deployed alone (MCPs board task 03b683d2), whose
    case runs maketools deploy-kept against the database host's own
    checkout: its deploy record and journal, its postgres and every
    container of its stack, which only that host's fleet user reads. So the
    project names demure, the database's host since MCPs board task
    43fa3a6c, whose deploy alone migrates and journals the kept database,
    and every other node refuses it. It holds no test database and no
    companion.
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "MCPs/execution-deployed-demure")
    assert project["node"] == "demure"
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.CXX)
    assert project["exclusive_resources"] == ()
    prepare = ("make", "-s", "-C", "scripts/fleet-prepare")
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/MCPs.git",
        path="execution",
        install=(
            InstallStep(phase="install", argv=(*prepare, "install")),
            InstallStep(phase="workspace-build", argv=(*prepare, "workspace-build")),
            InstallStep(phase="deployed-lane", argv=(*prepare, "deployed-lane")),
        ),
        companions=(),
    )


def test_the_egress_lane_runs_on_the_stack_host_alone() -> None:
    """MCPs/execution-egress-demure reaches an upstream from the stack.

    Its last install step writes the marker that makes the execution
    workspace collect tests/egress alone (MCPs board task 523a7445), whose
    case runs a probe inside mcp-watcher and mcp-doc-extract-api, the
    containers that fetch Garden Grove's archive, through the host's own
    address. Only demure runs those containers (MCPs scripts/fleet/placement.json
    since MCPs board task ae130923), so the project names it and every other
    node refuses it: from diphtheria the case needed an ssh the tailnet
    policy no longer grants (MCPs board task b8230060). It holds no test
    database and no companion.
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "MCPs/execution-egress-demure")
    assert project["node"] == "demure"
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.CXX)
    assert project["exclusive_resources"] == ()
    prepare = ("make", "-s", "-C", "scripts/fleet-prepare")
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/MCPs.git",
        path="execution",
        install=(
            InstallStep(phase="install", argv=(*prepare, "install")),
            InstallStep(phase="workspace-build", argv=(*prepare, "workspace-build")),
            InstallStep(phase="egress-lane", argv=(*prepare, "egress-lane")),
        ),
        companions=(),
    )


def test_the_lead_lane_runs_on_lacrymal_alone_over_its_own_test_database() -> None:
    """MCPs/execution-lead-lacrymal runs one real planning pass.

    Its last install step builds session-audit's venv and writes the marker
    that makes the execution workspace collect tests/lead alone (MCPs board
    task 770837b7, A1), whose case starts taskboard-mcp over the run
    database its test-database step prepared on the node's loopback, carries
    it to the session host by ``ssh -R``, and has the planning lead's program
    launch a ``claude -p`` there whose only board is that one. The session
    host admits lacrymal's own key, so the project names lacrymal and every
    other node refuses it. The run database is its own (MCPs board task
    42784b8e), so the pass that reads and files there holds no exclusive
    resource (MCPs board task f50e40ea).
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "MCPs/execution-lead-lacrymal")
    assert project["node"] == "lacrymal"
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.TESTDB, NodeTag.CXX)
    assert project["exclusive_resources"] == ()
    prepare = ("make", "-s", "-C", "scripts/fleet-prepare")
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/MCPs.git",
        path="execution",
        install=(
            InstallStep(phase="install", argv=(*prepare, "install")),
            InstallStep(phase="workspace-build", argv=(*prepare, "workspace-build")),
            InstallStep(
                phase="test-database",
                argv=(*prepare, "test-database", "CONTAINER=corvis-fleet-testdb"),
            ),
            InstallStep(phase="lead-lane", argv=(*prepare, "lead-lane")),
        ),
        companions=(),
    )


def test_the_netboot_lane_and_its_vm_run_on_lacrymal() -> None:
    """MCPs/execution-netboot-lacrymal installs a clean VM by network boot.

    Its last install step copies the host's tailnet writer client out of the
    workspace ``.env`` named on its argv, names the VM host, and writes the
    marker that makes the execution workspace collect tests/netboot alone
    (MCPs board task d387271d). The case builds the installer over ssh on
    the netboot duty's holder, mints the VM a tailnet key and reaches it at
    its tailnet address; lacrymal's grant reaches every node, where the
    leaf-worker policy denies diphtheria the build's ssh (MCPs board task
    cbf5ac4e). The VM boots on lacrymal's own KVM, which holds its 7.5 GB
    beside the hub's work, now that lavender, its earlier host, is retiring.
    Its server listens on the definition's fixed port, so two runs at once
    would refuse each other: the port is its exclusive resource.
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "MCPs/execution-netboot-lacrymal")
    assert project["node"] == "lacrymal"
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.CXX)
    assert project["exclusive_resources"] == ("netboot-http-8780",)
    prepare = ("make", "-s", "-C", "scripts/fleet-prepare")
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/MCPs.git",
        path="execution",
        install=(
            InstallStep(phase="install", argv=(*prepare, "install")),
            InstallStep(phase="workspace-build", argv=(*prepare, "workspace-build")),
            InstallStep(
                phase="netboot-lane",
                argv=(
                    *prepare,
                    "netboot-lane",
                    "ENV_FILE=/home/corvis/PROJECTS/MCPs/.env",
                    "VM_HOST=lacrymal",
                ),
            ),
        ),
        companions=(),
    )
