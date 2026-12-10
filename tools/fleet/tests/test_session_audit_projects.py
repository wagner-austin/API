"""The fleet checks MCPs packages/session-audit on Linux alone (MCPs board task c8cb0ac5).

Until 2026-10-17 the registry declared only a Windows project for the
package, so a Linux-only defect reached main unseen: on ziggurat its check
failed 79 cases and stood below 100% coverage while every fleet verdict
read green (MCPs board task 31e0a1eb), and a Linux lane was added beside
it. On 2026-10-21 the package dropped its Windows code ("well covnert any
windows code to linux no back compat", the operator, 2026-10-20), so the
Windows lane would check code that no longer exists. This decodes the real
registry to require exactly one project over the directory, on a Linux
node with the test database and the compiler its suites need. It declares
``base_branch`` main (MCPs board task bcf16d55): the package's check runs
the mutation step, which measures what the commit adds against
``refs/remotes/origin/main``, and with no base declared the stage holds
one root commit and the step refuses ``MUTATION_BASE_UNAVAILABLE``, as it
did for claude-hooks (fleet job cda32861).
"""

from __future__ import annotations

from typing import Final

from fleet.contracts.source import InstallStep, ProjectSource
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import decode_fleet_workspace, require_project
from tests._registry import shipped_document

#: The prepare recipe every MCPs workspace install goes through.
PREPARE: Final[tuple[str, ...]] = ("make", "-s", "-C", "scripts/fleet-prepare")

#: The source the lane checks: the package, its workspace installed, the
#: migrator's packages/db and the two services its real audit cases start
#: built (MCPs board task 01ce5d70: those cases boot taskboard-mcp and
#: pcsession-mcp from their dist, which a bare build never made, since
#: session-audit is no npm workspace and the bare build selects packages/db
#: alone), and the fleet test database migrated.
SOURCE: Final[ProjectSource] = ProjectSource(
    remote="https://github.com/wagner-austin/MCPs.git",
    path="packages/session-audit",
    base_branch="main",
    install=(
        InstallStep(phase="install", argv=(*PREPARE, "install")),
        InstallStep(
            phase="workspace-build",
            argv=(*PREPARE, "workspace-build", "ROOTS=packages/db:taskboard-mcp:pcsession-mcp"),
        ),
        InstallStep(
            phase="test-database",
            argv=(*PREPARE, "test-database", "CONTAINER=corvis-fleet-testdb"),
        ),
    ),
    companions=(),
    teardown=(
        InstallStep(
            phase="test-database-drop",
            argv=(*PREPARE, "test-database-drop", "CONTAINER=corvis-fleet-testdb"),
        ),
    ),
)


def test_one_linux_project_checks_the_session_audit_package() -> None:
    workspace = decode_fleet_workspace(shipped_document())
    checking = sorted(
        name for name, project in workspace["projects"].items() if project["source"] == SOURCE
    )
    assert checking == ["MCPs/packages/session-audit-linux"]
    project = require_project(workspace, "MCPs/packages/session-audit-linux")
    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.TESTDB, NodeTag.CXX)
    assert project["exclusive_resources"] == ()


def test_the_lane_needs_more_workers_than_lenovold_affords() -> None:
    """Three workers, so lenovold's runner, which affords two, is never offered it.

    MCPs board task f3dcc7b1: 9 of lenovold's 10 checks of the lane to
    2026-11-06T23:56Z failed on the 300 s budget alone (301 to 362 s, every
    case passing), one of them refusing board task 1c2aafcf's publish, while
    four-worker-and-up nodes ran it in 104 to 220 s. API 76bcb74c1 kept
    MCPs/packages/db off lenovold the same way.
    """
    workspace = decode_fleet_workspace(shipped_document())
    project = require_project(workspace, "MCPs/packages/session-audit-linux")
    assert project["minimum_workers"] == 3
