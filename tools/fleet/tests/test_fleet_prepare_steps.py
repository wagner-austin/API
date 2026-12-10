"""The registry's MCPs npm projects prepare through MCPs' fleet-prepare
(MCPs board task 74b13c20), decoded from the real registry.

Every MCPs project that installs the npm workspace runs its install,
workspace build and (when it needs the test database) its database as three
``make -s -C scripts/fleet-prepare <phase>`` steps, each timed as the phase
it names, so a row of a tree the node has already prepared restores it
instead of rebuilding it. The directory each step names is the path the
runner's ``INSTALL_PATH_NOT_IN_COMMIT`` refusal asks the commit for, so a
commit from before the directory existed is refused by name rather than
failing inside make.
"""

from __future__ import annotations

from collections.abc import Mapping

from fleet.contracts.source import InstallStep, ProjectCompanion, ProjectSource
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import decode_fleet_workspace
from fleet.core import export
from tests._registry import shipped_document

PREPARE = ("make", "-s", "-C", "scripts/fleet-prepare")

#: The install steps only MCPs' execution rows run, from execution's own Makefile.
EXECUTION_PREPARE = ("make", "-s", "-C", "execution/prepare")


def _steps() -> dict[str, tuple[InstallStep, ...]]:
    """Every sourced project's install steps, from the real registry."""
    workspace = decode_fleet_workspace(shipped_document())
    return {
        name: project["source"]["install"]
        for name, project in workspace["projects"].items()
        if project["source"] is not None
    }


def test_every_mcps_workspace_install_goes_through_fleet_prepare() -> None:
    prepared = {
        name: steps
        for name, steps in _steps().items()
        if any(step["argv"][:4] == PREPARE for step in steps)
    }
    unprepared = sorted(
        name
        for name, steps in _steps().items()
        if name.startswith("MCPs/")
        and any("scripts/ci-build-consumed-workspaces.mjs" in step["argv"] for step in steps)
        and name not in prepared
    )

    # 54 since a host-process package joined (MCPs board task 1da15750); 55 since
    # MCPs/execution-testdb, the execution suite's testdb lane (MCPs board
    # task c04519f9, A2); 56 since MCPs/login-probe, the login real-use
    # check (MCPs board task 2ce5fc24); 55 since MCPs/dx-mod was archived
    # (MCPs board task 5d8b114b); 57 since MCPs/packages/wiki-check and
    # MCPs/brief-generator, which end with the peer-wikis phase (MCPs board
    # task b1089284); 58 since MCPs/print-mcp, the hub's print tools (MCPs
    # board task 9896d6b2); 59 since MCPs/execution-served, the execution
    # suite's served lane (MCPs board task b456a3cb); 60 since that lane is
    # one project per search host, MCPs/execution-served-diphtheria and
    # -colossus (MCPs board task bf7a9460); 61 since session-audit's real
    # PostgreSQL review-routing cases (MCPs board task 55189157); 60 since
    # MCPs/pc, which named a directory MCPs deleted, was dropped (MCPs board
    # task 60458a21); 61 since MCPs/packages/session-audit-linux, the
    # package's Linux lane (MCPs board task 31e0a1eb); 62 since
    # MCPs/execution-netboot-diphtheria, the execution suite's netboot lane
    # (MCPs board task d387271d), named for lacrymal since the tailnet policy
    # denied diphtheria its build's ssh (MCPs board task cbf5ac4e); 63 since
    # MCPs/execution-twin, the
    # execution suite's twin lane (MCPs board task 83b5c38f); 62 since
    # session-audit's Windows lane, MCPs/packages/session-audit, was dropped
    # with the package's Windows code (MCPs board task c8cb0ac5); 63 since
    # MCPs/kvm-mcp, the hardware KVM tools (MCPs board task c8f09479); 64
    # since MCPs/instagram-mcp, the creator tools (MCPs board task f986db61);
    # 65 since MCPs/execution-deployed-diphtheria, the execution suite's
    # deployed lane (MCPs board task 03b683d2), named for demure since the
    # database moved there (MCPs board task 43fa3a6c); 66 since
    # MCPs/execution-egress-diphtheria, the execution suite's egress lane
    # (MCPs board task 523a7445), named for demure since its containers moved
    # there (MCPs board task b8230060); 67 since MCPs/execution-served-demure,
    # the served lane that reads demure's provisioning as the stack host
    # (MCPs board task c036582e); 68 since MCPs/execution-lead-lacrymal,
    # the lead lane that runs one real planning pass (MCPs board task
    # 770837b7). The unprepared lose MCPs/execution-elevated, whose
    # installer cases MCPs board task 42fb4e26 deleted, and MCPs/execution,
    # the Windows lane MCPs board task 5b040fdb deleted.
    # 70 since execution-deploy and execution-linux share cached multi-root
    # preparation (MCPs board task 007bfc7e). 71 since MCPs/participant-mcp,
    # the chat app's subscription participants (MCPs board task 42512a6b).
    # 72 since the served lane follows control onto Lacrymal (MCPs board task 927bbd25).
    # 73 since media-review-mcp joined (MCPs board task c33e4c11).
    # 74 since the CI contracts joined (MCPs board task cf418418).
    # 75 since mediawiki-mcp joined (MCPs board task 9a49a297).
    # 76 since MCPs/repo-contracts, the checks that read the whole tree,
    # left mcp-shared's suite (MCPs board task 2b1e55de). 77 since
    # MCPs/packages/board-registry, the board's register lifted out of
    # mcp-shared (MCPs board task 8a782787). 78 since
    # MCPs/packages/civic-sources, the parsers, meeting clients and source
    # registry lifted out of mcp-shared (MCPs board task 19bc6d34). 81
    # since MCPs/packages/public-portal, search-query-parser and
    # document-categories-codegen, lifted out of civic-sources (the same task).
    # 82 since MCPs/packages/claude-hooks-linux, whose live watcher cases run
    # a built taskboard and mcp-proxy (MCPs board task c35a9ac3). 83 since
    # MCPs/packages/council-inventory, the independent inventory of every
    # council's published records (MCPs board task ed80074e). 84 since
    # MCPs/books-mcp, Corvis Books' editions and verbatim chunks (MCPs board
    # task 9b3c338a). 77 since the operator retired brief-generator,
    # coloring-book, irvine-parcel, login-probe, recap-generator, the SMS
    # gateway and voice-call (MCPs board task ed6b7418; test_retired_projects
    # names each). 78 while MCPs/public-data-mcp registers alongside
    # scholarly-mcp and mediawiki-mcp before their retirement (MCPs board
    # task 3721bb21). 81 since MCPs/packages/ci-contracts, compose-contracts,
    # and docs-contracts split out of MCPs/repo-contracts (MCPs board task
    # 8c7d2b3c). 58 since MCPs/execution-testdb, which existed only for the
    # 2026-09-28 push replay, was deleted with it (MCPs board task 3dd4ade4).
    # 59 since MCPs/packages/service-manifests, each service's manifest
    # schema, loader and renders (MCPs board task bcba8a5b). 58 since
    # MCPs/print-mcp was archived (MCPs board task 2984b726).
    assert len(prepared) == 58
    assert prepared["MCPs/scripts/ci-contracts"] == (
        InstallStep(phase="install", argv=(*PREPARE, "install")),
        InstallStep(
            phase="workspace-build", argv=(*PREPARE, "workspace-build", "ROOTS=mcp-shared")
        ),
    )
    assert prepared["MCPs/media-review-mcp"] == (
        {"phase": "install", "argv": (*PREPARE, "install")},
        {"phase": "workspace-build", "argv": (*PREPARE, "workspace-build")},
    )
    assert prepared["MCPs/instagram-mcp"] == (
        {"phase": "install", "argv": (*PREPARE, "install")},
        {"phase": "workspace-build", "argv": (*PREPARE, "workspace-build")},
        InstallStep(
            phase="test-database",
            argv=(*PREPARE, "test-database", "CONTAINER=corvis-fleet-testdb"),
        ),
    )
    instagram = decode_fleet_workspace(shipped_document())["projects"]["MCPs/instagram-mcp"]
    assert instagram["exclusive_resources"] == ()
    assert NodeTag.TESTDB in instagram["required_tags"]
    # MCPs board task 5d0b7ad8: books-mcp's suite runs its tools against
    # corvis_test; on pendragon, which holds no test database, fleet job
    # 35113553 stopped at corvis-db's global setup with no test run.
    assert prepared["MCPs/books-mcp"] == prepared["MCPs/instagram-mcp"]
    books = decode_fleet_workspace(shipped_document())["projects"]["MCPs/books-mcp"]
    assert books["exclusive_resources"] == ()
    assert NodeTag.TESTDB in books["required_tags"]
    # MCPs board task 73ed3f36: cloudflared's and google-calendar's suites never
    # open corvis_test, so they neither prepare nor hold the node's test
    # database and do not queue behind the checks that do.
    projects = decode_fleet_workspace(shipped_document())["projects"]
    for name in ("MCPs/cloudflared", "MCPs/google-calendar"):
        assert prepared[name] == prepared["MCPs/media-review-mcp"]
        assert projects[name]["exclusive_resources"] == ()
        assert projects[name]["required_tags"] == (NodeTag.CXX,)
    assert unprepared == ["MCPs/phone-release-execution"]
    # Board task 007bfc7e: these lanes run execution and its nested proxy
    # twin. The existing planner includes their dependencies and generated
    # outputs; a bare invocation builds consumers from the entire repository.
    lanes_build = InstallStep(
        phase="workspace-build", argv=(*PREPARE, "workspace-build", "ROOTS=execution:mcp-proxy")
    )
    assert prepared["MCPs/execution-linux"] == (
        InstallStep(phase="install", argv=(*PREPARE, "install")),
        lanes_build,
    )
    # MCPs board task 1e0ee821: the deploy lane starts its rehearsals' image
    # build and goes on while it builds, so the build runs beside the
    # install, the workspace build, the lint and the suite's first files. It
    # runs from execution's own Makefile (MCPs board task 2b1e55de): MCPs CI
    # reads every target of scripts/fleet-prepare as an input of every check.
    # It comes first (MCPs board task ee307d2b): maketools is the standard
    # library alone and the build reads a git archive of the commit, so it
    # waits on nothing the install writes, and a cold install (46 s of fleet
    # job 6865b759 on pendragon) only delayed a base build of three minutes.
    assert prepared["MCPs/execution-deploy"] == (
        InstallStep(phase="rehearsal-images", argv=(*EXECUTION_PREPARE, "rehearsal-images")),
        InstallStep(phase="install", argv=(*PREPARE, "install")),
        lanes_build,
    )
    assert prepared["MCPs/packages/wiki-check"] == (
        InstallStep(phase="install", argv=(*PREPARE, "install")),
        InstallStep(
            phase="workspace-build",
            argv=(*PREPARE, "workspace-build", "ROOTS=packages/wiki-check:packages/wiki-search"),
        ),
    )
    # Every prepared tree is installed, then built; a phase that only starts
    # a child beside the build changes neither.
    for steps in prepared.values():
        built = [step for step in steps if step["phase"] != "rehearsal-images"]
        assert [step["phase"] for step in built[:2]] == ["install", "workspace-build"]
        assert [step["argv"][4] for step in built[:2]] == ["install", "workspace-build"]


def test_a_test_database_step_names_its_container_and_its_phase() -> None:
    databases = [
        step
        for steps in _steps().values()
        for step in steps
        if step["argv"][:4] == PREPARE and step["argv"][4] == "test-database"
    ]

    # Every project whose suite opens corvis_test, and no other: 23 since
    # MCPs/cloudflared and MCPs/google-calendar, whose suites never open it,
    # stopped taking the node's test database (MCPs board task 73ed3f36); 22
    # since MCPs/execution-testdb was retired with the push replay it ran
    # (MCPs board task 3dd4ade4). git log -p on this line holds the earlier counts.
    assert len(databases) == 22
    assert {step["phase"] for step in databases} == {"test-database"}
    assert {step["argv"][5:] for step in databases} == {("CONTAINER=corvis-fleet-testdb",)}


#: The repositories of the wikis MCPs deregistered on 2026-11-06 (MCPs board
#: task d549ae86), named without their ``.git`` suffix.
DEREGISTERED_WIKI_REPOSITORIES = ("wagner-austin/bookshelf", "wagner-austin/chau")

#: The seven research wiki repositories MCPs board task 2736973e folded into
#: folders of ``wagner-austin/wiki`` and archived on 2026-12-03.
ABSORBED_WIKI_REPOSITORIES = (
    "wagner-austin/tech-wiki",
    "wagner-austin/irvine-civic-wiki",
    "wagner-austin/legal-wiki",
    "wagner-austin/markets-wiki",
    "wagner-austin/hardware-wiki",
    "wagner-austin/me-wiki",
    "wagner-austin/creator-wiki",
)


def _absorbed_wiki_sources(sources: Mapping[str, ProjectSource]) -> list[str]:
    """Each project whose own remote or a companion's is an absorbed wiki repository.

    Args:
        sources: Each project's source, by project name.

    Returns:
        ``<project>: <remote>`` for every such remote, sorted.
    """
    return sorted(
        f"{name}: {remote}"
        for name, source in sources.items()
        for remote in (source["remote"], *(c["remote"] for c in source["companions"]))
        if remote.removesuffix(".git").endswith(ABSORBED_WIKI_REPOSITORIES)
    )


def test_no_project_checks_or_brings_an_absorbed_wiki_repository() -> None:
    """Every research wiki is a folder of ``wagner-austin/wiki`` (MCPs board
    task 2736973e), so no row checks one of the seven archived repositories
    or clones one beside its export, and no row runs MCPs fleet-prepare's
    removed peer-wikis phase, which placed the civic wiki's companion where
    docker-compose mounted it (MCPs board task b1089284)."""
    workspace = decode_fleet_workspace(shipped_document())
    sources = {
        name: project["source"]
        for name, project in workspace["projects"].items()
        if project["source"] is not None
    }

    assert _absorbed_wiki_sources(sources) == []
    assert [
        name
        for name, steps in _steps().items()
        if any(step["argv"][4:] == ("peer-wikis",) for step in steps)
    ] == []
    # The negative: one absorbed companion planted on the wiki-check row.
    planted = ProjectCompanion(
        remote="https://github.com/wagner-austin/me-wiki.git", ref="main", directory="me-wiki"
    )
    wiki_check = sources["MCPs/packages/wiki-check"]
    seeded = ProjectSource(
        remote=wiki_check["remote"],
        path=wiki_check["path"],
        install=wiki_check["install"],
        companions=(planted,),
    )
    assert _absorbed_wiki_sources({"MCPs/packages/wiki-check": seeded}) == [
        "MCPs/packages/wiki-check: https://github.com/wagner-austin/me-wiki.git"
    ]
    # And an absorbed repository checked as a project of its own.
    retired = ProjectSource(
        remote="https://github.com/wagner-austin/tech-wiki.git",
        path="",
        install=(),
        companions=(),
    )
    assert _absorbed_wiki_sources({"tech-wiki": retired}) == [
        "tech-wiki: https://github.com/wagner-austin/tech-wiki.git"
    ]


def _deregistered_wiki_companions(
    companions: Mapping[str, tuple[ProjectCompanion, ...]],
) -> list[str]:
    """Each MCPs project companion whose remote is a deregistered wiki's repository.

    Args:
        companions: Each project's companions, by project name.

    Returns:
        ``<project>: <remote>`` for every such companion, sorted.
    """
    return sorted(
        f"{name}: {companion['remote']}"
        for name, declared in companions.items()
        if name.startswith("MCPs/")
        for companion in declared
        if companion["remote"].removesuffix(".git").endswith(DEREGISTERED_WIKI_REPOSITORIES)
    )


def test_no_mcps_project_brings_a_deregistered_wikis_companion() -> None:
    """No MCPs row, placing or not, exports bookshelf or chau beside itself
    (MCPs board task a422ac68). A companion lands at ``../<directory>`` beside
    the export whatever its row's install steps are, and wiki-check's guard
    reads a wiki there that the registry no longer holds as unregistered."""
    workspace = decode_fleet_workspace(shipped_document())
    companions = {
        name: project["source"]["companions"]
        for name, project in workspace["projects"].items()
        if project["source"] is not None
    }

    assert _deregistered_wiki_companions(companions) == []
    # The negative: a row with no peer-wikis step, given a chau companion.
    assert companions["MCPs/mcp-shared"] == ()
    planted = ProjectCompanion(
        remote="https://github.com/wagner-austin/chau.git", ref="main", directory="chau"
    )
    assert _deregistered_wiki_companions({**companions, "MCPs/mcp-shared": (planted,)}) == [
        "MCPs/mcp-shared: https://github.com/wagner-austin/chau.git"
    ]


def test_a_served_lane_step_runs_last_and_only_for_the_served_projects() -> None:
    """MCPs fleet-prepare's served-lane phase writes the marker that makes the
    execution workspace collect tests/served alone (MCPs board tasks b456a3cb
    and bf7a9460). Those cases read the host's own search container, so no
    project a deploy waits on may carry the step, and it must follow install
    and workspace-build, which store the tree's untracked files for the
    node's next row."""
    marking = {
        name: steps
        for name, steps in _steps().items()
        if any(step["argv"][4:] == ("served-lane",) for step in steps)
    }

    assert sorted(marking) == [
        "MCPs/execution-served-demure",
        "MCPs/execution-served-diphtheria",
        "MCPs/execution-served-lacrymal",
    ]
    # The gateway host's lane migrates corvis_test first, for its usage-limit
    # case (MCPs board task ea46a7a4); the marker still comes last.
    assert {name: [step["phase"] for step in steps] for name, steps in marking.items()} == {
        "MCPs/execution-served-demure": ["install", "workspace-build", "served-lane"],
        "MCPs/execution-served-lacrymal": ["install", "workspace-build", "served-lane"],
        "MCPs/execution-served-diphtheria": [
            "install",
            "workspace-build",
            "test-database",
            "served-lane",
        ],
    }


def test_a_twin_lane_step_runs_last_and_only_for_the_docker_lane_twin_project() -> None:
    """MCPs fleet-prepare's twin-lane phase writes the marker that makes the
    execution workspace collect tests/passkey-twin.test.ts alone (MCPs board
    task 83b5c38f): a push touching one of mcp-proxy's Keycloak twins queues
    that row and reads the twins' own cases from its log. The case starts
    Keycloak and mailpit, so its row requires the docker tag, which runs its
    build as execdocker against that user's rootless daemon, and the step
    follows install and workspace-build, which store the tree's untracked
    files for the node's next row.

    Its workspace build names mcp-proxy as a root beside execution, as the
    deploy and linux lanes' do: the twin's check page names the relay bundle
    by the hash of mcp-proxy/assets/relay.js, which only mcp-proxy's build
    writes, and execution's own plan never reaches mcp-proxy. Without the
    root, fleet job b5ef14b9 at MCPs 266eece7e failed reading that file
    (MCPs board task f9074c8f)."""
    workspace = decode_fleet_workspace(shipped_document())
    marking = {
        name: steps
        for name, steps in _steps().items()
        if any(step["argv"][4:] == ("twin-lane",) for step in steps)
    }

    assert sorted(marking) == ["MCPs/execution-twin"]
    project = workspace["projects"]["MCPs/execution-twin"]
    assert (project["required_tags"], project["node"]) == ((NodeTag.LINUX, NodeTag.DOCKER), None)
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/MCPs.git",
        path="execution",
        install=(
            InstallStep(phase="install", argv=(*PREPARE, "install")),
            InstallStep(
                phase="workspace-build",
                argv=(*PREPARE, "workspace-build", "ROOTS=execution:mcp-proxy"),
            ),
            InstallStep(phase="twin-lane", argv=(*PREPARE, "twin-lane")),
        ),
        companions=(),
    )


def test_a_deployed_lane_step_runs_last_and_only_for_the_deployed_project() -> None:
    """MCPs fleet-prepare's deployed-lane phase writes the marker that makes
    the execution workspace collect tests/deployed alone (MCPs board task
    03b683d2). That case reads the database host's newest deploy against
    what it runs, so no project a deploy waits on may carry the step, and it
    follows install and workspace-build, which store the tree's untracked
    files for the node's next row."""
    marking = {
        name: steps
        for name, steps in _steps().items()
        if any(step["argv"][4:] == ("deployed-lane",) for step in steps)
    }

    assert sorted(marking) == ["MCPs/execution-deployed-demure"]
    for steps in marking.values():
        assert [step["phase"] for step in steps] == ["install", "workspace-build", "deployed-lane"]


def test_an_egress_lane_step_runs_last_and_only_for_the_egress_project() -> None:
    """MCPs fleet-prepare's egress-lane phase writes the marker that makes
    the execution workspace collect tests/egress alone (MCPs board task
    523a7445). That case reaches ggcity.org from inside the stack's
    containers and stays red while the site drops the host's address, so no
    other project may carry the step, and it follows install and
    workspace-build, which store the tree's untracked files for the node's
    next row."""
    marking = {
        name: steps
        for name, steps in _steps().items()
        if any(step["argv"][4:] == ("egress-lane",) for step in steps)
    }

    assert sorted(marking) == ["MCPs/execution-egress-demure"]
    for steps in marking.values():
        assert [step["phase"] for step in steps] == ["install", "workspace-build", "egress-lane"]


def test_a_lead_lane_step_runs_last_and_only_for_the_lead_project() -> None:
    """MCPs fleet-prepare's lead-lane phase builds session-audit's venv and
    writes the marker that makes the execution workspace collect tests/lead
    alone (MCPs board task 770837b7, A1). That case runs one real planning
    pass, a ``claude -p`` on the session host that spends model usage, so no
    other project may carry the step, and it follows the test database the
    pass's board reads."""
    marking = {
        name: steps
        for name, steps in _steps().items()
        if any(step["argv"][4:] == ("lead-lane",) for step in steps)
    }

    assert sorted(marking) == ["MCPs/execution-lead-lacrymal"]
    for steps in marking.values():
        assert [step["phase"] for step in steps] == [
            "install",
            "workspace-build",
            "test-database",
            "lead-lane",
        ]


def test_a_netboot_lane_step_runs_last_and_only_for_the_netboot_project() -> None:
    """MCPs fleet-prepare's netboot-lane phase copies the host's Tailscale API
    key into the export and writes the marker that makes the execution
    workspace collect tests/netboot alone (MCPs board task d387271d). That
    case mints a tailnet key and installs a VM, so no project a deploy waits
    on may carry the step, and it runs after install and workspace-build,
    which store the tree's untracked files for the node's next row, so the
    key is never stored with them."""
    marking = {
        name: steps
        for name, steps in _steps().items()
        if any(step["argv"][4:5] == ("netboot-lane",) for step in steps)
    }

    assert sorted(marking) == ["MCPs/execution-netboot-lacrymal"]
    for steps in marking.values():
        assert [step["phase"] for step in steps] == ["install", "workspace-build", "netboot-lane"]


def test_each_prepare_step_names_the_directory_an_older_commit_lacks() -> None:
    named = {
        export.install_paths(step["argv"])
        for steps in _steps().values()
        for step in steps
        if step["argv"][:4] == PREPARE
    }

    assert named == {("scripts/fleet-prepare",)}
