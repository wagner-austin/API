"""osrs-lab's Gradle builds run on the fleet's docker lane (board task fd8e5f9b).

No fleet node has a JDK, Gradle or an X server: measured over ssh on
2026-11-02, colossus, demure and lavender each answered none of java,
gradle, xvfb-run or openbox, and each has docker. So each directory's
``make check`` builds the image its desktop-input/Dockerfile pins (JDK 17,
Gradle 8.10.2, Xvfb, Openbox) and runs Gradle inside it, which the
``docker`` tag sends to execdocker's rootless daemon. Run that way on
colossus, desktop-input passed 68 tests at lines 592/592 and branches
378/378, and the observer ran 477 tests to its own coverage gate. Neither
names a node: any node carrying the two tags may take it.

observer-input-coverage (board task 4a83389f) runs the same observer build,
then only its own per-class JaCoCo gate over the observer's input classes
that read no live Client, so its COVERAGE TOTAL is theirs alone: on
colossus 479 tests passed at lines 142/142 and branches 66/66.

recorder (board task bc97ff15) runs the passive recorder's own make check in
the same image, whose release gate merges the recorded logged-in coverage of
its live readers: on colossus 359 tests passed at lines 1723/1723 and
branches 1453/1453. recorder-release runs the same build through its
packaging gate, then starts the jar it packed accountless and requires that
jar's own complete audit of the trace it writes.

brain (board task 488e5f06) runs the planner library's own make check in the
same image since osrs-lab 4fd53f3, with the manual-play replay corpus it
holds: on colossus 267 tests passed at lines 1112/1112 and branches 1109/1109.

live-coverage (board task 488e5f06) runs the shared check of kept JaCoCo live
runs, which the recorder and observer gates both execute, in the same image:
on colossus it passed with input-policy, 13 tests at lines 85/85 and branches
60/60.

manual-desktop (board task b2ee9cbe) runs the manual desktop image's
configuration tests in the same image, starting real PulseAudio daemons, beside
input-policy's: on colossus at osrs-lab e33ff2b it passed 9 tests, 4 of its
own and 5 of input-policy's, in 30 s, at lines 37/37 and branches 26/26, all
input-policy's, since the directory holds no main source.

mutation-history (MCPs board task 0546e41a) runs the check of osrs-lab's own
PIT history plugin in the same image: open-source PIT has shipped no history
since 1.23.0, and desktop-input/mutation.gradle puts these classes on PIT's
classpath in every build that mutates, so a check reuses an earlier check's
verdict on a mutant whose class and tests are unchanged. Every consumer's
build runs its tests and coverage before its own mutation step, but only
this directory's own check mutates the plugin itself. Inside brain's check
at osrs-lab 2965f4a7 (fleet job 0fe8dabb on colossus) its 19 tests passed,
real PIT runs over compiled fixtures among them, at lines 117/117 and
branches 47/47.

test-selection (MCPs board task 632d8e8c) runs the check of osrs-lab's own
test selection in the same image: a JUnit Platform listener that records each
test class's JaCoCo session, and the Select and Keep programs that
desktop-input/test-selection.gradle runs so quick-run's gate reruns only the
test classes whose recorded run executed a changed class. The observer's and
the recorder's test tasks load it, but only this directory's own check
mutates it. Run in quick-run's container on loki, its check passed with 78
of 78 mutants detected.

quick-run (MCPs board task 632d8e8c) runs the quick iteration's own make
check in the same image: the observer's liveClient gate builds the live
client, and test.sh then runs host.sh's deploy and run verbs and every
refusal it can reach without docker against that client under xvfb-run. Its
gate verb runs docker and is measured on loki, where the desktops are.

watched-run (MCPs board task 9c14235d) runs the watched run script's own make
check in the same image: the observer's liveClient gate builds the live
client, and test.sh then runs every verb and refusal of watched-run.sh
against a real client under xvfb-run, quick-run's host.sh calling only some
of them. Until it was declared no node or CI ran that suite.

quest-reference (MCPs board task ad70ea01) runs the Quest Helper reference
adapter's own make check in the same image: it fetches the Quest Helper
source the Plugin Hub publishes, compiles it against RuneLite, and holds the
adapter to its full line and branch gate. The observer's check ran it as a
subproject (8 tests, lines 123/123, branches 38/38 at osrs-lab 283a9bc6), but
until it was declared no fleet line could name its own verdict.

character-site (MCPs board task 6f9947b1) runs the Jagex character page
driver's own make check in the same image: its tests start a real headed
Chromium, Playwright's own and the Google Chrome stable package the image
installs, as an ordinary browser against pages they serve on loopback, and
attach Playwright over its debugging port. Its live verbs run by hand on
loki, on the operator's screen.

input-policy (board task b2ee9cbe) runs the input boundary policy's own make
check in the same image since osrs-lab 6176e3d, whose packaged-classes.gradle
the recorder and the observer's login plugin artifact apply: on colossus it
passed 5 tests in 18 s at lines 37/37 and branches 26/26.

osrs-lab declares no phone project: on 2026-12-08 the operator ruled it full PC
with no mobile (MCPs board task c75c1019), and osrs-lab removed its mobile and
phone-run directories, so the registry declares neither.

accounts (MCPs board task 0bd4fb82) is not a Gradle build but the Python
registry of every character the bots or the operator play and the report of
their play, held to the shared guards, strict mypy and 100% coverage as
osrs-lab's evaluation package is. Its mcp-shared-py dependency is MCPs'
checkout beside the export, so MCPs is its companion, and the guard imports
that package's contract_hash.py, which MCPs generates and does not commit,
so its own make install generates it before installing the venv, as
coax-drone's freecad-environment does: an install step's argv is rendered
into the node's shell and may not open with ``../``, and no CUDA wheel in
its lock calls for a deps phase. It runs no container, so it needs only a
linux node.
"""

from __future__ import annotations

from typing import Final

import pytest

from fleet.contracts.release_artifact import ArtifactKind, ReleaseArtifact
from fleet.contracts.source import InstallStep, ProjectCompanion, ProjectSource
from fleet.contracts.tags import NodeTag
from fleet.contracts.workspace import decode_fleet_workspace, require_project
from tests._registry import shipped_document

DIRECTORIES: Final[tuple[str, ...]] = (
    "brain",
    "build-runner",
    "character-site",
    "desktop-input",
    "input-policy",
    "live-coverage",
    "manual-desktop",
    "mutation-history",
    "observer",
    "observer-input-coverage",
    "quest-reference",
    "quick-run",
    "recorder",
    "recorder-release",
    "test-selection",
    "watched-run",
)


@pytest.mark.parametrize("directory", DIRECTORIES)
def test_each_osrs_lab_build_runs_isolated_on_a_rootless_daemon(directory: str) -> None:
    """Each build reaches only execdocker's daemon, from a clean osrs-lab export.

    Each includes its sibling modules (input-policy, brain, recorder) as
    Gradle subprojects of the same export, and the image is built inside
    the check, so the source declares no install step and no companion.
    """
    project = require_project(decode_fleet_workspace(shipped_document()), f"osrs-lab/{directory}")

    assert project["required_tags"] == (NodeTag.LINUX, NodeTag.DOCKER)
    assert project["node"] is None
    assert project["loopback_only"] is False
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/osrs-lab.git",
        path=directory,
        install=(),
        companions=(),
    )


@pytest.mark.parametrize(
    "directory", [name for name in DIRECTORIES if name not in ("build-runner", "observer")]
)
def test_each_osrs_lab_build_holds_the_four_cores_and_six_gb_it_was_measured_in(
    directory: str,
) -> None:
    """Four workers of 1.5 GB are the 4 cores and 6 GB the colossus runs had."""
    project = require_project(decode_fleet_workspace(shipped_document()), f"osrs-lab/{directory}")

    assert project["minimum_workers"] == 4
    assert project["worker_ram_gb"] * project["minimum_workers"] == 6.0


def test_the_observer_is_refused_a_node_that_cannot_grant_it_five_workers() -> None:
    """The observer's checks missed their budget at four workers and fit at five.

    MCPs board task d8716b63.

    In the 7 days to 2026-12-10T05:32Z, 21 checks at four workers had a p90 of
    301 s and 4 went over the 300 s budget; 25 at five had a p90 of 215 s and
    one went over. A node runs a check at its minimum while another check
    waits for it, so five is now its minimum; each worker still holds the
    1.5 GB the colossus runs measured.
    """
    project = require_project(decode_fleet_workspace(shipped_document()), "osrs-lab/observer")

    assert project["minimum_workers"] == 5
    assert project["worker_ram_gb"] == 1.5


def test_the_build_runner_is_refused_a_node_that_cannot_grant_it_six_cores() -> None:
    """build-runner's lanes overran their 300 s budget at a grant of four and fit at five to eight.

    run-check-lanes.sh shares the grant among 22 lanes of mostly 2 cores each,
    so at four only two run at once. Of the eight runs at four since
    2026-12-05, five went over: lavender's 3e60fd9b and c51a1e17, then on
    2026-12-08 pendragon's dd291197, lacrymal's 4eba49dd and loki's
    eed9537d, the last stopped at 300 s with eight of its 22 lanes unfinished.
    The three that passed took 241 to 272 s, before the probe lane added its
    own. At five to eight they passed: pendragon 224 s at five, colossus
    258 s and sedona 245 s at six, loki 211 s at eight, but colossus went over
    at five (b15e7c4c) while its owner's load stalled the lanes, so six is the
    fewest with every measured run inside the budget.
    """
    project = require_project(decode_fleet_workspace(shipped_document()), "osrs-lab/build-runner")

    assert project["minimum_workers"] == 6
    assert project["worker_ram_gb"] == 1.5


GRADLE_BUILDS: Final[tuple[str, ...]] = (
    "brain",
    "character-site",
    "desktop-input",
    "input-policy",
    "live-coverage",
    "manual-desktop",
    "mutation-history",
    "observer",
    "quest-reference",
    "recorder",
    "test-selection",
)


@pytest.mark.parametrize("directory", DIRECTORIES)
def test_only_a_directory_with_its_own_gradle_build_declares_the_probe_target(
    directory: str,
) -> None:
    """make probe runs Gradle's :test in the module, so it needs the module's own settings.gradle.

    osrs-lab's build-runner/check-image.mk gives every module the probe target
    (board task 078a80b0); build-runner, observer-input-coverage, quick-run,
    recorder-release and watched-run build another directory's Gradle build.
    """
    project = require_project(decode_fleet_workspace(shipped_document()), f"osrs-lab/{directory}")

    assert project["probe_target"] == ("probe" if directory in GRADLE_BUILDS else None)


@pytest.mark.parametrize("directory", DIRECTORIES)
def test_only_the_release_gate_declares_the_jar_it_packs(directory: str) -> None:
    """recorder-release's packaging gate leaves the recorder jar loki runs.

    Its verdict names that jar by its entries (board task 0c8ace8d); every
    other build releases nothing.
    """
    project = require_project(decode_fleet_workspace(shipped_document()), f"osrs-lab/{directory}")

    expected = (
        ReleaseArtifact(path="recorder/build/libs/osrs-recorder.jar", kind=ArtifactKind.ZIP)
        if directory == "recorder-release"
        else None
    )
    assert project["release_artifact"] == expected


def test_osrs_lab_declares_its_pc_builds_and_accounts_and_no_phone_project() -> None:
    """The registry's osrs-lab projects are the Gradle builds above and accounts.

    osrs-lab is full PC (MCPs board task c75c1019), so neither mobile nor
    phone-run is declared, and a directory added later must be listed here.
    """
    projects = decode_fleet_workspace(shipped_document())["projects"]
    declared = {name for name in projects if name.startswith("osrs-lab/")}

    assert declared == {f"osrs-lab/{directory}" for directory in (*DIRECTORIES, "accounts")}


def test_the_accounts_registry_installs_beside_mcps_on_any_linux_node() -> None:
    """Its own make install generates mcp-shared-py's hash beside MCPs, then installs its venv."""
    project = require_project(decode_fleet_workspace(shipped_document()), "osrs-lab/accounts")

    assert project["required_tags"] == (NodeTag.LINUX,)
    assert project["node"] is None
    assert project["exclusive_resources"] == ()
    assert project["release_artifact"] is None
    assert project["source"] == ProjectSource(
        remote="https://github.com/wagner-austin/osrs-lab.git",
        path="accounts",
        install=(InstallStep(phase="install", argv=("make", "-C", "accounts", "install")),),
        companions=(
            ProjectCompanion(
                remote="https://github.com/wagner-austin/MCPs.git", ref="main", directory="MCPs"
            ),
        ),
    )
