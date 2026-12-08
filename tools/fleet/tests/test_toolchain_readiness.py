"""The toolchain's value forms, the ones a node runner reads without raising
(MCPs board task bad56f65): :func:`fleet.core.toolchain.attempt_toolchain`
and :func:`fleet.core.toolchain.readiness_gap`, against what diphtheria
answered on 2026-09-23 and the answers derived from it, and the Node.js floor
that serendipity's 2026-09-25 answer added.
"""

from __future__ import annotations

from platform_core.errors import FleetErrorCode

from fleet.contracts.toolchain import ToolReport, describe_gap, is_ready, node_is_right
from fleet.core import _test_hooks, toolchain
from tests._toolchain_fixtures import (
    NO_PYTHON,
    OLD_NODE,
    SEDONA_2026_12_08,
    UBUNTU_READY,
    node,
)
from tests.conftest import FakeRun, failed, ok

#: What every summary of :data:`UBUNTU_READY` begins with: each judged
#: interpreter's version, the 3.11.15 diphtheria answered and the 3.14.10
#: sedona did, then Node.js, then the other required tools by name.
READY_HEAD = (
    "python 3.11.15; python3.14 3.14.10; node v24.21.0; poetry, git, make, tar present; "
)


class TestAttemptToolchain:
    def test_a_ready_answer_comes_back_as_its_reports(self) -> None:
        _test_hooks.run = FakeRun([ok(""), ok(UBUNTU_READY)])

        answered = toolchain.attempt_toolchain(node(), writer="lavender")

        assert answered == toolchain.read_reports(UBUNTU_READY)
        assert [report["name"] for report in toolchain.read_reports(UBUNTU_READY)] == [
            "python",
            "python3.14",
            "poetry",
            "git",
            "make",
            "node",
            "tar",
            "apt-get",
            "pipx",
        ]

    def test_a_node_that_cannot_be_reached_is_a_value_with_the_transport_code(self) -> None:
        _test_hooks.run = FakeRun([failed(255, "ssh: connect to host lavender: timed out")])

        answered = toolchain.attempt_toolchain(node(), writer="lavender")

        assert not isinstance(answered, tuple)
        assert answered["code"] is FleetErrorCode.NODE_UNREACHABLE
        assert "timed out" in answered["message"]

    def test_an_answer_naming_no_tool_is_a_value_naming_the_host(self) -> None:
        _test_hooks.run = FakeRun([ok(""), ok("nothing\n")])

        assert toolchain.attempt_toolchain(node(), writer="lavender") == {
            "code": FleetErrorCode.NODE_TOOL_MISSING,
            "message": "lavender: a toolchain probe returned nothing recognisable, so the "
            "node was never asked: 'nothing'",
        }

    def test_read_reports_of_an_answer_naming_no_tool_is_empty(self) -> None:
        assert toolchain.read_reports("WARNING: banner\n") == ()


class TestReadySummary:
    def test_a_switched_nixos_node_s_summary_versions_both_interpreters(self) -> None:
        """sedona's verbatim reading after its switch: 3.11.18 and 3.14.10,
        each printed since each is judged (MCPs board task 8a223bb7)."""
        summary = toolchain.ready_summary(toolchain.read_reports(SEDONA_2026_12_08))

        assert summary.startswith(
            "python 3.11.18; python3.14 3.14.10; node v24.22.1; poetry, git, make, tar present; "
        )

    def test_it_names_what_a_ready_node_was_judged_on(self) -> None:
        assert toolchain.ready_summary(toolchain.read_reports(UBUNTU_READY)) == (
            READY_HEAD + "ffmpeg absent; hooks absent; chrome absent; pdftotext absent"
            "; nixos-test absent"
        )

    def test_it_names_a_tagged_tool_the_probe_found(self) -> None:
        """A node once ffmpeg is installed (MCPs board task 939ec5c7): the
        tag its runner claims with is on the same line."""
        found = toolchain.read_reports(
            UBUNTU_READY + "ffmpeg=yes=ffmpeg version 6.1.1-3ubuntu5\n"
        )
        assert toolchain.ready_summary(found) == (
            READY_HEAD + "ffmpeg present; hooks absent; chrome absent; pdftotext absent"
            "; nixos-test absent"
        )

    def test_it_names_the_hooks_environment_the_probe_found(self) -> None:
        """A node once its interpreter carries the claude-hooks check's tools
        (MCPs board task ec895824)."""
        found = toolchain.read_reports(
            UBUNTU_READY + "hooks=yes=/home/corvis/.claude/corvis-hooks.json\n"
        )
        assert toolchain.ready_summary(found) == (
            READY_HEAD + "ffmpeg absent; hooks present; chrome absent; pdftotext absent"
            "; nixos-test absent"
        )

    def test_it_reads_past_a_go_line_since_go_left_the_tagged_tools(self) -> None:
        """go was tagged for the fleet's one Go module (MCPs board task
        1da15750) and left with it (MCPs board tasks e4187d58 and 50e078d7).
        A node still running a probe that asks go, as one rolled before the
        change does, answers a go line that is read past: no report carries
        it and the summary is the one without it."""
        found = toolchain.read_reports(
            UBUNTU_READY + "go=yes=go version go1.27.1 linux/amd64\n"
        )
        assert found == toolchain.read_reports(UBUNTU_READY)
        assert "go" not in {report["name"] for report in found}
        assert toolchain.ready_summary(found) == (
            READY_HEAD + "ffmpeg absent; hooks absent; chrome absent; pdftotext absent"
            "; nixos-test absent"
        )

    def test_it_names_chrome_the_probe_found(self) -> None:
        """diphtheria after its 2026-10-09 install (MCPs board task 2f596185):
        its runner claims with chrome, and the summary says so on the same
        line, so the tag web-scraper's check waits for is visible each tick."""
        found = toolchain.read_reports(
            UBUNTU_READY + "chrome=yes=Google Chrome 155.0.8059.39\n"
        )
        assert toolchain.ready_summary(found) == (
            READY_HEAD + "ffmpeg absent; hooks absent; chrome present; pdftotext absent"
            "; nixos-test absent"
        )

    def test_it_names_pdftotext_the_probe_found(self) -> None:
        """diphtheria on 2026-10-11 (MCPs board task 6dd73ada): its runner
        claims with pdftotext, and the summary says so on the same line, so
        the tag wiki-check's check waits for is visible each tick."""
        found = toolchain.read_reports(
            UBUNTU_READY + "pdftotext=yes=pdftotext version 24.02.0\n"
        )
        assert toolchain.ready_summary(found) == (
            READY_HEAD + "ffmpeg absent; hooks absent; chrome absent; pdftotext present"
            "; nixos-test absent"
        )

    def test_it_names_nixos_test_the_probe_found(self) -> None:
        """lavender on 2026-11-03 (MCPs board task 3268afdf): its runner claims
        with nixos-test, and the summary says so on the same line, so the tag
        the NixOS flake check waits for is visible each tick."""
        found = toolchain.read_reports(UBUNTU_READY + "nixos-test=yes=nix (Nix) 2.31.2\n")
        assert toolchain.ready_summary(found) == (
            READY_HEAD + "ffmpeg absent; hooks absent; chrome absent; pdftotext absent"
            "; nixos-test present"
        )


class TestReadinessGap:
    def test_the_node_that_answered_ready_has_no_gap(self) -> None:
        reports = toolchain.read_reports(UBUNTU_READY)

        assert toolchain.readiness_gap("diphtheria", node("diphtheria"), reports) is None

    def test_an_absent_interpreter_is_a_gap_returned_not_raised(self) -> None:
        gap = toolchain.readiness_gap("lavender", node(), toolchain.read_reports(NO_PYTHON))

        stated = ("", "") if gap is None else (gap.code.value, gap.message.split(" -- ")[0])
        assert stated == (
            FleetErrorCode.NODE_TOOL_MISSING.value,
            "lavender (lavender) cannot run a build: python",
        )

    def test_node_18_is_its_own_code_naming_what_was_found(self) -> None:
        """serendipity's Node.js, which claimed MCPs/packages/wiki-search on
        2026-09-25 and failed at node-gyp: every tool present, Python right,
        Node.js 18."""
        gap = toolchain.readiness_gap(
            "serendipity", node("serendipity"), toolchain.read_reports(OLD_NODE)
        )

        stated = ("", "") if gap is None else (gap.code.value, gap.message)
        assert stated == (
            FleetErrorCode.NODE_NODEJS_MISMATCH.value,
            "serendipity (serendipity) reports Node.js 'v18.13.0' where 24 or newer is "
            "required; the TypeScript projects declare that engine, and native modules they "
            "install fail to build under an older one",
        )


class TestNodeIsRight:
    def test_the_floor_and_above_are_right_and_below_is_not(self) -> None:
        def judged(version: str) -> bool:
            return node_is_right((ToolReport(name="node", present=True, version=version),))

        assert (judged("v24.0.0"), judged("v25.1.0"), judged("24.20.0")) == (True, True, True)
        assert (judged("v23.11.1"), judged("v18.13.0")) == (False, False)

    def test_a_version_with_no_numeric_major_is_not_right(self) -> None:
        assert not node_is_right((ToolReport(name="node", present=True, version="vnext"),))

    def test_an_absent_or_unreported_node_is_not_right(self) -> None:
        assert not node_is_right((ToolReport(name="node", present=False, version=""),))
        assert not node_is_right(())

    def test_an_old_node_is_named_with_the_floor_and_what_it_found(self) -> None:
        described = describe_gap("serendipity", toolchain.read_reports(OLD_NODE))

        assert described == "serendipity: missing node 24+ (found v18.13.0)"
        assert not is_ready(toolchain.read_reports(OLD_NODE))

    def test_an_absent_node_is_named_once_by_its_install_not_again_by_the_floor(self) -> None:
        reports = toolchain.read_reports(
            UBUNTU_READY.replace("node=yes=v24.21.0", "node=no=")
        )

        described = describe_gap("lavender", reports)

        assert described == "lavender: missing node (install by hand)"
        assert "node 24+" not in described
