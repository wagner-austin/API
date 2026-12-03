"""The served-lane gate's questions, over real git and a real ``sh`` (MCPs board task 8cc767c5).

A served lane waited inside its budgeted unit for its host's deploy, and
fleet job a45d8a11 (MCPs/execution-served-lacrymal at 2f20bab7b4) was
stopped at 301 s of 300 after 36 s of it. The wait moved to the runner's
claim, which asks the host before it offers the project. These cases pin
each part of that question: the commit a job needs its host to run, read
from the repository's own history; the checkout MCPs declares for the
host; the line ssh hands the host's shell, run by a real ``sh``; and the
two answers.

Expected commits come from the test's own ``git rev-parse`` of a history it
built, and the answers' prefixes from MCPs ``maketools.fleet.served_order``.
"""

from __future__ import annotations

import pathlib

import pytest
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject, narrow_json_to_dict

from fleet.cli import _config
from fleet.core import _test_hooks, served_gate
from tests._git_fixtures import git
from tests._registry import write_registry
from tests._served_fixtures import (
    SERVED_PROJECT,
    answering_checkout,
    asked,
    served_document,
    served_remote,
)
from tests.conftest import DEMO_PROJECT, workspace_document

#: Two commits, as the runner joins them.
TWO = ("a" * 40, "b" * 40)


class TestTheCommitAJobNeedsItsHostToRun:
    def test_a_commit_on_main_is_its_own(self, tmp_path: pathlib.Path) -> None:
        remote = served_remote(tmp_path)

        assert served_gate.main_commit(remote["repo"], remote["head"], remote["head"]) == (
            remote["head"]
        )
        assert served_gate.main_commit(remote["repo"], remote["base"], remote["head"]) == (
            remote["base"]
        )

    def test_a_session_s_tip_off_main_needs_the_main_commit_it_is_built_on(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The tip sits off ``base``, and main has moved one past it: the host
        must run ``base``, the deploy the tip's cases read, not main's head and
        not the tip, which no host ever deploys."""
        remote = served_remote(tmp_path)

        needed = served_gate.main_commit(remote["repo"], remote["tip"], remote["head"])

        assert needed == remote["base"]
        assert needed not in {remote["tip"], remote["head"]}

    def test_a_commit_the_mirror_lacks_is_refused_naming_git_s_words(
        self, tmp_path: pathlib.Path
    ) -> None:
        remote = served_remote(tmp_path)

        with pytest.raises(AppError) as refused:
            served_gate.main_commit(remote["repo"], "c" * 40, remote["head"])

        assert refused.value.code is FleetErrorCode.EXPORT_FAILED
        assert refused.value.message.startswith(
            f"git merge-base {'c' * 40} {remote['head']} in {remote['repo']} exited 128: "
        )


class TestTheCheckoutMCPsDeclares:
    def test_the_declared_host_s_checkout_is_read_at_main_s_head(
        self, tmp_path: pathlib.Path
    ) -> None:
        remote = served_remote(tmp_path)

        checkout = served_gate.host_checkout(remote["repo"], remote["head"], "lavender")

        assert checkout == remote["checkout"].as_posix()

    def test_a_machine_the_declaration_names_no_remote_for_has_no_checkout(
        self, tmp_path: pathlib.Path
    ) -> None:
        """MCPs' colossus row: a served project on a machine that runs no
        stack, so there is no deploy to wait for."""
        remote = served_remote(tmp_path)

        assert served_gate.host_checkout(remote["repo"], remote["head"], "colossus") is None

    def test_a_head_without_the_declaration_is_refused(self, tmp_path: pathlib.Path) -> None:
        remote = served_remote(tmp_path)
        (remote["repo"] / "scripts" / "fleet" / "hosts.json").unlink()
        commit = _commit_all(remote["repo"], "drop the hosts")

        with pytest.raises(AppError) as refused:
            served_gate.host_checkout(remote["repo"], commit, "lavender")

        assert refused.value.code is FleetErrorCode.EXPORT_FAILED
        assert f"git show {commit}:{served_gate.HOSTS_PATH}" in refused.value.message


class TestTheLineTheHostRuns:
    def test_a_real_sh_runs_the_launcher_in_the_checkout_with_the_commits_joined(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The checkout's path holds a space, as nothing stops one doing."""
        checkout = tmp_path / "a checkout"
        answering_checkout(checkout, "served-ready: ready: lavender runs both")

        ran = _test_hooks._default_run(
            ("sh", "-c", *served_gate.question_argv(checkout.as_posix(), TWO)),
            timeout_seconds=60,
        )

        assert ran["returncode"] == 0, ran["stderr"]
        assert ran["stdout"] == (
            "a line before the answer\nserved-ready: ready: lavender runs both\n"
        )
        assert asked(checkout) == [["served-ready", "--commits", f"{TWO[0]},{TWO[1]}"]]

    def test_a_checkout_that_is_not_there_fails_the_line(self, tmp_path: pathlib.Path) -> None:
        ran = _test_hooks._default_run(
            ("sh", "-c", *served_gate.question_argv((tmp_path / "absent").as_posix(), TWO)),
            timeout_seconds=60,
        )

        assert ran["returncode"] != 0
        assert "absent" in ran["stderr"]

    def test_the_launcher_s_own_failure_is_the_line_s_exit(self, tmp_path: pathlib.Path) -> None:
        """``exec`` hands the launcher's status back unchanged: a checkout with
        no answer file makes the launcher raise, which Python exits 1 for."""
        checkout = tmp_path / "checkout"
        answering_checkout(checkout, "unused")
        (checkout / "answer.txt").unlink()

        ran = _test_hooks._default_run(
            ("sh", "-c", *served_gate.question_argv(checkout.as_posix(), TWO)),
            timeout_seconds=60,
        )

        assert ran["returncode"] == 1
        assert "FileNotFoundError" in ran["stderr"]


class TestTheAnswer:
    def test_ready_is_none(self) -> None:
        output = "a warning\nserved-ready: ready: demure runs 1a2b3c4d5e6f and no fleet hold\n"

        assert served_gate.read_answer("demure", output) is None

    def test_unready_is_the_host_s_reason(self) -> None:
        output = (
            "served-ready: unready: demure: its ts deploy 1a2b lacks 3c4d; a fleet hold runs\n"
        )

        assert served_gate.read_answer("demure", output) == (
            "demure: its ts deploy 1a2b lacks 3c4d; a fleet hold runs"
        )

    @pytest.mark.parametrize(
        ("output", "quoted"),
        [
            ("", "''"),
            ("served-ready: ready: ok\nthen a line after it\n", "'then a line after it'"),
            ("served-ready: maybe\n", "'served-ready: maybe'"),
        ],
    )
    def test_anything_else_is_refused_quoting_the_last_line(
        self, output: str, quoted: str
    ) -> None:
        with pytest.raises(AppError) as refused:
            served_gate.read_answer("demure", output)

        assert refused.value.code is FleetErrorCode.DISPATCH_FAILED
        assert refused.value.message == (
            f"demure answered served-ready with neither answer: {quoted}"
        )


class TestWhichProjectsAreServed:
    def test_a_project_whose_install_runs_the_served_phase_is_served(
        self, tmp_path: pathlib.Path
    ) -> None:
        document = workspace_document()
        projects = narrow_json_to_dict(document["projects"])
        projects[SERVED_PROJECT] = served_document()
        sourced: JSONObject = served_document()
        source = narrow_json_to_dict(sourced["source"])
        source["install"] = [_install_step()]
        projects["MCPs/execution"] = sourced
        loaded = _config.load_workspace(
            {_config.CONFIG_FLAG: str(write_registry(tmp_path / "registry", document))}
        )
        registered = loaded.workspace["projects"]

        assert served_gate.is_served(registered[SERVED_PROJECT])
        assert not served_gate.is_served(registered["MCPs/execution"])
        assert not served_gate.is_served(registered[DEMO_PROJECT])
        assert served_gate.served_of(
            registered, ["MCPs/execution", SERVED_PROJECT, DEMO_PROJECT]
        ) == (SERVED_PROJECT,)


def _install_step() -> JSONObject:
    """An install step that is not the served phase.

    Returns:
        Its registry object.
    """
    return {"phase": "install", "argv": ["make", "-s", "-C", "scripts/fleet-prepare", "install"]}


def _commit_all(repo: pathlib.Path, message: str) -> str:
    """Commit every change in the repository and answer the commit.

    Args:
        repo: The repository.
        message: The commit's message.

    Returns:
        The commit.
    """
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", message)
    return git(repo, "rev-parse", "HEAD")
