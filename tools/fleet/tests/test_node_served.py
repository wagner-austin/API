"""A node's runner asks its host before it offers a served project, and after it claims one.

MCPs board task 8cc767c5: fleet job a45d8a11 (MCPs/execution-served-lacrymal
at 2f20bab7b4) waited 36 s inside its budgeted unit for lacrymal to deploy
its commit and was stopped at 301 s of 300. The wait left the unit: the
runner leaves a served project out of its claim until the host runs every
queued job's commit as main carries it, and gives back a served job claimed
anyway before anything of it is staged, so no second of the wait is charged.

Each case runs the hub's real git against a real repository (git's
``url.<path>.insteadOf`` points the registry's https remote at it) and the
host's real ``sh`` over the line ssh would send
(:class:`tests._hub_and_node.HubAndNode`). The queue speaks its real wire
shape (:class:`tests._queue_fakes.FakeQueue`). Every expected commit is the
test's own ``git rev-parse`` of the history it built.
"""

from __future__ import annotations

import pathlib

import pytest
from platform_core.json_utils import dump_json_str, narrow_json_to_dict

from fleet.cli import _config, node_served
from fleet.contracts.dispatch import DispatchJob, DispatchStatus
from fleet.core import _test_hooks
from tests._git_fixtures import git
from tests._hub_and_node import HubAndNode
from tests._queue_fakes import (
    DEFAULT_JOB_ID,
    QUEUE_CREDENTIALS,
    RUNNER_IDENTITY,
    FakeQueue,
    claimed_job,
    listing_page,
    queue_job,
)
from tests._registry import write_registry
from tests._served_fixtures import (
    MCPS_REMOTE,
    SERVED_PROJECT,
    ServedRemote,
    answering_checkout,
    asked,
    served_document,
    served_remote,
)
from tests.conftest import DEMO_PROJECT, workspace_document

#: A second queued job's id.
OTHER_JOB_ID = "bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb"

#: What lavender's checkout answers when it runs what it is asked.
READY = "served-ready: ready: lavender runs them and no fleet hold runs there"

#: What it answers while a deploy holds it.
UNREADY = "served-ready: unready: lavender: its ts deploy 1a2b3c4d5e6f lacks 7a8b9c0d1e2f"


def _served(
    tmp_path: pathlib.Path, *, reachable: bool = True
) -> tuple[_config.LoadedWorkspace, ServedRemote]:
    """Register the served project beside the demo, and route git and ssh here.

    Args:
        tmp_path: The case's directory.
        reachable: Whether lavender answers ssh.

    Returns:
        The loaded workspace and the remote.
    """
    remote = served_remote(tmp_path)
    document = workspace_document()
    narrow_json_to_dict(document["projects"])[SERVED_PROJECT] = served_document()
    registry = write_registry(tmp_path / "registry", document)
    _test_hooks.run = HubAndNode(remote["repo"], remote=MCPS_REMOTE, reachable=reachable)
    return _config.load_workspace({_config.CONFIG_FLAG: str(registry)}), remote


def _queued(*shas: str) -> FakeQueue:
    """A queue whose listing of the served project holds one job per commit.

    Args:
        shas: The jobs' commits, newest first.

    Returns:
        The queue, answering that one listing.
    """
    ids = (DEFAULT_JOB_ID, OTHER_JOB_ID)[: len(shas)]
    jobs = [
        queue_job(id=job_id, project=SERVED_PROJECT, sha=sha)
        for job_id, sha in zip(ids, shas, strict=True)
    ]
    queue = FakeQueue([listing_page(jobs, None)])
    _test_hooks.http_post = queue
    return queue


def _withheld(loaded: _config.LoadedWorkspace, *fits: str) -> dict[str, str]:
    """Ask the gate for lavender, as its runner's claim does.

    Args:
        loaded: The workspace.
        fits: The projects lavender fits.

    Returns:
        What it leaves out, and why.
    """
    return dict(
        node_served.withheld(
            loaded,
            QUEUE_CREDENTIALS,
            alias="lavender",
            node=loaded.workspace["nodes"]["lavender"],
            fits=fits,
        )
    )


class TestBeforeTheClaim:
    def test_a_host_running_every_queued_commit_leaves_nothing_out(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A tip off main and main's head are queued: the host is asked for
        the tip's base and the head, each once, sorted."""
        loaded, remote = _served(tmp_path)
        answering_checkout(remote["checkout"], READY)
        queue = _queued(remote["tip"], remote["head"])

        assert _withheld(loaded, DEMO_PROJECT, SERVED_PROJECT) == {}

        assert queue.tools == ["dispatch_list"]
        assert (queue.arguments[0]["project"], queue.arguments[0]["status"]) == (
            SERVED_PROJECT,
            "queued",
        )
        commits = ",".join(sorted({remote["base"], remote["head"]}))
        assert asked(remote["checkout"]) == [["served-ready", "--commits", commits]]

    def test_a_host_that_does_not_yet_run_them_leaves_the_project_out_in_its_words(
        self, tmp_path: pathlib.Path
    ) -> None:
        loaded, remote = _served(tmp_path)
        answering_checkout(remote["checkout"], UNREADY)
        _queued(remote["head"])

        assert _withheld(loaded, DEMO_PROJECT, SERVED_PROJECT) == {
            SERVED_PROJECT: "lavender: its ts deploy 1a2b3c4d5e6f lacks 7a8b9c0d1e2f"
        }
        assert asked(remote["checkout"]) == [["served-ready", "--commits", remote["head"]]]

    def test_a_project_with_nothing_queued_is_left_out_without_asking_the_host(
        self, tmp_path: pathlib.Path
    ) -> None:
        loaded, remote = _served(tmp_path)
        answering_checkout(remote["checkout"], READY)
        _queued()

        assert _withheld(loaded, SERVED_PROJECT) == {SERVED_PROJECT: node_served.NOTHING_QUEUED}
        assert asked(remote["checkout"]) == []

    def test_a_host_that_does_not_answer_leaves_the_project_out_naming_the_failure(
        self, tmp_path: pathlib.Path
    ) -> None:
        loaded, remote = _served(tmp_path, reachable=False)
        _queued(remote["head"])

        reason = _withheld(loaded, SERVED_PROJECT)[SERVED_PROJECT]

        assert reason.startswith(
            "asking whether its host runs its queued commits failed: NODE_UNREACHABLE: "
        )

    def test_an_answer_that_is_neither_leaves_the_project_out_quoting_it(
        self, tmp_path: pathlib.Path
    ) -> None:
        loaded, remote = _served(tmp_path)
        answering_checkout(remote["checkout"], "served-ready: perhaps")
        _queued(remote["head"])

        assert _withheld(loaded, SERVED_PROJECT) == {
            SERVED_PROJECT: (
                "asking whether its host runs its queued commits failed: DISPATCH_FAILED: "
                "lavender answered served-ready with neither answer: 'served-ready: perhaps'"
            )
        }

    def test_a_host_mcps_declares_no_checkout_for_is_never_asked(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The colossus row: a machine that runs no stack deploys nothing, so
        its served project is offered as maketools' phase answers there."""
        loaded, remote = _served(tmp_path)
        answering_checkout(remote["checkout"], UNREADY)
        hosts = remote["repo"] / "scripts" / "fleet" / "hosts.json"
        declared = hosts.read_text(encoding="utf-8").replace("lavender", "demure")
        hosts.write_text(declared, encoding="utf-8")
        _commit(remote["repo"])
        _queued(remote["head"])

        assert _withheld(loaded, SERVED_PROJECT) == {}
        assert asked(remote["checkout"]) == []

    def test_a_project_that_is_not_served_asks_nothing(self, tmp_path: pathlib.Path) -> None:
        loaded, _ = _served(tmp_path)
        queue = _queued()

        assert _withheld(loaded, DEMO_PROJECT) == {}
        assert queue.tools == []


class TestAfterTheClaim:
    def test_a_job_whose_host_runs_its_base_is_kept(self, tmp_path: pathlib.Path) -> None:
        loaded, remote = _served(tmp_path)
        answering_checkout(remote["checkout"], READY)
        job = _claimed(project=SERVED_PROJECT, sha=remote["tip"])

        gap = node_served.claimed_gap(
            loaded, alias="lavender", node=loaded.workspace["nodes"]["lavender"], job=job
        )

        assert gap is None
        assert asked(remote["checkout"]) == [["served-ready", "--commits", remote["base"]]]

    def test_a_job_whose_host_does_not_run_it_is_given_back_with_the_host_s_words(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The queue's order can hand out a job submitted after the listing
        (a live turn's tip, the proof of main's head): the runner asks again
        for that job's own commit and gives it back, queued again, staging
        nothing."""
        loaded, remote = _served(tmp_path)
        answering_checkout(remote["checkout"], UNREADY)
        job = _claimed(project=SERVED_PROJECT, sha=remote["head"])
        gap = node_served.claimed_gap(
            loaded, alias="lavender", node=loaded.workspace["nodes"]["lavender"], job=job
        )
        assert gap == "lavender: its ts deploy 1a2b3c4d5e6f lacks 7a8b9c0d1e2f"
        queue = FakeQueue([dump_json_str({"job": queue_job(status="queued")})])
        _test_hooks.http_post = queue

        answered = node_served.give_back(
            QUEUE_CREDENTIALS, job, RUNNER_IDENTITY, alias="lavender", gap=gap
        )

        assert answered["status"] is DispatchStatus.QUEUED
        assert queue.tools == ["dispatch_report"]
        sent = queue.arguments[0]
        assert sent["action"] == "lost"
        assert sent["detail"] == (
            f"SERVED_HOST_UNREADY: lavender was handed {job['job_id']} before it runs that "
            f"commit: {gap}; nothing was staged, so the job is given back until it does"
        )

    @pytest.mark.parametrize(
        ("project", "sha"),
        [(DEMO_PROJECT, "c" * 40), ("libs/unregistered", "c" * 40), (SERVED_PROJECT, None)],
    )
    def test_a_job_the_gate_has_no_question_for_is_kept_unasked(
        self, tmp_path: pathlib.Path, project: str, sha: str | None
    ) -> None:
        """Not served, not registered (admit refuses it next), or no commit
        (``require_sha`` refuses it next)."""
        loaded, remote = _served(tmp_path)
        answering_checkout(remote["checkout"], UNREADY)

        gap = node_served.claimed_gap(
            loaded,
            alias="lavender",
            node=loaded.workspace["nodes"]["lavender"],
            job=_claimed(project=project, sha=sha),
        )

        assert gap is None
        assert asked(remote["checkout"]) == []


def _claimed(*, project: str, sha: str | None) -> DispatchJob:
    """A job the queue handed lavender.

    Args:
        project: Its project.
        sha: Its commit.

    Returns:
        The decoded job.
    """
    return claimed_job(
        dump_json_str({"claimed": queue_job(project=project, sha=sha, status="claimed")})
    )


def _commit(repo: pathlib.Path) -> None:
    """Commit every change on main.

    Args:
        repo: The repository.
    """
    git(repo, "commit", "--quiet", "--all", "-m", "move the declared checkout")
