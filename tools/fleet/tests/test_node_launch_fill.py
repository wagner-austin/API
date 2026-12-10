"""A launch fills what a check would fetch or build before the lease.

A shared virtualenv's lock (MCPs board task 1123a7e6): the demo project
declared ``shared_venv`` with one ``poetry install`` deps step, and the
launcher sends the commit's two files and runs the fill on the node after
the job is prepared and before its lease is taken.

A Dockerfile stage (MCPs board task 9c6ee77d): the demo project declared one
stage, and the launcher sends the commit's Dockerfile and builds the stage
into the node's cache in the same place.

Either way it records what the node said as a staged line of the run.
"""

from __future__ import annotations

import pathlib

from platform_core.json_utils import JSONObject, dump_json_str, require_dict

from fleet.cli import _config
from fleet.cli.node_launch import Launcher
from fleet.cli.node_prepare import Admitted
from fleet.contracts.dispatch import decode_job
from fleet.contracts.feed import FeedKind
from fleet.contracts.source import InstallStep
from fleet.contracts.workspace import require_project
from fleet.core import _test_hooks, image_fill, names, queue, records, staging, venv_fill
from tests._node_agent_fixtures import (
    _credentials_in_env,
    _sourced_config,
    launch_steps,
    prebuilt_export,
    sourced_document,
)
from tests._queue_fakes import DEFAULT_JOB_ID, DEFAULT_SHA, FakeQueue, queue_job
from tests._registry import write_registry
from tests._roll_reads import ROLLED_COMMIT
from tests.conftest import DEMO_RUN_ID, FakeRun, ok

__all__ = ["_credentials_in_env", "_sourced_config"]

#: The deps step: no path token, so preparing the job asks the mirror nothing for it.
DEPS = InstallStep(phase="deps", argv=("poetry", "install", "--no-cache", "--with", "dev"))

#: What the node prints for a lock it filled.
FILLED = "shared-venv: filled /stage/cache/tools/1/venvs/libs/demo/ab12 before the check, in 212s"

#: What the node prints for a stage it built.
BUILT = "docker-stages: built libs/demo/Dockerfile#runtime before the check, in 118s"


def _launch(
    sourced_config: pathlib.Path,
    document: JSONObject,
    fill: list[_test_hooks.CommandResult],
) -> tuple[FakeRun, list[tuple[FeedKind, str]], str]:
    """Launch the demo project's claimed job with the fill's answers between prepare and lease.

    Args:
        sourced_config: The workspace's registry directory.
        document: The registry, with the demo project's declaration changed.
        fill: What git and ssh answer the fill.

    Returns:
        The runner, the feed's rows as kind and detail, and the node's stage root.
    """
    write_registry(sourced_config, document)
    digest = staging.digest(prebuilt_export(sourced_config))
    steps = launch_steps(digest, registry=sourced_config, commit_present=True)
    # The mirror's init and its merge-base are the prepare's; the stage follows the lease.
    runner = FakeRun([*steps[:2], *fill, *steps[2:]])
    _test_hooks.run = runner
    _test_hooks.http_post = FakeQueue([dump_json_str({"job": queue_job(status="running")})])
    loaded = _config.load_workspace({_config.CONFIG_FLAG: str(sourced_config)})
    agent, session_id = names.node_identity("lavender")
    node = loaded.workspace["nodes"]["lavender"]
    held: list[frozenset[str]] = []
    launcher = Launcher(
        loaded,
        queue.load_credentials(),
        queue.identity_arguments(agent, session_id, str(loaded.directory)),
        alias="lavender",
        node=node,
        agent=agent,
        registry_commit=ROLLED_COMMIT,
        hold=held.append,
    )
    job = decode_job(queue_job(status="claimed"), answer="dispatch_claim")

    with launcher:
        launch = launcher.start(
            job,
            admitted=Admitted(plan=require_project(loaded.workspace, "libs/demo"), workers=1),
            sha=DEFAULT_SHA,
        )

    assert launch.result() == DEMO_RUN_ID
    feed = [(row["kind"], row["detail"]) for row in records.read_feed(loaded.feed)]
    return runner, feed, node["stage_root"]


def _first_staged(feed: list[tuple[FeedKind, str]]) -> tuple[FeedKind, str]:
    """The row after the lease's."""
    return feed[[kind for kind, _ in feed].index(FeedKind.LEASED) + 1]


def test_the_fill_runs_between_the_prepare_and_the_lease_and_is_the_runs_first_staged_line(
    sourced_config: pathlib.Path,
) -> None:
    document = sourced_document((DEPS,))
    require_dict(require_dict(document, "projects"), "libs/demo")["shared_venv"] = True
    fill = [ok("[tool.poetry]\n"), ok(""), ok("[[package]]\n"), ok(""), ok(""), ok(f"{FILLED}\n")]

    runner, feed, stage_root = _launch(sourced_config, document, fill)

    directory = venv_fill.fill_directory(stage_root, DEFAULT_JOB_ID)
    assert runner.calls[2][-1] == f"{DEFAULT_SHA}:libs/demo/pyproject.toml"
    # The two files' reads and sends, then the script's send and its run.
    assert runner.calls[7][-2:] == ("/bin/sh", f"{directory}/fill.sh")
    assert runner.timeouts[7] == venv_fill.FILL_SECONDS
    assert _first_staged(feed) == (FeedKind.STAGED, FILLED)
    assert sum(detail == FILLED for _, detail in feed) == 1


def test_a_declared_stage_is_built_between_the_prepare_and_the_lease_and_staged(
    sourced_config: pathlib.Path,
) -> None:
    document = sourced_document(())
    require_dict(require_dict(document, "projects"), "libs/demo")["docker_stages"] = [
        {"dockerfile": "libs/demo/Dockerfile", "target": "runtime"}
    ]
    fill = [ok("FROM node:24-bookworm-slim AS runtime\n"), ok(""), ok(""), ok(f"{BUILT}\n")]

    runner, feed, stage_root = _launch(sourced_config, document, fill)

    directory = image_fill.fill_directory(stage_root, DEFAULT_JOB_ID)
    assert runner.calls[2][-1] == f"{DEFAULT_SHA}:libs/demo/Dockerfile"
    # The Dockerfile's read and send, then the script's send and its run.
    assert runner.calls[5][-2:] == ("/bin/sh", f"{directory}/fill.sh")
    assert runner.timeouts[5] == image_fill.FILL_SECONDS
    assert _first_staged(feed) == (FeedKind.STAGED, BUILT)
    assert sum(detail == BUILT for _, detail in feed) == 1
