"""A shared virtualenv's launch fills its lock before the lease (MCPs board task 1123a7e6).

The demo project declared ``shared_venv`` with one ``poetry install`` deps
step: the launcher sends the commit's two files and runs the fill on the
node after the job is prepared and before its lease is taken, then records
what the node said as the run's first staged line.
"""

from __future__ import annotations

import pathlib

from platform_core.json_utils import dump_json_str, require_dict

from fleet.cli import _config
from fleet.cli.node_launch import Launcher
from fleet.cli.node_prepare import Admitted
from fleet.contracts.dispatch import decode_job
from fleet.contracts.feed import FeedKind
from fleet.contracts.source import InstallStep
from fleet.contracts.workspace import require_project
from fleet.core import _test_hooks, names, queue, records, staging, venv_fill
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


def test_the_fill_runs_between_the_prepare_and_the_lease_and_is_the_runs_first_staged_line(
    sourced_config: pathlib.Path,
) -> None:
    document = sourced_document((DEPS,))
    demo = require_dict(require_dict(document, "projects"), "libs/demo")
    demo["shared_venv"] = True
    write_registry(sourced_config, document)
    digest = staging.digest(prebuilt_export(sourced_config))
    steps = launch_steps(digest, registry=sourced_config, commit_present=True)
    fill = [ok("[tool.poetry]\n"), ok(""), ok("[[package]]\n"), ok(""), ok(""), ok(f"{FILLED}\n")]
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
    directory = venv_fill.fill_directory(node["stage_root"], DEFAULT_JOB_ID)
    assert runner.calls[2][-1] == f"{DEFAULT_SHA}:libs/demo/pyproject.toml"
    # The two files' reads and sends, then the script's send and its run.
    assert runner.calls[7][-2:] == ("/bin/sh", f"{directory}/fill.sh")
    assert runner.timeouts[7] == venv_fill.FILL_SECONDS
    feed = [(row["kind"], row["detail"]) for row in records.read_feed(loaded.feed)]
    leased = [kind for kind, _ in feed].index(FeedKind.LEASED)
    assert feed[leased + 1] == (FeedKind.STAGED, FILLED)
    assert sum(detail == FILLED for _, detail in feed) == 1
