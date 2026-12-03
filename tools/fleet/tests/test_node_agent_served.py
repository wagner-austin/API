"""A claim tick gives back a served job its host does not yet run (MCPs board task 8cc767c5).

The whole tick, through :func:`fleet.cli.node_agent.main`: the probes and
the reads of the rolled ref answer from a script, as the other claim cases
script them, and the served gate's own commands run for real (the hub's git
against a real repository, and the host's ``sh`` over the line ssh sends;
:class:`tests._hub_and_node.HubAndNode`). The host answers ready when the
runner asks before its claim and unready when it asks again for the job the
queue handed it, as a deploy that began between the two would. The job is
given back queued, before anything of it is staged, so its lane never
starts and no second of the wait is charged to it.
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence

import pytest
from platform_core.json_utils import JSONObject, dump_json_str

from fleet.cli import _config, node_agent, node_served
from fleet.core import _test_hooks
from fleet.core.workspace_files import read_workspace_document
from tests._hub_and_node import HubAndNode
from tests._node_agent_fixtures import (
    NOTHING_LAUNCHED,
    PROBED,
    SERVED_HOLDING_NOTHING,
    _credentials_in_env,
    node_argv,
)
from tests._queue_fakes import FakeQueue, listing_page, queue_job
from tests._registry import write_registry
from tests._roll_reads import roll_read
from tests._served_fixtures import (
    MCPS_REMOTE,
    SERVED_PROJECT,
    answering_checkout,
    asked,
    served_document,
    served_remote,
)
from tests.conftest import FakeRun

__all__ = ["_credentials_in_env"]

#: What lavender answers before the claim, and once the job is handed over.
READY = "served-ready: ready: lavender runs it and no fleet hold runs there"
UNREADY = "served-ready: unready: lavender: a fleet hold runs there"


class ServedTick:
    """The gate's git and ssh for real; every other command from a script.

    Satisfies :class:`~fleet.core._test_hooks.RunProtocol`. A git command
    naming the hub's mirrors directory and an ssh asking ``served-ready``
    go to :class:`HubAndNode`; the rest (the probes, the reads of the
    rolled ref) to :class:`FakeRun`, in its order.

    Attributes:
        real: The hub and node.
        scripted: The scripted commands.
        mirrors: The workspace's mirrors directory.
    """

    real: HubAndNode
    scripted: FakeRun
    mirrors: str

    def __init__(self, real: HubAndNode, scripted: FakeRun, mirrors: pathlib.Path) -> None:
        """Route between the two.

        Args:
            real: The hub and node.
            scripted: The scripted commands.
            mirrors: The workspace's mirrors directory.
        """
        self.real = real
        self.scripted = scripted
        self.mirrors = str(mirrors)

    def __call__(
        self,
        argv: Sequence[str],
        *,
        timeout_seconds: int,
        stdin_bytes: bytes | None = None,
        unset_env: Sequence[str] = (),
        set_env: Sequence[tuple[str, str]] = (),
    ) -> _test_hooks.CommandResult:
        """Run one command where it belongs.

        Args:
            argv: The command.
            timeout_seconds: Its deadline.
            stdin_bytes: Its standard input.
            unset_env: Variables it withholds.
            set_env: Variables it sets.

        Returns:
            What it did.
        """
        gate_git = argv[0] == "git" and any(word.startswith(self.mirrors) for word in argv)
        gate_ssh = argv[0] == "ssh" and "served-ready" in argv[-1]
        if gate_git or gate_ssh:
            return self.real(
                argv,
                timeout_seconds=timeout_seconds,
                stdin_bytes=stdin_bytes,
                unset_env=unset_env,
                set_env=set_env,
            )
        return self.scripted(
            argv,
            timeout_seconds=timeout_seconds,
            stdin_bytes=stdin_bytes,
            unset_env=unset_env,
            set_env=set_env,
        )


def test_a_served_job_handed_over_before_its_host_runs_it_is_given_back_unstaged(
    config_path: pathlib.Path, tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    remote = served_remote(tmp_path)
    answering_checkout(remote["checkout"], READY, UNREADY)
    document: JSONObject = read_workspace_document(config_path)
    document["projects"] = {SERVED_PROJECT: served_document()}
    write_registry(config_path, document)
    loaded = _config.load_workspace({_config.CONFIG_FLAG: str(config_path)})
    scripted = FakeRun([*PROBED, *roll_read(config_path), *roll_read(config_path)])
    _test_hooks.run = ServedTick(
        HubAndNode(remote["repo"], remote=MCPS_REMOTE, reachable=True), scripted, loaded.mirrors
    )
    queued = queue_job(project=SERVED_PROJECT, sha=remote["head"])
    # The collect pass lists this node's claims first (none), as in
    # test_node_roll's give-back; the served gate's listing of the queue is second.
    queue = FakeQueue(
        [
            dump_json_str({"jobs": []}),
            listing_page([queued], None),
            dump_json_str({"claimed": {**queued, "status": "claimed"}}),
            dump_json_str({"job": queued}),
        ]
    )
    _test_hooks.http_post = queue

    with caplog.at_level("INFO"):
        assert node_agent.main(node_argv(config_path)) == 0

    assert queue.tools == ["dispatch_list", "dispatch_list", "dispatch_claim", "dispatch_report"]
    assert queue.arguments[1]["project"] == SERVED_PROJECT
    assert queue.arguments[2]["projects"] == [SERVED_PROJECT]
    given_back = queue.arguments[3]
    assert given_back["action"] == "lost"
    assert str(given_back["detail"]).startswith(
        f"{node_served.UNREADY_CODE}: lavender was handed {queued['id']} before it runs that "
        "commit: lavender: a fleet hold runs there;"
    )
    assert asked(remote["checkout"]) == [["served-ready", "--commits", remote["head"]]] * 2
    assert len(scripted.calls) == len(PROBED) + 2 * len(roll_read(config_path))
    messages = [record.getMessage() for record in caplog.records]
    assert messages[-2:] == [NOTHING_LAUNCHED, SERVED_HOLDING_NOTHING]
