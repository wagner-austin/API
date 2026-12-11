"""Talking to the dispatch queue: what goes on the wire, and what comes back.

The endpoint is a FAKE that speaks the real JSON-RPC-over-SSE shape, so what
is asserted is the request this package actually builds and the answer it can
actually read -- not a stubbed return value.
"""

from __future__ import annotations

import pathlib

import pytest
from platform_core.error_codes_tooling import StackEndpointErrorCode
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject, dump_json_str
from platform_core.mcp_testing import DECLARED_FLEET_URL, stack_endpoint_files
from platform_core.stack_endpoints import FLEET_SERVICE

from fleet.contracts.dispatch import ClosingStatus, DispatchLane, decode_job
from fleet.contracts.tags import NodeTag
from fleet.contracts.width_offer import WidthOffer
from fleet.core import _test_hooks, queue
from tests._queue_fakes import (
    DEFAULT_SHA,
    QUEUE_CREDENTIALS,
    RUNNER_IDENTITY,
    FakeEnv,
    FakeQueue,
    FakeRefusingQueue,
    queue_job,
)
from tests._specs import demo_document, spec_of

#: A queued spec's digest, which the claim names under ``specs``.
SPEC_DIGEST = spec_of(demo_document(minimum_workers=1))["digest"]


class TestCredentials:
    def test_reads_both_secrets_and_the_endpoint_from_the_stack_declaration(self) -> None:
        """The url must be the declaration's: a literal is what went stale
        when fleet-mcp left the hub (board task 60df277e)."""
        _test_hooks.env = FakeEnv(
            {
                queue.API_KEY_VARIABLE: "k",
                queue.TENANT_ID_VARIABLE: "t",
            }
        )
        read: list[pathlib.Path] = []
        files = stack_endpoint_files((FLEET_SERVICE,))

        def declaration(path: pathlib.Path) -> str:
            read.append(path)
            return files[path]

        _test_hooks.read_text = declaration

        credentials = queue.load_credentials()

        assert credentials["api_key"] == "k"
        assert credentials["tenant_id"] == "t"
        assert credentials["url"] == DECLARED_FLEET_URL
        assert read == [*files]

    def test_a_declaration_naming_no_fleet_url_is_refused(self) -> None:
        _test_hooks.env = FakeEnv(
            {
                queue.API_KEY_VARIABLE: "k",
                queue.TENANT_ID_VARIABLE: "t",
            }
        )

        def declaration(path: pathlib.Path) -> str:
            return dump_json_str({"units": {}})

        _test_hooks.read_text = declaration

        with pytest.raises(AppError) as raised:
            queue.load_credentials()

        assert raised.value.code is StackEndpointErrorCode.UNDECLARED

    def test_an_explicit_endpoint_overrides_the_default(self) -> None:
        _test_hooks.env = FakeEnv(
            {
                queue.API_KEY_VARIABLE: "k",
                queue.TENANT_ID_VARIABLE: "t",
                queue.URL_VARIABLE: "http://elsewhere:9000/mcp",
            }
        )

        assert queue.load_credentials()["url"] == "http://elsewhere:9000/mcp"

    def test_a_missing_api_key_names_where_its_value_comes_from(self) -> None:
        """A refusal that says only "unset" costs the operator a search."""
        _test_hooks.env = FakeEnv({queue.TENANT_ID_VARIABLE: "t"})

        with pytest.raises(AppError) as raised:
            queue.load_credentials()

        assert raised.value.code is FleetErrorCode.QUEUE_CREDENTIALS_MISSING
        assert "hpc-wake runs/credentials.env" in raised.value.message

    def test_a_missing_tenant_id_names_where_its_value_comes_from(self) -> None:
        _test_hooks.env = FakeEnv({queue.API_KEY_VARIABLE: "k"})

        with pytest.raises(AppError) as raised:
            queue.load_credentials()

        assert raised.value.code is FleetErrorCode.QUEUE_CREDENTIALS_MISSING
        assert "tenants row" in raised.value.message


class TestClaim:
    def test_an_empty_queue_answers_none(self) -> None:
        _test_hooks.http_post = FakeQueue([dump_json_str({"claimed": None})])

        assert (
            queue.claim_next(
                QUEUE_CREDENTIALS,
                lane=DispatchLane.HUB,
                tags=(),
                node=None,
                projects=None,
                specs=(),
                widths=(),
                lease_seconds=3600,
                identity=RUNNER_IDENTITY,
            )
            is None
        )

    def test_sends_the_lease_and_the_identity_and_omits_an_absent_node(self) -> None:
        """Omitting ``node`` is what a runner serving the whole fleet does;
        sending it as null would be a different request, and the tool's
        schema is strict about unknown and mistyped keys."""
        endpoint = FakeQueue([dump_json_str({"claimed": queue_job(status="claimed")})])
        _test_hooks.http_post = endpoint

        job = queue.claim_next(
            QUEUE_CREDENTIALS,
            lane=DispatchLane.NODE,
            tags=(NodeTag.LINUX, NodeTag.GPU),
            node=None,
            projects=None,
            specs=(),
            widths=(),
            lease_seconds=900,
            identity=RUNNER_IDENTITY,
        )

        assert job == {
            "job_id": "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa",
            "project": "libs/demo",
            "command": "check",
            "status": "claimed",
            "requested_node": None,
            "node": None,
            "run_id": "",
            "claimed_by": None,
            "claim_generation": 1,
            "submitted_by": "opus-dispatch-0905",
            "session_id": "11111111-aaaa-4aaa-8aaa-111111111111",
            "session_target": None,
            "session_reason": None,
            "sha": DEFAULT_SHA,
            "required_tags": (),
            "task_id": None,
            "message_id": None,
            "claimed_unix": None,
            "lease_expires_unix": None,
            "research_request": None,
            "live_run_request": None,
            "model": None,
            "test_filter": None,
            "project_spec": None,
        }
        assert endpoint.tools == ["dispatch_claim"]
        assert endpoint.arguments[0] == {
            "lane": "node",
            "tags": ["linux", "gpu"],
            "leaseSeconds": 900,
            **RUNNER_IDENTITY,
        }

    def test_a_node_scoped_runner_sends_its_node_and_the_projects_it_fits(self) -> None:
        """MCPs board task 939ec5c7: the queue offers it only those projects.
        MCPs board task 1964fc15: with the width it would grant each."""
        endpoint = FakeQueue([dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        queue.claim_next(
            QUEUE_CREDENTIALS,
            lane=DispatchLane.NODE,
            tags=(NodeTag.LINUX,),
            node="lavender",
            projects=("libs/demo", "tools/fleet"),
            specs=(SPEC_DIGEST,),
            widths=(
                WidthOffer(project="libs/demo", workers=4),
                WidthOffer(project="tools/fleet", workers=2),
            ),
            lease_seconds=900,
            identity=RUNNER_IDENTITY,
        )

        assert endpoint.arguments[0]["node"] == "lavender"
        assert endpoint.arguments[0]["lane"] == "node"
        assert endpoint.arguments[0]["projects"] == ["libs/demo", "tools/fleet"]
        # MCPs board task 30ca8546: a fitting spec is named by its digest.
        assert endpoint.arguments[0]["specs"] == [SPEC_DIGEST]
        assert endpoint.arguments[0]["widths"] == [
            {"project": "libs/demo", "workers": 4},
            {"project": "tools/fleet", "workers": 2},
        ]

    def test_a_hub_runner_sends_the_hub_lane_and_no_tags(self) -> None:
        endpoint = FakeQueue([dump_json_str({"claimed": None})])
        _test_hooks.http_post = endpoint

        queue.claim_next(
            QUEUE_CREDENTIALS,
            lane=DispatchLane.HUB,
            tags=(),
            node=None,
            projects=None,
            specs=(),
            widths=(),
            lease_seconds=900,
            identity=RUNNER_IDENTITY,
        )

        assert endpoint.arguments[0]["lane"] == "hub"
        assert endpoint.arguments[0]["tags"] == []
        assert "widths" not in endpoint.arguments[0]
        assert "specs" not in endpoint.arguments[0]


#: A job this runner holds, under its third claim.
HELD = decode_job(queue_job(status="claimed", claimGeneration=3), answer="a test's job")


class TestReport:
    def test_every_report_names_the_job_and_the_generation_it_was_read_under(self) -> None:
        """MCPs board task 8f130298: the queue refuses a report about an
        earlier claim's run by the generation, DISPATCH_CLAIM_STALE."""
        assert queue.report_target(HELD) == {
            "jobId": "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa",
            "claimGeneration": 3,
        }

    def test_start_names_the_node_and_the_ledger_run_id(self) -> None:
        """The run id is the JOIN between the queue row and this machine's own
        records. A start that omitted it would leave the two unlinkable."""
        endpoint = FakeQueue([dump_json_str({"job": queue_job(status="running", node="lavender")})])
        _test_hooks.http_post = endpoint

        job = queue.report_start(
            QUEUE_CREDENTIALS,
            job=HELD,
            node="lavender",
            run_id="libs-demo-lavender-1757000000",
            workers=4,
            lease_seconds=3600,
            identity=RUNNER_IDENTITY,
        )

        assert job["status"] == "running"
        assert endpoint.tools == ["dispatch_report"]
        assert endpoint.arguments[0]["action"] == "start"
        assert endpoint.arguments[0]["jobId"] == "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
        assert endpoint.arguments[0]["claimGeneration"] == 3
        assert endpoint.arguments[0]["runId"] == "libs-demo-lavender-1757000000"
        assert endpoint.arguments[0]["node"] == "lavender"
        # MCPs board task 1964fc15: the grant the queue's claim fit reads.
        assert endpoint.arguments[0]["workers"] == 4

    def test_progress_names_the_job_and_its_generation_beside_the_note(self) -> None:
        """MCPs board task 6f26aeb5: every argument, so a progress report that
        dropped the generation would no longer pass."""
        endpoint = FakeQueue([dump_json_str({"job": queue_job(status="running")})])
        _test_hooks.http_post = endpoint

        queue.report_progress(
            QUEUE_CREDENTIALS,
            job=HELD,
            note="phase: test",
            lease_seconds=900,
            identity=RUNNER_IDENTITY,
        )

        assert endpoint.tools == ["dispatch_report"]
        assert endpoint.arguments[0] == {
            "action": "progress",
            "jobId": "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa",
            "claimGeneration": 3,
            "note": "phase: test",
            "leaseSeconds": 900,
            **RUNNER_IDENTITY,
        }

    def test_close_sends_an_exit_code_when_there_is_one(self) -> None:
        endpoint = FakeQueue([dump_json_str({"job": queue_job(status="failed")})])
        _test_hooks.http_post = endpoint

        queue.report_close(
            QUEUE_CREDENTIALS,
            job=HELD,
            status=ClosingStatus.FAILED,
            exit_code=1,
            detail="make check exited 1",
            result=None,
            identity=RUNNER_IDENTITY,
        )

        assert endpoint.arguments[0]["claimGeneration"] == 3
        assert endpoint.arguments[0]["exitCode"] == 1
        assert endpoint.arguments[0]["status"] == "failed"
        assert "result" not in endpoint.arguments[0]

    def test_close_sends_a_check_s_typed_result_beside_its_line(self) -> None:
        """MCPs board task 601eef87: the queue stores it in the close's own transaction."""
        endpoint = FakeQueue([dump_json_str({"job": queue_job(status="failed")})])
        _test_hooks.http_post = endpoint
        result: JSONObject = {
            "runId": "libs-demo-lavender-1757000000",
            "node": "lavender",
            "failedCases": None,
        }

        queue.report_close(
            QUEUE_CREDENTIALS,
            job=HELD,
            status=ClosingStatus.FAILED,
            exit_code=1,
            detail="make check exited 1",
            result=result,
            identity=RUNNER_IDENTITY,
        )

        assert endpoint.arguments[0]["result"] == result

    def test_close_omits_the_exit_code_for_a_refusal(self) -> None:
        """``refused`` means the command never ran, so there is nothing to
        have exited -- and the queue REFUSES the pair if one is sent. Sending
        a zero here would turn every capacity refusal into a rejected report."""
        endpoint = FakeQueue([dump_json_str({"job": queue_job(status="refused")})])
        _test_hooks.http_post = endpoint

        queue.report_close(
            QUEUE_CREDENTIALS,
            job=HELD,
            status=ClosingStatus.REFUSED,
            exit_code=None,
            detail="no node had capacity",
            result=None,
            identity=RUNNER_IDENTITY,
        )

        assert "exitCode" not in endpoint.arguments[0]

    def test_a_tool_refusal_surfaces_with_its_own_message(self) -> None:
        """A runner reporting on a job it no longer holds must hear WHY. The
        SDK answers a thrown tool with ``isError`` and prose, so a client
        reading only the JSON-RPC error member would report a JSON fault."""
        endpoint = FakeRefusingQueue(
            "dispatch_report failed: DISPATCH_NOT_CLAIMANT: job aaaa is held by someone else"
        )
        _test_hooks.http_post = endpoint

        with pytest.raises(AppError) as raised:
            queue.report_close(
                QUEUE_CREDENTIALS,
                job=HELD,
                status=ClosingStatus.PASSED,
                exit_code=0,
                detail="green",
                result=None,
                identity=RUNNER_IDENTITY,
            )

        assert "DISPATCH_NOT_CLAIMANT" in raised.value.message
        assert endpoint.tools == ["dispatch_report"]
