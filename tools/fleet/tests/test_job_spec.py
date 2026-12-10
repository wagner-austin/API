"""A queued job's project spec on the wire, and the specs listing (MCPs board task 30ca8546).

The queue carries a spec as ``{text, digest}`` and matches a spec job by its
digest alone, so the runner decodes the digest strictly against its text and
keys the job by it (:func:`fleet.contracts.dispatch.claim_key`); the claim
pass reads every page of ``dispatch_queued_specs`` first.
"""

from __future__ import annotations

import pytest
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONValue, dump_json_str

from fleet.contracts.dispatch import claim_key, decode_job
from fleet.contracts.job_spec import decode_job_spec
from fleet.core import _test_hooks, queue_specs
from tests._queue_fakes import (
    QUEUE_CREDENTIALS,
    FakeQueue,
    queue_job,
    spec_row,
    specs_page,
    wire_spec,
)
from tests._specs import SPEC_ONLY_PROJECT, demo_document, spec_of
from tests.conftest import DEMO_PROJECT

SPEC = spec_of(demo_document(minimum_workers=1))
OTHER = spec_of(demo_document(minimum_workers=3))


class TestTheJobsSpec:
    def test_a_registry_job_is_keyed_by_its_project_and_a_spec_job_by_its_digest(self) -> None:
        registered = decode_job(queue_job(), answer="{}")
        carried = decode_job(queue_job(projectSpec=wire_spec(SPEC)), answer="{}")

        assert (registered["project_spec"], claim_key(registered)) == (None, DEMO_PROJECT)
        assert (carried["project_spec"], claim_key(carried)) == (SPEC, SPEC["digest"])

    def test_a_job_without_the_field_is_refused_as_a_moved_contract(self) -> None:
        row = queue_job()
        del row["projectSpec"]

        with pytest.raises(AppError) as raised:
            decode_job(row, answer="the answer")

        assert raised.value.code is FleetErrorCode.QUEUE_ANSWER_MALFORMED
        assert "a job has no projectSpec field" in raised.value.message

    @pytest.mark.parametrize(
        ("value", "detail"),
        [
            ("text", "a project spec is str, not an object"),
            (
                {"text": SPEC["text"], "digest": "ABC"},
                "project spec digest 'ABC' is not sha256 hex",
            ),
            (
                {"text": SPEC["text"], "digest": OTHER["digest"]},
                f"project spec digest {OTHER['digest']} is not its text's",
            ),
        ],
    )
    def test_a_spec_whose_digest_is_not_its_text_s_is_refused(
        self, value: JSONValue, detail: str
    ) -> None:
        with pytest.raises(AppError) as raised:
            decode_job_spec(value, answer="the answer")

        assert raised.value.code is FleetErrorCode.QUEUE_ANSWER_MALFORMED
        assert detail in raised.value.message


class TestTheListing:
    def test_every_page_is_read_in_order_with_the_tool_s_own_page_size(self) -> None:
        endpoint = FakeQueue(
            [],
            spec_pages=[
                specs_page([spec_row(DEMO_PROJECT, SPEC)], 1),
                specs_page([spec_row(SPEC_ONLY_PROJECT, OTHER)], None),
            ],
        )
        _test_hooks.http_post = endpoint

        read = queue_specs.queued_specs(QUEUE_CREDENTIALS)

        assert read == (
            queue_specs.QueuedSpec(project=DEMO_PROJECT, spec=SPEC),
            queue_specs.QueuedSpec(project=SPEC_ONLY_PROJECT, spec=OTHER),
        )
        assert endpoint.spec_reads == [
            {"offset": 0, "limit": queue_specs.SPECS_PAGE_LIMIT},
            {"offset": 1, "limit": queue_specs.SPECS_PAGE_LIMIT},
        ]

    def test_a_page_naming_itself_next_is_refused_rather_than_read_forever(self) -> None:
        _test_hooks.http_post = FakeQueue([], spec_pages=[specs_page([], 0)])

        with pytest.raises(AppError) as raised:
            queue_specs.queued_specs(QUEUE_CREDENTIALS)

        assert raised.value.code is FleetErrorCode.QUEUE_ANSWER_MALFORMED
        assert "the page at offset 0 names offset 0 next" in raised.value.message

    @pytest.mark.parametrize(
        ("answer", "detail"),
        [
            (dump_json_str({"specs": {}, "pagination": {}}), "'specs' is dict, not an array"),
            (dump_json_str({"specs": [7], "pagination": {}}), "a spec row is int, not an object"),
        ],
    )
    def test_a_listing_of_another_shape_is_refused(self, answer: str, detail: str) -> None:
        with pytest.raises(AppError) as raised:
            queue_specs.decode_specs_page(answer)

        assert raised.value.code is FleetErrorCode.QUEUE_ANSWER_MALFORMED
        assert detail in raised.value.message
