"""Decoding ``dispatch_list`` answers row by row (MCPs board task 9f320b7e).

A row the runner cannot read is refused alone, named by its job id with the
defect and echoing that row, and every other row is read; only the answer's
own shape refuses the whole listing.
"""

from __future__ import annotations

import pytest
from platform_core.errors import AppError, FleetErrorCode
from platform_core.json_utils import JSONObject, JSONValue, dump_json_str

from fleet.contracts.listing import decode_listing, decode_listing_page
from tests._queue_fakes import queue_job

#: A second job id, beside the fixture's default.
OTHER_JOB_ID = "bbbbbbbb-2222-4222-8222-bbbbbbbbbbbb"

#: A cancelled row still requiring the tag MCPs migration 1135 retired.
RETIRED_TAG_ROW: JSONObject = queue_job(
    id=OTHER_JOB_ID, status="cancelled", requiredTags=["linux", "stack"]
)


def answer(body: JSONObject) -> str:
    """Render a tool answer.

    Args:
        body: The envelope object.

    Returns:
        Its JSON text.
    """
    return dump_json_str(body)


def echoed(row: JSONValue) -> str:
    """The tail of a refusal that echoes one row as it arrived.

    Args:
        row: The wire row.

    Returns:
        ``Received: `` and the row's text, cut where every refusal cuts it.
    """
    return f"Received: {dump_json_str(row)[:400]}"


class TestRows:
    def test_a_listing_decodes_every_row(self) -> None:
        listing = decode_listing(
            answer({"jobs": [queue_job(), queue_job(id=OTHER_JOB_ID)], "pagination": {"total": 2}})
        )

        assert [job["job_id"] for job in listing["jobs"]] == [
            "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa",
            OTHER_JOB_ID,
        ]
        assert listing["refused"] == ()

    def test_an_empty_listing_decodes_to_nothing(self) -> None:
        assert decode_listing(answer({"jobs": []})) == {"jobs": (), "refused": ()}

    def test_a_listing_that_is_not_an_array_is_refused(self) -> None:
        with pytest.raises(AppError) as raised:
            decode_listing(answer({"jobs": {"not": "an array"}}))

        assert raised.value.code is FleetErrorCode.QUEUE_ANSWER_MALFORMED
        assert "'jobs' is dict, not an array" in raised.value.message


class TestOneRowRefusedAlone:
    def test_a_retired_tag_refuses_its_row_and_the_good_row_is_read(self) -> None:
        listing = decode_listing(answer({"jobs": [RETIRED_TAG_ROW, queue_job()]}))

        assert [job["job_id"] for job in listing["jobs"]] == [
            "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
        ]
        assert [row["job"] for row in listing["refused"]] == [OTHER_JOB_ID]
        defect = listing["refused"][0]["defect"]
        assert "requiredTags[1] 'stack' is not one of linux, " in defect
        assert defect.endswith(echoed(RETIRED_TAG_ROW))

    def test_a_malformed_research_reference_refuses_its_row(self) -> None:
        """Its decoder raises ValueError, which is this row's refusal too,
        not an exception that ends the listing."""
        research = queue_job(
            id=OTHER_JOB_ID,
            command="research",
            project="research/wrds",
            sha=None,
            researchRequest={"backend": "wrds", "specSha256": "bad", "attempt": "pilot-1"},
        )

        listing = decode_listing(answer({"jobs": [queue_job(), research]}))

        assert [job["job_id"] for job in listing["jobs"]] == [
            "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
        ]
        assert [row["job"] for row in listing["refused"]] == [OTHER_JOB_ID]
        assert (
            "field 'researchRequest' is refused: RESEARCH_REFERENCE_DIGEST"
            in listing["refused"][0]["defect"]
        )

    @pytest.mark.parametrize(
        ("row", "complaint"),
        [
            ("a job", "a job is str, not an object"),
            (queue_job(id=7), "field 'id'"),
        ],
    )
    def test_a_row_naming_no_job_id_is_named_by_its_place(
        self, row: JSONValue, complaint: str
    ) -> None:
        listing = decode_listing(answer({"jobs": [queue_job(), row]}))

        assert len(listing["jobs"]) == 1
        assert [refused["job"] for refused in listing["refused"]] == ["row 1"]
        assert complaint in listing["refused"][0]["defect"]
        assert listing["refused"][0]["defect"].endswith(echoed(row))


class TestPages:
    def test_a_page_carries_its_jobs_and_where_the_next_begins(self) -> None:
        page = decode_listing_page(
            answer({"jobs": [queue_job()], "pagination": {"hasMore": True, "nextOffset": 100}})
        )

        assert [job["job_id"] for job in page["jobs"]] == ["aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"]
        assert page["next_offset"] == 100

    def test_the_last_page_says_so_with_null(self) -> None:
        page = decode_listing_page(answer({"jobs": [], "pagination": {"nextOffset": None}}))

        assert page == {"jobs": (), "refused": (), "next_offset": None}

    def test_a_page_carries_its_refused_rows(self) -> None:
        page = decode_listing_page(
            answer({"jobs": [RETIRED_TAG_ROW, queue_job()], "pagination": {"nextOffset": None}})
        )

        assert len(page["jobs"]) == 1
        assert [row["job"] for row in page["refused"]] == [OTHER_JOB_ID]

    @pytest.mark.parametrize(
        ("pagination", "complaint"),
        [
            ({"nextOffset": "100"}, "'nextOffset' is str, not a whole number or null"),
            ({"nextOffset": True}, "'nextOffset' is bool, not a whole number or null"),
            ({"hasMore": False}, "'nextOffset' is bool, not a whole number or null"),
        ],
    )
    def test_an_offset_that_is_not_a_whole_number_or_null_is_refused(
        self, pagination: JSONObject, complaint: str
    ) -> None:
        """An absent member is refused as well, and not read as the last
        page: a reader that stopped there would miss every later page."""
        with pytest.raises(AppError) as raised:
            decode_listing_page(answer({"jobs": [], "pagination": pagination}))

        assert raised.value.code is FleetErrorCode.QUEUE_ANSWER_MALFORMED
        assert complaint in raised.value.message

    def test_a_pagination_that_is_not_an_object_is_refused(self) -> None:
        with pytest.raises(AppError) as raised:
            decode_listing_page(answer({"jobs": [], "pagination": [100]}))

        assert "'pagination' is list, not an object" in raised.value.message
