"""The dispatch queue's ``dispatch_list`` answers, decoded one row at a time.

ONE ROW THE RUNNER CANNOT READ IS REFUSED ALONE (MCPs board task 9f320b7e).
Every row was decoded as part of its answer, so a single row naming a word
:class:`fleet.contracts.tags.NodeTag` no longer carries refused the whole
listing. On 2026-12-10 from 06:50Z six cancelled jobs fleet-node-diphtheria
had held still required the retired ``stack`` tag (MCPs board task
ed5c4531, migration 1135), and every diphtheria tick that walked its
cancelled jobs (:func:`fleet.core.queue_listing.cancelled_page`) ended on
``QUEUE_ANSWER_MALFORMED``, so the node took no work while idle; migration
873 recorded the same failure for ``windows`` and ``elevated`` on
2026-10-26. So a row :func:`fleet.contracts.dispatch.decode_job` refuses is
returned beside the rows it reads, named by its job id with the defect,
echoing that row rather than the whole answer, and the listing's reader
names it in its log and goes on with every other row.

The answer's own shape is still refused whole: a ``jobs`` that is not an
array, or a ``pagination`` block a reader cannot follow, leaves no row to
go on with.
"""

from __future__ import annotations

from platform_core.errors import AppError
from platform_core.json_utils import JSONValue, dump_json_str
from typing_extensions import TypedDict

from fleet.contracts.dispatch import DispatchJob, decode_job
from fleet.contracts.queue_answer import envelope, malformed


class RefusedRow(TypedDict):
    """One row of a listing that could not be read.

    Attributes:
        job: The row's job id, or ``row <index>`` for a row naming none.
        defect: The refusal, echoing the row.
    """

    job: str
    defect: str


class Listing(TypedDict):
    """A ``dispatch_list`` answer's rows, read and refused.

    Attributes:
        jobs: The rows read, newest first as the tool returns them.
        refused: The rows refused, in the same order.
    """

    jobs: tuple[DispatchJob, ...]
    refused: tuple[RefusedRow, ...]


class ListingPage(TypedDict):
    """One page of a ``dispatch_list`` answer, with where the next begins.

    Attributes:
        jobs: The page's rows read, newest first as the tool returns them.
        refused: The page's rows refused.
        next_offset: The ``offset`` that asks for the following page, or
            None on the last one.
    """

    jobs: tuple[DispatchJob, ...]
    refused: tuple[RefusedRow, ...]
    next_offset: int | None


def _row_name(row: JSONValue, index: int) -> str:
    """Name a row for its refusal: its job id, else its place in the answer."""
    job_id = row.get("id") if isinstance(row, dict) else None
    return job_id if isinstance(job_id, str) else f"row {index}"


def decode_listing(answer: str) -> Listing:
    """Decode a ``dispatch_list`` answer's rows, refusing each unreadable one alone.

    The pagination block is deliberately ignored: this reads a runner's own
    held work, bounded by how many jobs one runner can hold, or the first
    page of the waiting ones, and a page boundary there would mean the queue
    had already gone wrong in a way a second page would not fix.

    Args:
        answer: The tool's text.

    Returns:
        The rows read and the rows refused.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when ``jobs`` is absent or not
            an array.
    """
    rows = envelope(answer, "jobs")
    if not isinstance(rows, list):
        raise malformed(f"'jobs' is {type(rows).__name__}, not an array", answer=answer)
    jobs: list[DispatchJob] = []
    refused: list[RefusedRow] = []
    for index, row in enumerate(rows):
        try:
            jobs.append(decode_job(row, answer=dump_json_str(row)))
        except AppError as refusal:
            refused.append(RefusedRow(job=_row_name(row, index), defect=refusal.message))
    return Listing(jobs=tuple(jobs), refused=tuple(refused))


def decode_listing_page(answer: str) -> ListingPage:
    """Decode a ``dispatch_list`` answer that may run past one page.

    :func:`decode_listing` ignores the pagination block because what it
    reads is bounded. The jobs cancelled under a runner, or one submitter's
    jobs of a project, are not bounded that way, they accumulate for as long
    as the fleet runs, so a reader of those needs the block, and a page
    boundary there is ordinary rather than a sign the queue went wrong.

    Args:
        answer: The tool's text.

    Returns:
        The page.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when the answer's shape is not
            readable, including a ``nextOffset`` that is neither a whole
            number nor null.
    """
    next_offset = decode_next_offset(answer)
    listing = decode_listing(answer)
    return ListingPage(jobs=listing["jobs"], refused=listing["refused"], next_offset=next_offset)


def decode_next_offset(answer: str) -> int | None:
    """Read where a paged dispatch answer's next page begins.

    The one reader of the ``pagination`` block every paged ``dispatch_*``
    list answers with (the ``tool-paging`` contract): ``dispatch_list``'s
    pages here, and ``dispatch_queued_specs``'s (:mod:`fleet.core.queue_specs`).

    Args:
        answer: The tool's text.

    Returns:
        The ``offset`` that asks for the following page, or None on the last.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when ``pagination`` is not an
            object, or its ``nextOffset`` is neither a whole number nor null.
    """
    pagination = envelope(answer, "pagination")
    if not isinstance(pagination, dict):
        raise malformed(
            f"'pagination' is {type(pagination).__name__}, not an object", answer=answer
        )
    value = pagination.get("nextOffset", False)
    if value is None or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    raise malformed(
        f"'nextOffset' is {type(value).__name__}, not a whole number or null", answer=answer
    )


__all__ = [
    "Listing",
    "ListingPage",
    "RefusedRow",
    "decode_listing",
    "decode_listing_page",
    "decode_next_offset",
]
