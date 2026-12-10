"""Reading the project specs the queue's claimable checks carry.

A node runner names what it fits before it claims, and a check carrying its
own project spec is fitted from that spec, which no registry it rolled holds
(MCPs board tasks 7d5eaa8b and 30ca8546). So each claim pass first reads
fleet-mcp's ``dispatch_queued_specs``: each distinct (project, spec) of a
claimable check once, ordered by project and digest, every page of it.
"""

from __future__ import annotations

from typing import Final

from platform_core.json_utils import JSONObject
from platform_core.mcp_client import McpCredentials, call_mcp_tool
from typing_extensions import TypedDict

from fleet.contracts.job_spec import JobSpec, decode_job_spec
from fleet.contracts.listing import decode_next_offset
from fleet.contracts.queue_answer import envelope, malformed, require_str
from fleet.core import _test_hooks

#: The page size asked for: the tool's own maximum, so a walk makes as few
#: calls as it allows; a page the tool's budget cuts says where to go on.
SPECS_PAGE_LIMIT: Final = 100


class QueuedSpec(TypedDict):
    """One spec a claimable check carries, with the project it is of.

    Attributes:
        project: The job's project key.
        spec: Its text and digest.
    """

    project: str
    spec: JobSpec


def decode_specs_page(answer: str) -> tuple[tuple[QueuedSpec, ...], int | None]:
    """Decode one ``dispatch_queued_specs`` answer.

    Args:
        answer: The tool's text.

    Returns:
        The page's specs, and the offset of the next page or None.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when the answer is not the
            documented shape or a spec's digest is not its text's.
    """
    rows = envelope(answer, "specs")
    if not isinstance(rows, list):
        raise malformed(f"'specs' is {type(rows).__name__}, not an array", answer=answer)
    specs: list[QueuedSpec] = []
    for row in rows:
        if not isinstance(row, dict):
            raise malformed(f"a spec row is {type(row).__name__}, not an object", answer=answer)
        specs.append(
            QueuedSpec(
                project=require_str(row, "project", answer=answer),
                spec=decode_job_spec(row, answer=answer),
            )
        )
    return tuple(specs), decode_next_offset(answer)


def queued_specs(credentials: McpCredentials) -> tuple[QueuedSpec, ...]:
    """Read every project spec the queue's claimable checks carry.

    Args:
        credentials: Endpoint and headers.

    Returns:
        Each (project, spec) once, ordered by project and digest.

    Raises:
        AppError: Any transport or contract failure from the underlying call,
            or ``QUEUE_ANSWER_MALFORMED`` when a page's next offset does not
            move past its own, which would ask for the same page forever.
    """
    read: list[QueuedSpec] = []
    offset: int | None = 0
    while offset is not None:
        arguments: JSONObject = {"offset": offset, "limit": SPECS_PAGE_LIMIT}
        answer = call_mcp_tool(
            _test_hooks.http_post, credentials, "dispatch_queued_specs", arguments
        )
        page, following = decode_specs_page(answer)
        if following is not None and following <= offset:
            raise malformed(
                f"the page at offset {offset} names offset {following} next", answer=answer
            )
        read.extend(page)
        offset = following
    return tuple(read)


__all__ = ["SPECS_PAGE_LIMIT", "QueuedSpec", "decode_specs_page", "queued_specs"]
