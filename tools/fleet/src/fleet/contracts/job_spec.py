"""The project spec a queued check carries in place of a registry file.

WHY (MCPs board tasks 7d5eaa8b and 30ca8546, DECISION ca7d9e0b of d01e98e2).
A service's fleet facts move out of this package's ``registry/projects`` and
into the service's own manifest; its submitter renders them as this
package's project JSON and the queue carries that text on the job, with the
sha256 of the text as its digest (MCPs mig 1139). The queue matches such a
job only by that digest, never by its project's name, so the digest is the
key a runner fits it and claims it by (:func:`claim_key`).

ONLY THE TEXT AND ITS DIGEST ARE DECODED HERE. The text is this runner's own
project schema, decoded against the rolled registry by
:mod:`fleet.core.spec_plans` where a spec this runner cannot read is a job
refused or a candidate left out, never an answer that stops the tick.
"""

from __future__ import annotations

import hashlib
import re
from typing import Final

from platform_core.json_utils import JSONObject, JSONValue
from typing_extensions import TypedDict

from fleet.contracts.queue_answer import malformed, require_str

#: A spec's digest: the lowercase sha256 hex of its text (MCPs mig 1139's CHECK).
DIGEST_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")


class JobSpec(TypedDict):
    """A project spec as the queue carries it.

    Attributes:
        text: The spec's canonical JSON, this package's project JSON.
        digest: The sha256 hex of ``text``.
    """

    text: str
    digest: str


def spec_digest(text: str) -> str:
    """The digest the queue keys a spec by.

    Args:
        text: The spec's canonical JSON.

    Returns:
        The lowercase sha256 hex of its UTF-8 bytes.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decode_job_spec(value: JSONValue, *, answer: str) -> JobSpec:
    """Decode one ``{text, digest}`` object, its digest checked against its text.

    Args:
        value: The object.
        answer: The whole answer, for the error message.

    Returns:
        The spec.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when it is not an object of two
            strings, the digest is not sha256 hex, or it is not the text's.
    """
    if not isinstance(value, dict):
        raise malformed(f"a project spec is {type(value).__name__}, not an object", answer=answer)
    text = require_str(value, "text", answer=answer)
    digest = require_str(value, "digest", answer=answer)
    if DIGEST_PATTERN.fullmatch(digest) is None:
        raise malformed(f"project spec digest {digest!r} is not sha256 hex", answer=answer)
    if spec_digest(text) != digest:
        raise malformed(f"project spec digest {digest} is not its text's", answer=answer)
    return JobSpec(text=text, digest=digest)


def decode_optional_job_spec(row: JSONObject, *, answer: str) -> JobSpec | None:
    """Read a job's ``projectSpec``: a spec, or an explicit ``null``.

    Args:
        row: The job object.
        answer: The whole answer, for the error message.

    Returns:
        The spec, or None for a job that takes its project from the registry.

    Raises:
        AppError: ``QUEUE_ANSWER_MALFORMED`` when the key is missing, or as
            :func:`decode_job_spec`.
    """
    if "projectSpec" not in row:
        raise malformed("a job has no projectSpec field", answer=answer)
    value = row["projectSpec"]
    return None if value is None else decode_job_spec(value, answer=answer)


__all__ = [
    "DIGEST_PATTERN",
    "JobSpec",
    "decode_job_spec",
    "decode_optional_job_spec",
    "spec_digest",
]
