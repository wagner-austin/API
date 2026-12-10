"""Synthetic project specs, as a submitter renders them (MCPs board task 30ca8546).

A spec is this package's project JSON carried on a queued job with the
sha256 of its text, so these build one from a project document and nothing
else: the digest is computed by hashlib here, independently of the decoder
under test.
"""

from __future__ import annotations

import hashlib

from platform_core.json_utils import JSONObject, JSONValue, dump_json_str

from fleet.contracts.job_spec import JobSpec
from tests.conftest import workspace_document

#: A project key no registry fixture registers: a spec is its only declaration.
SPEC_ONLY_PROJECT = "services/spec-only"


def spec_of(document: JSONObject) -> JobSpec:
    """A spec of one project document.

    Args:
        document: The project's JSON, as a registry file would hold it.

    Returns:
        Its text and the sha256 hex of that text.
    """
    text = dump_json_str(document)
    return JobSpec(text=text, digest=hashlib.sha256(text.encode("utf-8")).hexdigest())


def demo_document(**overrides: JSONValue) -> JSONObject:
    """The shared workspace's demo project document, some fields changed.

    Args:
        **overrides: Fields to vary.

    Returns:
        A fresh project document.
    """
    projects = workspace_document()["projects"]
    assert isinstance(projects, dict)
    project = projects["libs/demo"]
    assert isinstance(project, dict)
    return {**project, **overrides}
