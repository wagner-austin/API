"""Optional ``nix_check_environment`` field on project declarations (MCPs task f66a394d)."""

from __future__ import annotations

import pytest
from platform_core.json_utils import JSONObject, JSONTypeError, JSONValue

from fleet.contracts.nix_check_environment import decode_nix_check_environment
from fleet.contracts.project import decode_project_config, encode_project_config
from fleet.contracts.tags import NodeTag


def _project(**overrides: JSONValue) -> JSONObject:
    base: JSONObject = {
        "worker_ram_gb": 1.0,
        "minimum_workers": 1,
        "expected_minutes": 10,
        "required_tags": ["linux"],
        "source": None,
    }
    base.update(overrides)
    return base


def test_nix_check_environment_defaults_to_none_and_round_trips() -> None:
    absent = decode_project_config(_project())
    assert absent["nix_check_environment"] is None
    assert encode_project_config(absent)["nix_check_environment"] is None

    declared = decode_project_config(_project(nix_check_environment="freecad-check.nix"))
    assert declared["nix_check_environment"] == "freecad-check.nix"
    assert encode_project_config(declared)["nix_check_environment"] == "freecad-check.nix"
    assert decode_project_config(encode_project_config(declared)) == declared


@pytest.mark.parametrize(
    ("value", "reads_host", "tags", "match"),
    [
        (42, False, (NodeTag.LINUX,), "must be a string or null"),
        ("", False, (NodeTag.LINUX,), "repo-relative .nix file path"),
        ("/etc/check.nix", False, (NodeTag.LINUX,), "repo-relative .nix file path"),
        ("../escape.nix", False, (NodeTag.LINUX,), "repo-relative .nix file path"),
        ("Makefile", False, (NodeTag.LINUX,), "repo-relative .nix file path"),
        ("freecad-check.nix", True, (NodeTag.LINUX,), "must not be declared beside reads_host"),
        ("freecad-check.nix", False, (NodeTag.LINUX, NodeTag.GPU), "beside the gpu tag"),
    ],
)
def test_nix_check_environment_refuses_invalid_and_disallowed_declarations(
    value: JSONValue, reads_host: bool, tags: tuple[NodeTag, ...], match: str
) -> None:
    with pytest.raises(JSONTypeError, match=match):
        decode_nix_check_environment(value, reads_host=reads_host, required_tags=tags)
