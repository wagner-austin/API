"""The workspace's ``rendered_remotes`` and what its decoder refuses (MCPs board task bdb69009).

Each refusal's words name the key the case spoiled, written by hand; the
round trip runs the real workspace codec over the case's own remotes.
"""

from __future__ import annotations

import pytest
from platform_core.json_utils import JSONObject, JSONTypeError, JSONValue

from fleet.contracts.rendered_remotes import decode_rendered_remotes
from fleet.contracts.workspace import decode_fleet_workspace, encode_fleet_workspace
from tests.conftest import workspace_document

#: Two remotes in the grammar, neither a real repository.
FIRST = "https://example.invalid/owner/first.git"
SECOND = "ssh://git@example.invalid/owner/second.git"


def _settings(value: JSONValue) -> JSONObject:
    """A workspace object whose ``rendered_remotes`` is ``value``.

    Args:
        value: The field's value.

    Returns:
        The object.
    """
    return {"rendered_remotes": value}


class TestTheDecoder:
    def test_reads_each_remote_in_declaration_order(self) -> None:
        assert decode_rendered_remotes(_settings([SECOND, FIRST])) == (SECOND, FIRST)

    def test_an_empty_list_says_every_project_is_a_registry_file(self) -> None:
        assert decode_rendered_remotes(_settings([])) == ()

    def test_a_workspace_without_the_key_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="workspace must declare rendered_remotes"):
            decode_rendered_remotes({})

    def test_a_value_that_is_no_list_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="workspace must declare rendered_remotes"):
            decode_rendered_remotes(_settings(FIRST))

    def test_an_item_that_is_no_string_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="rendered_remotes must hold remotes, got 3"):
            decode_rendered_remotes(_settings([FIRST, 3]))

    def test_a_remote_outside_the_grammar_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match="rendered_remotes must be an https://"):
            decode_rendered_remotes(_settings(["first; rm -rf /"]))

    def test_a_repeated_remote_is_refused(self) -> None:
        with pytest.raises(JSONTypeError, match=f"rendered_remotes names {FIRST} twice"):
            decode_rendered_remotes(_settings([FIRST, FIRST]))


class TestTheWorkspace:
    def test_the_remotes_survive_encode_then_decode(self) -> None:
        document = workspace_document()
        document["rendered_remotes"] = [FIRST, SECOND]

        decoded = decode_fleet_workspace(document)

        assert decoded["rendered_remotes"] == (FIRST, SECOND)
        assert encode_fleet_workspace(decoded)["rendered_remotes"] == [FIRST, SECOND]
