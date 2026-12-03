"""Stack admission refuses an absent or invalid distributor inventory.

The existing real shell probe fixture supplies a daemon that answers every
old network/image ask successfully. That must not replace the distributor's
verified inventory (board task 404747c3).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_dialect_linux import fields_of
from tests.test_dialect_linux_stack import _run_with_docker


@pytest.mark.host_linux
@pytest.mark.parametrize(
    "inventory",
    [None, "{", "{}", '{"version":1,"network":"mcp-network","images":[]}'],
)
def test_a_daemon_alone_cannot_replace_the_distributor_inventory(
    tmp_path: Path, inventory: str | None
) -> None:
    """Missing, malformed, incomplete and empty inventories grant no stack tag."""
    if inventory is not None:
        (tmp_path / "test-images.json").write_text(inventory, encoding="utf-8")
    fields = fields_of(_run_with_docker(tmp_path, 0, 0))
    assert fields["stack"] == "no="
    assert fields["testdb"] == "no="
    assert list(fields)[-2:] == ["apt-get", "pipx"]
