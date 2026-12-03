"""The shipped registry declares no project the operator retired.

On 2026-12-02 the operator retired eight MCPs projects ("i dont use those
ines", MCPs board task 968862de), and their rows left
``registry/projects/MCPs/``. The prepare-step counts in
``test_fleet_prepare_steps`` notice seven of them coming back, but
rcs-bridge's row declared no install and no test database, so nothing counted
it. This case names all eight, so a restored row of any of them fails here.

On 2026-12-03 the operator retired the two games, slime and idle ("i odnt use
them naymore", MCPs board task da2de05c), and their root and execution rows
left ``registry/projects/``. Their repositories stay readable, because
centipede's lift-lock.json pins files lifted from both.
"""

from __future__ import annotations

from tests._registry import shipped_workspace

#: The projects the operator retired, as the registry keyed them.
RETIRED = (
    "MCPs/brief-generator",
    "MCPs/coloring-book",
    "MCPs/irvine-parcel",
    "MCPs/login-probe",
    "MCPs/rcs-bridge",
    "MCPs/recap-generator",
    "MCPs/sms-gateway",
    "MCPs/voice-call",
    "idle",
    "idle/execution",
    "slime",
    "slime/execution",
)


def test_no_retired_project_is_declared() -> None:
    declared = shipped_workspace()["projects"]
    assert [name for name in RETIRED if name in declared] == []


def test_the_workspace_still_declares_its_live_neighbours() -> None:
    """The membership test above reads the same keys a live project has.

    netfile-mcp took sms-gateway's and login-probe's place in the capacity
    cases, so an empty answer above comes from the rows being gone, not from
    a key shape no project matches. centipede is keyed at the registry's
    root as slime and idle were, so it stands for that shape.
    """
    assert "MCPs/netfile-mcp" in shipped_workspace()["projects"]
    assert "centipede" in shipped_workspace()["projects"]
