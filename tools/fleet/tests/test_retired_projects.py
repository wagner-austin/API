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

On 2026-12-10 the operator archived print-mcp ("is thebprinter mcp blocjing
things? can if so we can archive it.", MCPs board task 2984b726), at the MCPs
tag archive/2026-12-10-print-mcp, so lenovold, the printer's host, can leave.

On 2026-12-10 tools/maketools-execution left too: API runs no service, so
the service deploy gate its compose deploy case served went with API's root
compose stack ("cleaning up as much as we can", MCPs board task 9d382464).
"""

from __future__ import annotations

from tests._registry import shipped_workspace

#: The projects the operator retired, as the registry keyed them.
RETIRED = (
    "MCPs/brief-generator",
    "MCPs/coloring-book",
    "MCPs/irvine-parcel",
    "MCPs/login-probe",
    "MCPs/print-mcp",
    "MCPs/rcs-bridge",
    "MCPs/recap-generator",
    "MCPs/sms-gateway",
    "MCPs/voice-call",
    "idle",
    "idle/execution",
    "slime",
    "slime/execution",
    "tools/maketools-execution",
)


def test_no_retired_project_is_declared() -> None:
    declared = shipped_workspace()["projects"]
    assert [name for name in RETIRED if name in declared] == []


def test_the_workspace_still_declares_its_live_neighbours() -> None:
    """The membership test above reads the same keys a live project has.

    repo-contracts is keyed under MCPs as sms-gateway and login-probe were,
    so an empty answer above comes from the rows being gone, not from a key
    shape no project matches. centipede is keyed at the registry's root as
    slime and idle were, so it stands for that shape.
    """
    assert "MCPs/repo-contracts" in shipped_workspace()["projects"]
    assert "centipede" in shipped_workspace()["projects"]


#: The retired games' repositories, as a project row's source names a remote.
RETIRED_GAME_REMOTES = (
    "https://github.com/wagner-austin/idle.git",
    "https://github.com/wagner-austin/slime.git",
)

#: The first segment of a key under which each game's rows lived.
RETIRED_GAME_KEYS = ("idle", "slime")


def test_no_project_is_keyed_under_or_sourced_from_a_retired_game() -> None:
    """A row for either game fails here under any key (MCPs board task afa1fdfc).

    RETIRED above names the four keys the rows had, so a row restored under
    another key, such as ``slime/browser`` or ``games/idle`` sourced from the
    game's repository, would pass it. This walks every shipped row instead.
    """
    offending = sorted(
        name
        for name, project in shipped_workspace()["projects"].items()
        if name.split("/")[0] in RETIRED_GAME_KEYS
        or (project["source"] is not None and project["source"]["remote"] in RETIRED_GAME_REMOTES)
    )
    assert offending == []


def test_a_live_root_project_is_read_by_its_key_and_its_remote() -> None:
    """The walk above reads the key and the remote a live root project has.

    centipede is keyed at the root and sourced from its own repository, as
    slime and idle were, so an empty answer above comes from no row matching,
    not from a field the walk never reaches.
    """
    remotes = [
        project["source"]["remote"]
        for name, project in shipped_workspace()["projects"].items()
        if name.split("/")[0] == "centipede" and project["source"] is not None
    ]
    assert remotes == ["https://github.com/wagner-austin/centipede.git"]
