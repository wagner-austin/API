"""The build store contract: maketools' inventory, its projects and the tick's wire (5d55c2e1).

lenovold's own inventory file (:data:`tests._store_fixtures.LENOVOLD_INVENTORY`)
is mapped through the sources that build its workspaces, and the tick's encoding is
held to a round trip over generated readings and to a refusal of each shape
the encoder never writes.
"""

from __future__ import annotations

import random

import pytest
from platform_core.json_utils import InvalidJsonError, JSONTypeError, JSONValue, dump_json_str

from fleet.contracts.build_store import (
    ProjectBuild,
    StoredBuild,
    StoreReading,
    TickInventory,
    TickPrepare,
    decode_store_inventory,
    decode_tick_prepare,
    encode_tick_prepare,
    store_projects,
    tick_prepare,
)
from fleet.contracts.source import ProjectSource
from tests._registry import shipped_workspace
from tests._store_fixtures import (
    LENOVOLD_INVENTORY,
    LENOVOLD_STORE,
    LENOVOLD_WIKI_CHECK_KEY,
)

#: The fleet's store repository, as registry/settings.json names it.
MCPS = "https://github.com/wagner-austin/MCPs.git"

#: Two keys in maketools' spelling.
KEY_A = "a" * 64
KEY_B = "b" * 64

#: The seed and size of the round-trip property.
SEED = 50552101
CASES = 200


def _source(remote: str, path: str) -> ProjectSource:
    """A project source fetched from ``remote`` at ``path``.

    Args:
        remote: The repository.
        path: The project directory.

    Returns:
        The source.
    """
    return ProjectSource(remote=remote, path=path, install=(), companions=())


def _inventory(workspaces: list[JSONValue], entries: list[JSONValue] | None = None) -> str:
    """An inventory in maketools' shape, written in 1796377801.

    Args:
        workspaces: Its workspace records.
        entries: Its builds; one build of ``KEY_A`` holding ``mcp-shared`` when None.

    Returns:
        The file's text.
    """
    held: list[JSONValue] = (
        [{"key": KEY_A, "packages": ["mcp-shared"], "size": 1}] if entries is None else entries
    )
    return dump_json_str({"entries": held, "workspaces": workspaces, "written": 1796377801})


class TestTheInventory:
    def test_lenovold_s_workspaces_are_named_by_the_projects_their_sources_build(self) -> None:
        # Both MCPs services' checks carry their manifests' specs since this
        # registry dropped their rows (MCPs board task d01e98e2); the runner
        # names the store by those specs' sources beside the registry's.
        named = store_projects(
            {
                "MCPs/cloudflared": _source(MCPS, "cloudflared"),
                "MCPs/kvm-mcp": _source(MCPS, "kvm-mcp"),
            },
            shipped_workspace()["prepare_store_remote"],
        )
        reading = StoreReading(
            observed=1796377900, inventory=decode_store_inventory(LENOVOLD_INVENTORY)
        )

        prepare = tick_prepare(reading, named)

        cloudflared, kvm, wiki_check = LENOVOLD_STORE["workspaces"]
        assert prepare == TickPrepare(
            observed=1796377900,
            inventory=TickInventory(
                written=1796377801,
                builds=LENOVOLD_STORE["builds"],
                projects=(
                    ProjectBuild(
                        project="MCPs/cloudflared",
                        key=cloudflared["key"],
                        planned=cloudflared["planned"],
                    ),
                    ProjectBuild(project="MCPs/kvm-mcp", key=kvm["key"], planned=kvm["planned"]),
                ),
            ),
        )
        assert wiki_check["key"] == LENOVOLD_WIKI_CHECK_KEY

    def test_every_execution_lane_of_mcps_shares_its_workspace_and_no_other_repo_s(self) -> None:
        workspace = shipped_workspace()
        named = store_projects(
            {name: project["source"] for name, project in workspace["projects"].items()},
            workspace["prepare_store_remote"],
        )

        lanes = named["execution"]
        assert {"MCPs/execution-linux", "MCPs/execution-deploy"} <= set(lanes)
        # The twins check a workspace of their own (MCPs board task 013ee47e).
        assert named["execution-twin"] == ("MCPs/execution-twin",)
        assert "chat/execution" not in lanes
        assert "corvis-stick/execution-linux" not in lanes
        assert list(lanes) == sorted(lanes)

    def test_a_project_with_no_source_or_another_repository_names_nothing(self) -> None:
        named = store_projects(
            {
                "MCPs/b": _source(MCPS, "shared"),
                "MCPs/a": _source(MCPS, "shared"),
                "API/x": _source("https://github.com/wagner-austin/API.git", "shared"),
                "local": None,
            },
            MCPS,
        )

        assert named == {"shared": ("MCPs/a", "MCPs/b")}

    def test_a_workspace_no_project_names_is_left_out(self) -> None:
        reading = StoreReading(
            observed=2,
            inventory=decode_store_inventory(
                _inventory(
                    [
                        {"workspace": "", "key": KEY_A, "planned": ["mcp-shared"]},
                        {"workspace": "kvm-mcp", "key": KEY_A, "planned": ["mcp-shared"]},
                    ]
                )
            ),
        )

        prepare = tick_prepare(reading, {"kvm-mcp": ("MCPs/kvm-mcp",)})

        assert prepare == TickPrepare(
            observed=2,
            inventory=TickInventory(
                written=1796377801,
                builds=(StoredBuild(key=KEY_A, packages=("mcp-shared",)),),
                projects=(
                    ProjectBuild(project="MCPs/kvm-mcp", key=KEY_A, planned=("mcp-shared",)),
                ),
            ),
        )

    def test_a_store_with_no_inventory_carries_none(self) -> None:
        assert tick_prepare(StoreReading(observed=7, inventory=None), {}) == TickPrepare(
            observed=7, inventory=None
        )

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[]", "inventory must be a JSON object, got list"),
            (
                dump_json_str({"entries": [], "workspaces": [], "written": 1, "size": 0}),
                "inventory must carry exactly ['entries', 'workspaces', 'written'], got "
                "['entries', 'size', 'workspaces', 'written']",
            ),
            (
                dump_json_str({"entries": [], "workspaces": [], "written": 0}),
                "inventory.written must be epoch seconds above 0, got 0",
            ),
            (
                _inventory([], [{"key": "A" * 64, "packages": [], "size": 1}]),
                "inventory.entries[0].key must be 64 lower-case hex digits",
            ),
            (
                _inventory([], [{"key": KEY_A, "packages": ["../db"], "size": 1}]),
                "inventory.entries[0].packages[0] must be a package directory, got '../db'",
            ),
            (
                _inventory([], [{"key": KEY_A, "packages": [3], "size": 1}]),
                "inventory.entries[0].packages[0] must be a package directory, got 3",
            ),
            (
                _inventory([], [{"key": KEY_A, "packages": ["db", "db"], "size": 1}]),
                "inventory.entries[0].packages repeats 'db'",
            ),
            (
                _inventory(
                    [],
                    [
                        {"key": KEY_A, "packages": [], "size": 1},
                        {"key": KEY_A, "packages": [], "size": 2},
                    ],
                ),
                f"inventory.entries[1].key repeats {KEY_A}",
            ),
            (
                _inventory([{"workspace": "/etc", "key": KEY_A, "planned": []}]),
                "inventory.workspaces[0].workspace must be a project directory, got '/etc'",
            ),
            (
                _inventory(
                    [
                        {"workspace": "", "key": KEY_A, "planned": []},
                        {"workspace": "", "key": KEY_A, "planned": []},
                    ]
                ),
                "inventory.workspaces[1].workspace repeats ''",
            ),
            (
                _inventory([{"workspace": "kvm-mcp", "key": KEY_B, "planned": []}]),
                f"inventory.workspaces[0].key {KEY_B} is none of the store's builds",
            ),
        ],
        ids=[
            "not an object",
            "a key maketools never writes",
            "written before the epoch's first second",
            "an upper-case key",
            "a package outside the tree",
            "a package that is not text",
            "a repeated package",
            "a repeated build",
            "an absolute workspace",
            "a repeated workspace",
            "a workspace whose build the store does not hold",
        ],
    )
    def test_a_file_maketools_never_writes_is_refused_by_name(
        self, text: str, message: str
    ) -> None:
        with pytest.raises(JSONTypeError) as excinfo:
            decode_store_inventory(text)

        assert str(excinfo.value).startswith(message)

    def test_text_that_is_not_json_is_refused(self) -> None:
        with pytest.raises(InvalidJsonError):
            decode_store_inventory(LENOVOLD_INVENTORY[:100])


def _generated(rng: random.Random) -> TickPrepare:
    """One reading the encoder can write, drawn from the generator.

    Args:
        rng: The generator.

    Returns:
        The reading.
    """
    observed = rng.randint(1, 2**40)
    if rng.random() < 0.2:
        return TickPrepare(observed=observed, inventory=None)
    names = ("mcp-shared", "packages/db", "packages/embed", "wiki-check-mcp", "kvm-mcp")
    keys = [f"{index:064x}" for index in rng.sample(range(1, 1000), rng.randint(0, 4))]
    builds = tuple(
        StoredBuild(key=key, packages=tuple(rng.sample(names, rng.randint(0, len(names)))))
        for key in keys
    )
    projects = tuple(
        ProjectBuild(
            project=f"MCPs/p{index}",
            key=rng.choice(keys),
            planned=tuple(rng.sample(names, rng.randint(0, len(names)))),
        )
        for index in range(rng.randint(0, 3) if keys else 0)
    )
    return TickPrepare(
        observed=observed,
        inventory=TickInventory(written=rng.randint(1, 2**40), builds=builds, projects=projects),
    )


class TestTheTickWire:
    def test_every_reading_round_trips(self) -> None:
        rng = random.Random(SEED)
        for _ in range(CASES):
            generated = _generated(rng)
            assert decode_tick_prepare(encode_tick_prepare(generated)) == generated

    def test_a_reading_encodes_to_dispatch_tick_s_load_prepare(self) -> None:
        """The field names MCPs fleet-mcp's dispatch_tick schema declares."""
        reading = TickPrepare(
            observed=9,
            inventory=TickInventory(
                written=8,
                builds=(StoredBuild(key=KEY_A, packages=("mcp-shared",)),),
                projects=(ProjectBuild(project="MCPs/kvm-mcp", key=KEY_A, planned=("kvm-mcp",)),),
            ),
        )

        assert encode_tick_prepare(reading) == {
            "observed": 9,
            "inventory": {
                "written": 8,
                "builds": [{"key": KEY_A, "packages": ["mcp-shared"]}],
                "projects": [{"project": "MCPs/kvm-mcp", "key": KEY_A, "planned": ["kvm-mcp"]}],
            },
        }

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (None, "prepare must be a JSON object, got NoneType"),
            ({"observed": 1}, "prepare must carry exactly ['inventory', 'observed']"),
            (
                {"observed": 1, "inventory": {"written": 1, "builds": [], "workspaces": []}},
                "prepare.inventory must carry exactly ['builds', 'projects', 'written']",
            ),
            (
                {
                    "observed": 1,
                    "inventory": {
                        "written": 1,
                        "builds": [{"key": KEY_A, "packages": []}],
                        "projects": [
                            {"project": "MCPs/a", "key": KEY_A, "planned": []},
                            {"project": "MCPs/a", "key": KEY_A, "planned": []},
                        ],
                    },
                },
                "prepare.inventory.projects[1].project repeats 'MCPs/a'",
            ),
            (
                {
                    "observed": 1,
                    "inventory": {
                        "written": 1,
                        "builds": [],
                        "projects": [{"project": "MCPs/a", "key": KEY_A, "planned": []}],
                    },
                },
                f"prepare.inventory.projects[0].key {KEY_A} is none of the store's builds",
            ),
            (
                {"observed": 1, "inventory": {"written": -1, "builds": [], "projects": []}},
                "prepare.inventory.written must be epoch seconds above 0, got -1",
            ),
        ],
        ids=[
            "absent",
            "no inventory key",
            "a store's workspaces where projects belong",
            "a repeated project",
            "a project whose build the reading does not hold",
            "written before the epoch",
        ],
    )
    def test_a_shape_the_encoder_never_writes_is_refused(
        self, value: JSONValue, message: str
    ) -> None:
        with pytest.raises(JSONTypeError) as excinfo:
            decode_tick_prepare(value)

        assert str(excinfo.value).startswith(message)
