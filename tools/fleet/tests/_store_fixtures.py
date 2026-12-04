"""Build store readings like a node's, for tests of a probe or a state (MCPs task 5d55c2e1).

Every fake probe answer and every built :class:`fleet.contracts.node.NodeState`
carries one, since every probe prints the instant it read the store and the
state requires the reading.
"""

from __future__ import annotations

from typing import Final

from platform_core.json_utils import JSONObject

from fleet.contracts.build_store import (
    StoredBuild,
    StoreInventory,
    StoreReading,
    WorkspaceBuild,
)
from fleet.core.linux_store_probe import OBSERVED_FIELD

#: The epoch second lenovold's log of fleet job 3ebeb953 is named by
#: (``MCPs-wiki-check-mcp-lenovold-1796368242.log``, 2026-12-04T07:10:42Z).
OBSERVED: Final = 1796368242

#: What a node whose store holds no inventory prints.
EMPTY_STORE_LINES: Final = f"{OBSERVED_FIELD}={OBSERVED}\n"

#: Its reading.
EMPTY_STORE: Final = StoreReading(observed=OBSERVED, inventory=None)

#: The same reading as a tick's ``load.prepare`` carries it.
EMPTY_STORE_WIRE: Final[JSONObject] = {"observed": OBSERVED, "inventory": None}

#: lenovold's ``~/fleet/stage/cache/fleet-prepare.inventory.json``, copied
#: byte for byte over ssh at 2026-12-04T09:5xZ, as MCPs maketools'
#: ``prepare_inventory`` wrote it at 1796377801 (09:50:01Z): nine builds, and
#: the three workspaces cloudflared, kvm-mcp and wiki-check-mcp each naming
#: its own, wiki-check-mcp's holding all twelve packages its plan compiles.
LENOVOLD_INVENTORY: Final = """{
  "entries": [
    {
      "key": "1cfa3e1a80ec0861745a8e125305dbe846ab949fe6e4ef2ce970b4b1b8e46f59",
      "packages": [
        "mcp-shared",
        "packages/embed"
      ],
      "size": 20192966
    },
    {
      "key": "3687064da43d7c7b93e1cbfdedf36d21b098d8df3cf554a45ac3fe9c41dfae2b",
      "packages": [
        "kvm-mcp",
        "mcp-shared",
        "packages/embed"
      ],
      "size": 20757400
    },
    {
      "key": "585100c3959647a7799f62fa88804119a17d55092b21d94ed485af90638476cd",
      "packages": [
        "mcp-shared",
        "packages/embed",
        "packages/wiki-check",
        "packages/wiki-search"
      ],
      "size": 25153189
    },
    {
      "key": "72b79dc7936f8b4869d8919531e956edb215ab3877bf658935dc45140e0bf710",
      "packages": [
        "document-vault",
        "mcp-shared",
        "packages/board-registry",
        "packages/civic-sources",
        "packages/db",
        "packages/document-categories-codegen",
        "packages/embed",
        "packages/public-portal"
      ],
      "size": 62218478
    },
    {
      "key": "ad23c2dabc7974e9950e8544dab4f634a9124d8a347305846bb1837a4d651c6f",
      "packages": [
        "cloudflared",
        "mcp-shared",
        "packages/embed"
      ],
      "size": 20656106
    },
    {
      "key": "b61aeef204e9e0901f6ba9aaa9e8474eca0d630c71e815fe94b4a5f010cfa65b",
      "packages": [
        "mcp-shared",
        "packages/board-registry",
        "packages/civic-sources",
        "packages/db",
        "packages/document-categories-codegen",
        "packages/embed",
        "packages/public-portal",
        "taskboard-mcp"
      ],
      "size": 65413022
    },
    {
      "key": "bc489e2f304db3e1c35e6fcdea54ebbbe81777d970fde6ac554d915bbb249cfb",
      "packages": [
        "instagram-mcp",
        "mcp-shared",
        "packages/board-registry",
        "packages/civic-sources",
        "packages/db",
        "packages/document-categories-codegen",
        "packages/embed",
        "packages/public-portal"
      ],
      "size": 61806979
    },
    {
      "key": "bdadc793223148f2fd03d40ccd535bb0016f4b63ecd62298b32912ad53913c55",
      "packages": [
        "instagram-mcp",
        "mcp-shared",
        "packages/board-registry",
        "packages/civic-sources",
        "packages/db",
        "packages/document-categories-codegen",
        "packages/embed",
        "packages/public-portal"
      ],
      "size": 61810928
    },
    {
      "key": "fd2240670805acd364b26ac1323cded42ac189b0fdda23d56364fb33e15712cb",
      "packages": [
        "mcp-shared",
        "packages/board-registry",
        "packages/civic-sources",
        "packages/crypto",
        "packages/db",
        "packages/document-categories-codegen",
        "packages/embed",
        "packages/public-portal",
        "packages/tenant",
        "packages/wiki-check",
        "packages/wiki-jobs",
        "wiki-check-mcp"
      ],
      "size": 68514849
    }
  ],
  "workspaces": [
    {
      "key": "ad23c2dabc7974e9950e8544dab4f634a9124d8a347305846bb1837a4d651c6f",
      "planned": [
        "cloudflared",
        "mcp-shared",
        "packages/embed"
      ],
      "workspace": "cloudflared"
    },
    {
      "key": "3687064da43d7c7b93e1cbfdedf36d21b098d8df3cf554a45ac3fe9c41dfae2b",
      "planned": [
        "kvm-mcp",
        "mcp-shared",
        "packages/embed"
      ],
      "workspace": "kvm-mcp"
    },
    {
      "key": "fd2240670805acd364b26ac1323cded42ac189b0fdda23d56364fb33e15712cb",
      "planned": [
        "mcp-shared",
        "packages/board-registry",
        "packages/civic-sources",
        "packages/crypto",
        "packages/db",
        "packages/document-categories-codegen",
        "packages/embed",
        "packages/public-portal",
        "packages/tenant",
        "packages/wiki-check",
        "packages/wiki-jobs",
        "wiki-check-mcp"
      ],
      "workspace": "wiki-check-mcp"
    }
  ],
  "written": 1796377801
}
"""

#: ``sha256sum`` of the file on lenovold, which the copy must match.
LENOVOLD_SHA256: Final = "06c9d6b6bf64d2a6dabbf03608c7a0fe887010f3535d4d0b3995eaa781adcbc8"

#: wiki-check-mcp's own build in that file, holding the twelve packages of its plan.
LENOVOLD_WIKI_CHECK_KEY: Final = "fd2240670805acd364b26ac1323cded42ac189b0fdda23d56364fb33e15712cb"

#: The packages every one of lenovold's builds holds, and the database's.
_EMBEDDED: Final = ("mcp-shared", "packages/embed")
_DATABASE: Final = (
    "packages/board-registry",
    "packages/civic-sources",
    "packages/db",
    "packages/document-categories-codegen",
    "packages/embed",
    "packages/public-portal",
)

#: wiki-check-mcp's plan in that file: the twelve packages fleet job
#: 3ebeb953's workspace-build compiled, ten of them cold.
WIKI_CHECK_PLAN: Final = (
    "mcp-shared",
    "packages/board-registry",
    "packages/civic-sources",
    "packages/crypto",
    "packages/db",
    "packages/document-categories-codegen",
    "packages/embed",
    "packages/public-portal",
    "packages/tenant",
    "packages/wiki-check",
    "packages/wiki-jobs",
    "wiki-check-mcp",
)

#: :data:`LENOVOLD_INVENTORY` as the store holds it, read off the file by hand:
#: each entry's key and packages in the file's order, its size dropped.
LENOVOLD_STORE: Final = StoreInventory(
    written=1796377801,
    builds=(
        StoredBuild(
            key="1cfa3e1a80ec0861745a8e125305dbe846ab949fe6e4ef2ce970b4b1b8e46f59",
            packages=_EMBEDDED,
        ),
        StoredBuild(
            key="3687064da43d7c7b93e1cbfdedf36d21b098d8df3cf554a45ac3fe9c41dfae2b",
            packages=("kvm-mcp", *_EMBEDDED),
        ),
        StoredBuild(
            key="585100c3959647a7799f62fa88804119a17d55092b21d94ed485af90638476cd",
            packages=(*_EMBEDDED, "packages/wiki-check", "packages/wiki-search"),
        ),
        StoredBuild(
            key="72b79dc7936f8b4869d8919531e956edb215ab3877bf658935dc45140e0bf710",
            packages=("document-vault", "mcp-shared", *_DATABASE),
        ),
        StoredBuild(
            key="ad23c2dabc7974e9950e8544dab4f634a9124d8a347305846bb1837a4d651c6f",
            packages=("cloudflared", *_EMBEDDED),
        ),
        StoredBuild(
            key="b61aeef204e9e0901f6ba9aaa9e8474eca0d630c71e815fe94b4a5f010cfa65b",
            packages=("mcp-shared", *_DATABASE, "taskboard-mcp"),
        ),
        StoredBuild(
            key="bc489e2f304db3e1c35e6fcdea54ebbbe81777d970fde6ac554d915bbb249cfb",
            packages=("instagram-mcp", "mcp-shared", *_DATABASE),
        ),
        StoredBuild(
            key="bdadc793223148f2fd03d40ccd535bb0016f4b63ecd62298b32912ad53913c55",
            packages=("instagram-mcp", "mcp-shared", *_DATABASE),
        ),
        StoredBuild(key=LENOVOLD_WIKI_CHECK_KEY, packages=WIKI_CHECK_PLAN),
    ),
    workspaces=(
        WorkspaceBuild(
            workspace="cloudflared",
            key="ad23c2dabc7974e9950e8544dab4f634a9124d8a347305846bb1837a4d651c6f",
            planned=("cloudflared", *_EMBEDDED),
        ),
        WorkspaceBuild(
            workspace="kvm-mcp",
            key="3687064da43d7c7b93e1cbfdedf36d21b098d8df3cf554a45ac3fe9c41dfae2b",
            planned=("kvm-mcp", *_EMBEDDED),
        ),
        WorkspaceBuild(
            workspace="wiki-check-mcp", key=LENOVOLD_WIKI_CHECK_KEY, planned=WIKI_CHECK_PLAN
        ),
    ),
)
