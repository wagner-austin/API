---
title: The stack capability is retired; its former checks need the test database
tags: [fleet, dispatch, docker, infrastructure]
related: ["[[fleet-runner-battery-refusal-and-nixos-test-tag]]"]
source_paths:
  - tools/fleet/src/fleet/core/linux_toolchain_probe.py
  - tools/fleet/src/fleet/contracts/tags.py
  - tools/fleet/registry/projects/MCPs/doc-extract-api.json
  - tools/fleet/registry/projects/MCPs/transcriber-api.json
  - tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json
  - tools/fleet/tests/test_testdb_container_placement.py
  - tools/fleet/tests/test_tags.py
  - tools/fleet/tests/test_resources.py
  - tools/fleet/src/fleet/core/run_lease.py
  - tools/fleet/registry/projects/MCPs/mcp-shared.json
  - tools/fleet/registry/projects/MCPs/packages/db.json
  - tools/fleet/registry/projects/MCPs/packages/tenant.json
source_git_blobs:
  tools/fleet/src/fleet/core/linux_toolchain_probe.py: 98684b33a3caef73b73dc42efb3416fc4e1be67d
  tools/fleet/src/fleet/contracts/tags.py: 4b33decdc14a463497e41045442e281652f8966c
  tools/fleet/registry/projects/MCPs/doc-extract-api.json: 33151dc55dc5cd03e4f9bf2160af9af3d99a6f04
  tools/fleet/registry/projects/MCPs/transcriber-api.json: 015163b886dead39b71abba307a2e96e8ec2ad37
  tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json: d03c44c9a676d66c31fb8869e9514b63eeff7c73
  tools/fleet/tests/test_testdb_container_placement.py: 590f7c7652be39b36eaf7569083cda176fa0046d
  tools/fleet/tests/test_tags.py: bef5fc4e079b5dcb024487d3159d3254a427bf25
  tools/fleet/tests/test_resources.py: 9db493084a21b848d4dd12f0f9524176053a9d9b
  tools/fleet/src/fleet/core/run_lease.py: 626df23b4d1e621883366d3c97b702fb6ea22982
  tools/fleet/registry/projects/MCPs/mcp-shared.json: 354505a3f2c2ae6786a452f995e227e13711f383
  tools/fleet/registry/projects/MCPs/packages/db.json: 19f531b2e83c3371301b80c02c40fc7d6680bd25
  tools/fleet/registry/projects/MCPs/packages/tenant.json: 9c9dab771bed72e7f7d62ab38a6fff3e68a16121
fact_checked: "2026-12-10"
confidence: high
hubs: [infrastructure]
---

# The stack capability is retired; its former checks need the test database

Until 2026-12-10 the fleet had a `stack` tag. A node carried it only while the daemon its check unit reached held the corvis compose stack's network and the exact image IDs in MCPs' distributed test-image inventory. doc-extract-api, transcriber-api and pg-backup-sidecar required it, because their docker suites started those deployed images on that network. That tied each check to whatever image a node had last built, not to the commit under test.

MCPs board task `89579582` deleted the doc-extract-api and transcriber-api docker suites. Board task `c95335d2` then moved pg-backup-sidecar's entry smoke onto its Dockerfile's `postgres-runtime` stage, which is built from public bases, and deleted the overlay helper that needed the deployed image. The tag was then retired from the toolchain probe, the node contract, the machine declarations and the three project rows. A row still naming `stack` is refused at decode, as `windows` and `elevated` are.[^retired]

The three projects now require `testdb` and `cxx` and nothing else, and keep their `corvis-fleet-testdb` lease and null node. The `testdb` line is asked from inside a check's unit and answers only when that unit reaches the daemon holding the test database. That is also the daemon pg-backup-sidecar's container smokes build and run on.[^placement]

pg-backup-sidecar does not take the `docker` tag instead. That tag runs a build as `execdocker` on its rootless daemon, whose test-database phase cannot start `corvis-fleet-testdb` on the unit's own daemon, and six of the sidecar's suites need that database.[^placement]

Database reservations follow each suite's declared resources. The required
`mcp-shared` check declares no test database reservation. Its shipped-registry
regression constructs the actual leases and writes a real temporary lease
store for Lavender and Sedona: shared can acquire beside a held `packages/db`
lease, `packages/tenant` is refused for database contention, and a second
shared run is refused for project contention. Board task `1bac2117` adds this
proof for the mutation integration relocation in `1a3911a4`; it changes no
registry, lease implementation or admission rule and claims no measured
publication saving. An unpublished probe declaring a shared test database
reservation failed exactly the two new node cases in fleet job `ff94a8f1`
(3,793 other tests passed, 100% coverage); that declaration was removed before
final validation.[^shared-resource]

[^retired]: `tools/fleet/src/fleet/contracts/tags.py:129-140` — `NodeTag` without `stack`, and the queue CHECK that still admits it until MCPs board task `a4ffb0c4`; `tools/fleet/tests/test_tags.py` § `test_the_retired_words_are_refused_like_any_other` — `stack` refused at decode.
[^placement]: `tools/fleet/registry/projects/MCPs/doc-extract-api.json:6-13`, `tools/fleet/registry/projects/MCPs/transcriber-api.json:6-13`, `tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json:5-12` — exclusive resource, required tags and null node; `tools/fleet/src/fleet/core/linux_toolchain_probe.py:100-114` — the `testdb` line asked inside the check unit; `tools/fleet/tests/test_testdb_container_placement.py` § `test_former_stack_projects_admit_testdb_workers_and_reject_missing_prerequisites` — real registry and capacity admission, including each missing prerequisite.
[^shared-resource]: `tools/fleet/tests/test_resources.py` § test_shipped_shared_suite_does_not_hold_the_database; `tools/fleet/src/fleet/core/run_lease.py` § open_lease and § held_on_node; the shared, database and tenant registry files in source_paths, § exclusive_resources (absent for shared). Negative probe `ff94a8f1-443f-4a0d-9e20-3b8564faf734`, API `5b18d244e3db7bb786759269035766f62a29153f`, retained transcript `sedona:/home/corvis/fleet/stage/logs/tools-fleet-sedona-1796326067.log`, § short test summary info.
