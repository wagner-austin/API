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
  tools/fleet/registry/projects/MCPs/doc-extract-api.json: 43c3928df54f6f2d21c6b2fa645e3a867753f1ed
  tools/fleet/registry/projects/MCPs/transcriber-api.json: cff40ebb7412dcb02a46dd3087de4365f44b049e
  tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json: bc1d5c195e93453dbba84ed98096ea8a1d975166
  tools/fleet/tests/test_testdb_container_placement.py: 66f312322ba3173e4198a04478c42c2ed1d921c6
  tools/fleet/tests/test_tags.py: bef5fc4e079b5dcb024487d3159d3254a427bf25
  tools/fleet/tests/test_resources.py: 3b74db0c79de4ebf91457283c5c7b1c306c0be33
  tools/fleet/src/fleet/core/run_lease.py: 7960b3df05f6303c4a03b01897f668f45ffc1237
  tools/fleet/registry/projects/MCPs/mcp-shared.json: 354505a3f2c2ae6786a452f995e227e13711f383
  tools/fleet/registry/projects/MCPs/packages/db.json: 78cb79fe05aaaab7cd14ae30fb2ce6a72e4f7429
  tools/fleet/registry/projects/MCPs/packages/tenant.json: a0b0ebc7a87905900f0ccfeb7565b75dd0f2e221
fact_checked: "2026-12-10"
confidence: high
hubs: [infrastructure]
---

# The stack capability is retired; its former checks need the test database

Until 2026-12-10 the fleet had a `stack` tag. A node carried it only while the daemon its check unit reached held the corvis compose stack's network and the exact image IDs in MCPs' distributed test-image inventory. doc-extract-api, transcriber-api and pg-backup-sidecar required it, because their docker suites started those deployed images on that network. That tied each check to whatever image a node had last built, not to the commit under test.

MCPs board task `89579582` deleted the doc-extract-api and transcriber-api docker suites. Board task `c95335d2` then moved pg-backup-sidecar's entry smoke onto its Dockerfile's `postgres-runtime` stage, which is built from public bases, and deleted the overlay helper that needed the deployed image. The tag was then retired from the toolchain probe, the node contract, the machine declarations and the three project rows. A row still naming `stack` is refused at decode, as `windows` and `elevated` are.[^retired]

The three projects now require `testdb` and `cxx` and nothing else, with a null node. Since MCPs board task `f50e40ea` they hold no `corvis-fleet-testdb` lease, because each run's test-database step clones a database of its own (MCPs `42784b8e`). The `testdb` line is asked from inside a check's unit and answers only when that unit reaches the daemon holding the test database. That is also the daemon pg-backup-sidecar's container smokes build and run on.[^placement]

pg-backup-sidecar does not take the `docker` tag instead. That tag runs a build as `execdocker` on its rootless daemon, whose test-database phase cannot start `corvis-fleet-testdb` on the unit's own daemon, and six of the sidecar's suites need that database.[^placement]

Database reservations follow each suite's declared resources. The required
`mcp-shared` check declares no test database reservation. Board task
`1bac2117` added a shipped-registry regression for the mutation integration
relocation in `1a3911a4`. It constructs the actual leases and writes a real
temporary lease store for Lavender and Sedona. Until MCPs board task
`f50e40ea` it held that shared could acquire beside a held `packages/db`
lease, that `packages/tenant` was refused for database contention, and that
a second shared run was refused for project contention. An unpublished probe
declaring a shared test database reservation failed exactly the two node
cases in fleet job `ff94a8f1` (3,793 other tests passed, 100% coverage), and
that declaration was removed before final validation. Since `f50e40ea` no
project declares the test database. The same regression now holds that
`packages/db`, `packages/tenant` and `mcp-shared` acquire on one node
together, and that a second `packages/db` run there is refused for project
contention (fleet job `031a5f3d`, 3,894 tests passed, 100%
coverage).[^shared-resource]

[^retired]: `tools/fleet/src/fleet/contracts/tags.py:129-140` — `NodeTag` without `stack`, and the queue CHECK that still admits it until MCPs board task `a4ffb0c4`; `tools/fleet/tests/test_tags.py` § `test_the_retired_words_are_refused_like_any_other` — `stack` refused at decode.
[^placement]: `tools/fleet/registry/projects/MCPs/doc-extract-api.json:6-10`, `tools/fleet/registry/projects/MCPs/transcriber-api.json:6-10`, `tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json:5-9` — required tags and null node, with no exclusive_resources key; `tools/fleet/src/fleet/core/linux_toolchain_probe.py:100-114` — the `testdb` line asked inside the check unit; `tools/fleet/tests/test_testdb_container_placement.py` § `test_former_stack_projects_admit_testdb_workers_and_reject_missing_prerequisites` — real registry and capacity admission, including each missing prerequisite.
[^shared-resource]: `tools/fleet/tests/test_resources.py` § test_shipped_database_suites_share_a_node; `tools/fleet/src/fleet/core/run_lease.py` § open_lease and § held_on_node; the shared, database and tenant registry files in source_paths, § exclusive_resources (absent for all three since MCPs board task `f50e40ea`). Passing check: fleet job `031a5f3d-8aa0-4c39-82fc-07f41eb98ec3`, API `8e1d8aadccab41b2ebb920ec6d52d78631231eb1`, transcript `sedona:/home/corvis/fleet/stage/logs/tools-fleet-sedona-1796892993.log`. Negative probe of the earlier shape `ff94a8f1-443f-4a0d-9e20-3b8564faf734`, API `5b18d244e3db7bb786759269035766f62a29153f`, retained transcript `sedona:/home/corvis/fleet/stage/logs/tools-fleet-sedona-1796326067.log`, § short test summary info.
