---
title: Stack checks require the delivered images and working devices
tags: [fleet, dispatch, docker, gpu, infrastructure]
related: ["[[fleet-runner-battery-refusal-and-nixos-test-tag]]"]
source_paths:
  - tools/fleet/src/fleet/core/linux_stack_probe.py
  - tools/fleet/src/fleet/core/linux_toolchain_probe.py
  - tools/fleet/registry/projects/MCPs/doc-extract-api.json
  - tools/fleet/registry/projects/MCPs/transcriber-api.json
  - tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json
  - tools/fleet/tests/test_linux_stack_probe.py
  - tools/fleet/tests/test_stack_placement.py
  - tools/fleet/tests/test_resources.py
  - tools/fleet/src/fleet/core/run_lease.py
  - tools/fleet/registry/projects/MCPs/mcp-shared.json
  - tools/fleet/registry/projects/MCPs/packages/db.json
  - tools/fleet/registry/projects/MCPs/packages/tenant.json
source_git_blobs:
  tools/fleet/src/fleet/core/linux_stack_probe.py: 0ba7594484b2d1205178d50a29e0d98f5bdf69ca
  tools/fleet/src/fleet/core/linux_toolchain_probe.py: 3bfe6f6dd94301238545c2f087d602fd6b4a4256
  tools/fleet/registry/projects/MCPs/doc-extract-api.json: 2ef50fd8c62c5267ae8412a1d2dd0346f2bc8a58
  tools/fleet/registry/projects/MCPs/transcriber-api.json: 7535f9e022ee19560ff6d18b9daf9513f85d9111
  tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json: 04021a60ecda5bb20d5c0a520cb99381ba895a94
  tools/fleet/tests/test_linux_stack_probe.py: 13558365e67a4d4eae6ada412db6afc68cbf6838
  tools/fleet/tests/test_stack_placement.py: caef168da1265cc9b1c3863ab814a3c056a5a860
  tools/fleet/tests/test_resources.py: 9db493084a21b848d4dd12f0f9524176053a9d9b
  tools/fleet/src/fleet/core/run_lease.py: 626df23b4d1e621883366d3c97b702fb6ea22982
  tools/fleet/registry/projects/MCPs/mcp-shared.json: 91be65baec05822d79d8d1f1d26cf75c67f739b2
  tools/fleet/registry/projects/MCPs/packages/db.json: 46ef93eaf1f9afc36497a2317572dba7a6446791
  tools/fleet/registry/projects/MCPs/packages/tenant.json: 9c9dab771bed72e7f7d62ab38a6fff3e68a16121
fact_checked: "2026-12-03"
confidence: high
hubs: [infrastructure]
---

# Stack checks require the delivered images and working devices

The API toolchain probe consumes `test-images.json` beside its staged script. MCPs' test-image distributor owns that inventory; this consumer contains no service image list. The file must contain one version-1 JSON object with a network and a nonempty array of unique image names, exact SHA-256 image IDs and boolean GPU requirements. Missing, malformed or concatenated inventories refuse the stack capability.[^inventory]

The probe reads the inventory once, then asks the check daemon for its network and every image's actual ID. A stale second image refuses admission even when the first matches. The same `unit` boundary used by checks carries these commands, so an SSH account's access alone cannot establish readiness.[^daemon]

GPU admission retains the existing host-driver and rootless-container checks. When the verified inventory declares GPU images, each immutable image ID must also run `python -m mcp_shared_py.cuda` through the check daemon with `--gpus all`. That shared image-side command checks CUDA availability and measures the card through torch. Admission requires a successful exit and a positive decimal MiB reading; empty, zero, nondecimal and noncanonical readings are refused. Each transient CUDA container carries the exact `io.corvis.fleet.probe=stack-gpu` purpose label so the infrastructure audit can give it a verdict without excluding it from the daemon inventory. This measures runtime availability, not capacity for a particular model. Image order is irrelevant; CPU images impose no additional GPU runtime requirement.[^gpu]

The document and transcription projects require `testdb`, `cxx`, `stack` and `gpu`; backup requires the first three. All three retain the exclusive `corvis-fleet-testdb` lease and have no node pin. This admits a compatible worker only after its capability readings satisfy the real project declaration.[^placement]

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

Command-path tests run the rendered shell and real jq against recording Docker processes, including actual nonzero exits. They cover malformed input, stale IDs, invalid CUDA readings and a later GPU image failing after an earlier one succeeds. These tests establish the probe's admission logic; deployment and successful complete service checks on another worker require separate live evidence. The stronger probe must be rolled only after the distributor delivers images containing the shared CUDA command.[^tests]

[^inventory]: `tools/fleet/src/fleet/core/linux_stack_probe.py:15` — `INVENTORY_FILTER`; `:34` — `STACK_PROBE_BODY` reads the distributor inventory.
[^daemon]: `tools/fleet/src/fleet/core/linux_stack_probe.py:39-47` — network and per-image inspection before the version; `tools/fleet/src/fleet/core/linux_toolchain_probe.py:113-125` — check-unit identity and daemon access.
[^gpu]: `tools/fleet/src/fleet/core/linux_stack_probe.py` § `stack_gpu_ready` in `STACK_PROBE_BODY` — GPU image selection, shared CUDA command and reading validation; `tools/fleet/src/fleet/core/linux_toolchain_probe.py:78-90` — existing rootless device admission and the added stack requirement.
[^placement]: `tools/fleet/registry/projects/MCPs/doc-extract-api.json:6-15`, `tools/fleet/registry/projects/MCPs/transcriber-api.json:6-15`, `tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json:6-14` — exclusive resource, required tags and null node; `tools/fleet/tests/test_stack_placement.py:13-45` — real registry and capacity admission, including each missing prerequisite.
[^tests]: `tools/fleet/tests/test_linux_stack_probe.py` § `run_probe`, `test_gpu_admission_checks_the_declared_gpu_image_after_a_cpu_image`, `test_a_later_gpu_runtime_refusal_cannot_be_masked_by_the_first_image`, and `test_a_device_node_without_a_valid_cuda_measurement_is_not_gpu_ready`, and `test_every_cuda_probe_declares_its_auditable_purpose` — exact command-path acceptance and refusal assertions.
[^shared-resource]: `tools/fleet/tests/test_resources.py` § test_shipped_shared_suite_does_not_hold_the_database; `tools/fleet/src/fleet/core/run_lease.py` § open_lease and § held_on_node; the shared, database and tenant registry files in source_paths, § exclusive_resources (absent for shared). Negative probe `ff94a8f1-443f-4a0d-9e20-3b8564faf734`, API `5b18d244e3db7bb786759269035766f62a29153f`, retained transcript `sedona:/home/corvis/fleet/stage/logs/tools-fleet-sedona-1796326067.log`, § short test summary info.
