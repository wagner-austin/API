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
source_git_blobs:
  tools/fleet/src/fleet/core/linux_stack_probe.py: de7e4819e4d548d1fb24a3caccd3102cad21f5e9
  tools/fleet/src/fleet/core/linux_toolchain_probe.py: 3bfe6f6dd94301238545c2f087d602fd6b4a4256
  tools/fleet/registry/projects/MCPs/doc-extract-api.json: 2ef50fd8c62c5267ae8412a1d2dd0346f2bc8a58
  tools/fleet/registry/projects/MCPs/transcriber-api.json: 7535f9e022ee19560ff6d18b9daf9513f85d9111
  tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json: 04021a60ecda5bb20d5c0a520cb99381ba895a94
  tools/fleet/tests/test_linux_stack_probe.py: 5a0cfc9446c5f0ce63daab72619ce5dda6cd369e
  tools/fleet/tests/test_stack_placement.py: caef168da1265cc9b1c3863ab814a3c056a5a860
fact_checked: "2026-12-03"
confidence: high
hubs: [infrastructure]
---

# Stack checks require the delivered images and working devices

The API toolchain probe consumes `test-images.json` beside its staged script. MCPs' test-image distributor owns that inventory; this consumer contains no service image list. The file must contain one version-1 JSON object with a network and a nonempty array of unique image names, exact SHA-256 image IDs and boolean GPU requirements. Missing, malformed or concatenated inventories refuse the stack capability.[^inventory]

The probe reads the inventory once, then asks the check daemon for its network and every image's actual ID. A stale second image refuses admission even when the first matches. The same `unit` boundary used by checks carries these commands, so an SSH account's access alone cannot establish readiness.[^daemon]

GPU admission retains the existing host-driver and rootless-container checks. When the verified inventory declares GPU images, each immutable image ID must also run `python -m mcp_shared_py.cuda` through the check daemon with `--gpus all`. That shared image-side command checks CUDA availability and measures the card through torch. Admission requires a successful exit and a positive decimal MiB reading; empty, zero, nondecimal and noncanonical readings are refused. This measures runtime availability, not capacity for a particular model. Image order is irrelevant; CPU images impose no additional GPU runtime requirement.[^gpu]

The document and transcription projects require `testdb`, `cxx`, `stack` and `gpu`; backup requires the first three. All three retain the exclusive `corvis-fleet-testdb` lease and have no node pin. This admits a compatible worker only after its capability readings satisfy the real project declaration.[^placement]

Command-path tests run the rendered shell and real jq against recording Docker processes, including actual nonzero exits. They cover malformed input, stale IDs, invalid CUDA readings and a later GPU image failing after an earlier one succeeds. These tests establish the probe's admission logic; deployment and successful complete service checks on another worker require separate live evidence. The stronger probe must be rolled only after the distributor delivers images containing the shared CUDA command.[^tests]

[^inventory]: `tools/fleet/src/fleet/core/linux_stack_probe.py:15` — `INVENTORY_FILTER`; `:34` — `STACK_PROBE_BODY` reads the distributor inventory.
[^daemon]: `tools/fleet/src/fleet/core/linux_stack_probe.py:39-47` — network and per-image inspection before the version; `tools/fleet/src/fleet/core/linux_toolchain_probe.py:113-125` — check-unit identity and daemon access.
[^gpu]: `tools/fleet/src/fleet/core/linux_stack_probe.py` § `stack_gpu_ready` in `STACK_PROBE_BODY` — GPU image selection, shared CUDA command and reading validation; `tools/fleet/src/fleet/core/linux_toolchain_probe.py:78-90` — existing rootless device admission and the added stack requirement.
[^placement]: `tools/fleet/registry/projects/MCPs/doc-extract-api.json:6-15`, `tools/fleet/registry/projects/MCPs/transcriber-api.json:6-15`, `tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json:6-14` — exclusive resource, required tags and null node; `tools/fleet/tests/test_stack_placement.py:13-45` — real registry and capacity admission, including each missing prerequisite.
[^tests]: `tools/fleet/tests/test_linux_stack_probe.py` § `run_probe`, `test_gpu_admission_checks_the_declared_gpu_image_after_a_cpu_image`, `test_a_later_gpu_runtime_refusal_cannot_be_masked_by_the_first_image`, and `test_a_device_node_without_a_valid_cuda_measurement_is_not_gpu_ready` — exact command-path acceptance and refusal assertions.
