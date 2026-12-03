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
  tools/fleet/src/fleet/core/linux_stack_probe.py: 23ca7cabd90c5275e8768bf29b1b16ea6ddbe704
  tools/fleet/src/fleet/core/linux_toolchain_probe.py: 3bfe6f6dd94301238545c2f087d602fd6b4a4256
  tools/fleet/registry/projects/MCPs/doc-extract-api.json: 2ef50fd8c62c5267ae8412a1d2dd0346f2bc8a58
  tools/fleet/registry/projects/MCPs/transcriber-api.json: 7535f9e022ee19560ff6d18b9daf9513f85d9111
  tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json: 04021a60ecda5bb20d5c0a520cb99381ba895a94
  tools/fleet/tests/test_linux_stack_probe.py: ccc4e63c9672f25ba82d25604c603e33277c60a6
  tools/fleet/tests/test_stack_placement.py: caef168da1265cc9b1c3863ab814a3c056a5a860
fact_checked: "2026-12-03"
confidence: high
hubs: [infrastructure]
---

# Stack checks require the delivered images and working devices

The API toolchain probe consumes `test-images.json` beside its staged script. MCPs' test-image distributor owns that inventory; this consumer contains no service image list. The file must contain one version-1 JSON object with a network and a nonempty array of unique image names, exact SHA-256 image IDs and boolean GPU requirements. Missing, malformed or concatenated inventories refuse the stack capability.[^inventory]

The probe reads the inventory once, then asks the check daemon for its network and every image's actual ID. A stale second image refuses admission even when the first matches. The same `unit` boundary used by checks carries these commands, so an SSH account's access alone cannot establish readiness.[^daemon]

GPU admission retains the existing host-driver and rootless-container checks. When the verified inventory declares GPU images, each immutable image ID must also start through the check daemon with `--gpus all` and expose `/dev/nvidiactl`. Image order is irrelevant; CPU images impose no additional GPU runtime requirement.[^gpu]

The document and transcription projects require `testdb`, `cxx`, `stack` and `gpu`; backup requires the first three. All three retain the exclusive `corvis-fleet-testdb` lease and have no node pin. This admits a compatible worker only after its capability readings satisfy the real project declaration.[^placement]

Command-path tests run the rendered shell and real jq against recording Docker processes, including actual nonzero exits. They cover malformed input, stale IDs and a later GPU image failing after an earlier one succeeds. These tests establish the probe's admission logic; deployment and successful complete service checks on another worker require separate live evidence.[^tests]

[^inventory]: `tools/fleet/src/fleet/core/linux_stack_probe.py:15` — `INVENTORY_FILTER`; `:34` — `STACK_PROBE_BODY` reads the distributor inventory.
[^daemon]: `tools/fleet/src/fleet/core/linux_stack_probe.py:39-47` — network and per-image inspection before the version; `tools/fleet/src/fleet/core/linux_toolchain_probe.py:113-125` — check-unit identity and daemon access.
[^gpu]: `tools/fleet/src/fleet/core/linux_stack_probe.py:48-61` — GPU image selection and real device request; `tools/fleet/src/fleet/core/linux_toolchain_probe.py:78-90` — existing rootless device admission and the added stack requirement.
[^placement]: `tools/fleet/registry/projects/MCPs/doc-extract-api.json:6-15`, `tools/fleet/registry/projects/MCPs/transcriber-api.json:6-15`, `tools/fleet/registry/projects/MCPs/pg-backup-sidecar.json:6-14` — exclusive resource, required tags and null node; `tools/fleet/tests/test_stack_placement.py:13-45` — real registry and capacity admission, including each missing prerequisite.
[^tests]: `tools/fleet/tests/test_linux_stack_probe.py:34` — `run_probe`; `:93-199` — exact command-path acceptance and refusal assertions.
