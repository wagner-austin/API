---
title: Native memory receipts for fleet checks
tags: [fleet, memory, dispatch, provenance]
related: ["[[fleet-centipede-allocation]]"]
source_paths:
  - tools/fleet/src/fleet/core/unit_memory.py
  - tools/fleet/src/fleet/core/unit_memory_journal.py
  - tools/fleet/src/fleet/core/queue_memory.py
  - tools/fleet/src/fleet/cli/node_memory.py
  - tools/fleet/src/fleet/cli/node_settle.py
  - tools/fleet/src/fleet/cli/node_agent.py
source_git_blobs:
  tools/fleet/src/fleet/core/unit_memory.py: 8d130b51f9fc82b648ef47a92d22c2cfd830c64b
  tools/fleet/src/fleet/core/unit_memory_journal.py: cfd56e271a89e8c8b0d7ccd35b2e3490e72506c6
  tools/fleet/src/fleet/core/queue_memory.py: 73e46b231d40e2858578d9d3e81c163e71787b12
  tools/fleet/src/fleet/cli/node_memory.py: 25234e94af95cc39ec515db2bfba094d31db0104
  tools/fleet/src/fleet/cli/node_settle.py: 0ee91ab8106d66ebab88737ff58d1644aad70583
  tools/fleet/src/fleet/cli/node_agent.py: fdd85b8b3a99d064e032b2284f398ab434126951
fact_checked: 2026-12-03
confidence: high
hubs: [infrastructure]
---

# Native memory receipts for fleet checks

The runner records each original unit's peak separately: the dispatch parent and, when present, its loopback recipe unit. A receipt binds bytes to the original job, claim generation, node, run, boot and invocation. It does not add the two peaks or change the completed test verdict.[^writer][^decoder]

## Collection before closing

The tail reader waits until the parent unit is inactive or failed, then reads the native capture producer's journal entries for the original units. It appends the JSON inventory to the retained transcript before publishing its cache. Subsequent collection reads reuse that inventory. Only the final collector frame is decoded; a lookalike line printed by a recipe is not memory evidence.[^collection]

The decoder checks the unit against the exact run, the capture's cgroup against that unit's dispatch slice, and byte counts against the queue's exact integer range. Native cgroup receipts name the actual `/sys/fs/cgroup/.../memory.peak` locator. An empty inventory means no retained measurement; it never becomes a zero-byte measurement. Duplicate unit readings are rejected.[^decoder]

Memory reporting precedes verdict close and run retirement. A reporting failure leaves the run available for the next collection attempt, which sends the same retained readings through the existing `dispatch_report` action.[^settle][^writer]

## Explicit recovery of historical evidence

The existing node-agent command accepts `--recover-memory <job-id>` with its normal registry and node arguments. It requires the original node runner's terminal check, lint or test job and reads that run's original system-manager resource records. It uses the same decoder and memory writer, with the explicit `systemd-journal` source and original journal cursor. Missing records fail recovery; this command neither launches a replacement check nor closes the original job again.[^recovery]

These measurements provide evidence for allocation reviews such as [[fleet-centipede-allocation]]. This page describes the consumer contract; it does not claim every worker has the native capture helper or that every historical run has retained evidence.[^decoder][^recovery]

[^writer]: `tools/fleet/src/fleet/core/queue_memory.py` § report_memories; `tools/fleet/src/fleet/core/unit_memory.py` § encode_unit_memory.
[^decoder]: `tools/fleet/src/fleet/core/unit_memory.py` § decode_unit_memory and read_unit_memories.
[^collection]: `tools/fleet/src/fleet/core/unit_memory_journal.py` § journal_command, memory_read_script and separate_memory_response.
[^settle]: `tools/fleet/src/fleet/cli/node_settle.py` § settle and read_tail.
[^recovery]: `tools/fleet/src/fleet/cli/node_memory.py` § recover_memory; `tools/fleet/src/fleet/cli/node_agent.py` § main.
