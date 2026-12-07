---
title: Drained node serves hand over without an idle boundary wait
tags: [fleet, scheduling, latency]
related: ["[[fleet-centipede-allocation]]"]
source_paths:
  - tools/fleet/src/fleet/cli/node_serve.py
  - tools/fleet/tests/test_node_serve_expired.py
source_git_blobs:
  tools/fleet/src/fleet/cli/node_serve.py: f4b7f73c3a21bff249ee9222e4d326f08d75c2ec
  tools/fleet/tests/test_node_serve_expired.py: 2955286ef89c1e228965254908e59048313c82c5
provenance:
  - "MCPs board task 48e0b98d; retained Lacrymal fleet-node-sedona-2026-12-03.log lines 16437-16447: retirement at 16:24:36Z, age-expired handover at 16:26:50Z, next announce at 16:26:55Z."
  - "Regression-only API c7a7081b7: fleet b00b5306, 3770 passed and 23 failed, all new cases failing the intended handover-time assertion."
fact_checked: "2026-12-03"
confidence: high
hubs: [infrastructure]
---

# Drained node serves hand over without an idle boundary wait

A node serve keeps a watch collecting completed runs while its loop fills available capacity. The loop stops claiming after it latches either a changed rolled revision or its configured age limit. A drained positive-duration serve uses the existing immediate handover path for either reason, so the next runner can start without an additional fire-boundary wait.[^loop]

## The measured gap

On December 3, Sedona retired its final run at 16:24:36Z but did not hand over its age-expired serve until 16:26:50Z. The 134 seconds between those events were not check execution. The prior early-exit predicate covered changed revisions only; the age reason stopped fills but left the runner waiting for the boundary.[^incident]

This is one measured source of queue delay. Removing it does not establish a complete publication under 300 seconds. The handover change leaves resource reservations, database exclusivity and job eligibility intact.[^loop]

## Safe handover and regression

The early handover requires no launch in progress, no watched run and an idle settlement writer. A zero-duration serve still means one scheduled start, preserving its boundary behavior unless a changed revision independently requires handover.[^loop]

The regression drives the actual serving loop through the existing clock seam. It exhausts drain times from 165 through 275 seconds in five-second increments after an initial busy handover at 150 seconds. Launch completion, watched-run completion and settlement occur separately. Every case requires handover at settlement, no extra fill and no early closure; the unchanged implementation instead waited until 330 seconds.[^regression]

[^loop]: `tools/fleet/src/fleet/cli/node_serve.py` § serve_loop — the early handover predicate and unchanged launching, still_watched and close_if_idle guards; § handover_policy — zero-duration scheduled starts.
[^incident]: `tools/fleet/src/fleet/cli/node_serve.py` § module docstring, WHEN IT HANDS OVER — retained Sedona incident and the previous roll-only predicate.
[^regression]: `tools/fleet/tests/test_node_serve_expired.py` § test_expired_serve_hands_over_on_the_poll_after_all_work_drains — exhaustive generated drain times, independently timed launch/watch/settle states and exact handover assertions.
