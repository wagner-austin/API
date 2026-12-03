---
title: Centipede worker allocation and the Sedona experiment
tags: [fleet, capacity, centipede, validation]
related:
  - "[[monorepo-discipline]]"
source_paths:
  - tools/fleet/registry/projects/centipede.json
  - tools/fleet/registry/machines/sedona.json
  - tools/fleet/registry/machines/lavender.json
  - tools/fleet/src/fleet/core/capacity.py
  - tools/fleet/src/fleet/contracts/project.py
  - tools/fleet/tests/test_centipede_seven_workers.py
  - wiki/evidence/centipede-sedona-1796275831-loopback.jsonl
source_git_blobs:
  "tools/fleet/registry/projects/centipede.json": 7d173edeefe2f3f58f331ee447f73170b71d17b4
  "tools/fleet/registry/machines/sedona.json": b1adca80507a8b8ab1cfe12d84535aa695e6bb20
  "tools/fleet/registry/machines/lavender.json": 07c90002a3ec156656918eaf9c96eafe6445f916
  "tools/fleet/src/fleet/core/capacity.py": 64dcabb01df3e134c2924a43d292450b8fbef646
  "tools/fleet/src/fleet/contracts/project.py": e3d9a89a9048d34cdbd820b08632f8eb95d55d1b
  "tools/fleet/tests/test_centipede_seven_workers.py": c09f9e1fbad5c2104a9b2d63941ae8e7659eda37
  "wiki/evidence/centipede-sedona-1796275831-loopback.jsonl": 4d7f2693c5d16ec6243bcbdacb3378819f70b5bd
fact_checked: "2026-12-03"
confidence: high
hubs: [infrastructure]
---

# Centipede worker allocation and the Sedona experiment

The canonical Centipede row sets a seven-worker minimum, a 1.5 GiB charge per worker and a five-minute ordinary-check estimate. It retains the GPU requirement and the separately measured optional-mutation checker and runner. The minimum is an admission threshold, not a claim that seven workers finish the current suite within five minutes.[^contract]

Ordinary job memory is workers multiplied by the unchanged charge: seven workers reserve 10.5 GiB and eight reserve 12 GiB. Sedona separately reserves 1.5 GiB for its owner. With otherwise admissible inputs, 12 GiB available therefore meets the seven-worker boundary; values below that boundary do not. The node's quota, current work, pressure, tags and other existing gates still apply.[^memory][^admission]

The minimum also participates in the existing per-job ceiling. Lavender declares 16 logical cores with eight reserved and permits more than one check: its half-share is four, so the ceiling is max(7, 4) = 7. Lowering the minimum therefore also lowers its idle grant from eight to seven under an eight-CPU quota. Sedona can still grant eight at 13.5 GiB available. No node-specific ceiling override is introduced.[^ceiling]

For queued GPU work, the capacity module also offers a width that would fit after existing live bookings drain. It uses the same `assess` function with zero live bookings while retaining measured free memory, CPU quota, owner reservations, tags and pins. It never adds booked RAM to measured available RAM. These additional offers allow the queue to leave capacity free; they do not authorize launch before the project fits the current measurements.[^drain]

The new cases read the shipped registry and require seven-worker grants at 12.0, 12.62, 12.7, 13.0 and 13.49 GiB available. A separate quota case requires seven workers when one of Lavender's eight CPU slots is occupied. The first run against the old eight-worker declaration failed all six intended assertions, with 3,647 other tests passing and 100% coverage; it completed its check phase in 57 seconds.[^cases][^red]

The full-suite experiment passed on Sedona at candidate `97342aac625b3c5df188e2953909f2042e85c1e0`, with seven workers and API registry `214fefba05124ba004c3426b822e9ee0cc5eb030`. All 2,793 cases passed: 2,452 Node cases and 270 focused browser cases produced merged 100% statements, branches, functions and lines, followed by 71 walks. The actual check phase lasted 265 seconds; its budget footer reported 263 seconds. Dispatch creation to completion took 279.808 seconds, including 0.233 seconds before claim. This single measured candidate and grant met the five-minute limit; it does not establish Lavender's seven-worker runtime or the duration of a whole repository publication.[^experiment]

The completed check's systemd journal records a final peak of 9,839,984,640 bytes (9.1642 GiB), zero swap peak and 263.977 seconds of unit wall time, below its unchanged 10.5 GiB job reservation. No timeout or manual cleanup occurred. The merged coverage table in the full transcript is the coverage evidence: the separately captured `.scratch/node-coverage/coverage-summary.json` is a Node-only partial report and must not be cited as the merged result.[^resources]

[^contract]: `tools/fleet/registry/projects/centipede.json` § minimum_workers, worker_ram_gb, expected_minutes, required_tags, mutation_checker and mutation_runner.
[^memory]: `tools/fleet/src/fleet/contracts/project.py` § run_ram_gb; `tools/fleet/registry/machines/sedona.json` § budget.reserved_ram_gb. Arithmetic: 7 × 1.5 + 1.5 = 12 GiB; 8 × 1.5 + 1.5 = 13.5 GiB.
[^admission]: `tools/fleet/src/fleet/core/capacity.py` § assess, quota_room and workers comparison against minimum_workers.
[^ceiling]: `tools/fleet/src/fleet/core/capacity.py` § job_ceiling and assess; `tools/fleet/registry/machines/lavender.json` § dispatch.logical_cores and dispatch.budget; `tools/fleet/registry/machines/sedona.json` § dispatch.budget. Arithmetic follows the declared minimum, reserved cores and existing share divisor.
[^drain]: `tools/fleet/src/fleet/core/capacity.py` § draining_projects: the additional GPU-only offers reuse assess with a replacement live-load value and preserve the remainder of NodeState. Its documented contract permits drainage only, never launch.
[^cases]: `tools/fleet/tests/test_centipede_seven_workers.py` § test_sedona_admits_seven_workers_without_discounting_memory and test_lavender_can_grant_seven_remaining_cpu_slots.
[^red]: [synthesis] Fleet job `a08f3e87-0b27-4e99-87a9-0b3343522082`, API `45400e95adefc8eb00e34e6c66b477bdc5626ca1`; actual transcript `loki:/home/corvis/fleet/stage/logs/tools-fleet-loki-1796274955.log`, read through the six intended failures and final phase footer on 2026-12-03.
[^experiment]: [synthesis] Fleet job `8b762ca4-9a62-4d5d-936b-29c663d572ef`, submitted by the existing Centipede owner for task `8323859c`; actual transcript `sedona:/home/corvis/fleet/stage/logs/centipede-sedona-1796275831.log`, copied to `/tmp/centipede-sedona-full.log` and independently read on 2026-12-03. The merged table follows the 2,722-case report and precedes the 71-case walks report; phase boundaries are 05:30:40–05:35:05Z. Dispatch creation, claim and completion are 05:30:29.367Z, 05:30:29.600Z and 05:35:09.175Z. Board task `f5126fdd` records the measurement in post `8257789a-f971-46ab-a1f6-a4968e23d589`.
[^resources]: `wiki/evidence/centipede-sedona-1796275831-loopback.jsonl` § final `unit_log_resources` record: `MEMORY_PEAK=9839984640`, `MEMORY_SWAP_PEAK=0`, `CPU_USAGE_NSEC=1706951196000`, wall 263.977 seconds. Original Sedona system journal for `fleet-centipede-sedona-1796275831-loopback.service`, independently read on 2026-12-03 and retained byte-for-byte; SHA-256 `a87e40b8491efdc2e4d1147577a15e789a401e62140e983df09461c4235de0b9` matches `/tmp/centipede-sedona-loopback-journal.txt`.
