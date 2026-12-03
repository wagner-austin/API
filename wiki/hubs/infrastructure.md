# Infrastructure

The cross-service platform that makes the monorepo run — Redis (queues + RQ), PostgreSQL (persistence for covenant + services that need it), Traefik (reverse proxy for the FastAPI fleet), docker-compose orchestration, and the monorepo-wide build + test + lint conventions (strict mypy, 100% coverage, `monorepo-guards.toml`). Covers boot + lifecycle patterns, per-service Dockerfile conventions, CI + local dev topology, and the cross-service contracts that keep the fleet consistent.

[Monorepo Discipline](../pages/monorepo-discipline.md) -- the three cross-cutting rules every service and lib enforces: strict mypy (zero `Any`), 100% coverage (statements + branches), `monorepo_guards` static analysis (20+ Python + Rust checks)

[Reduction order is an environment variable read once](../pages/determinism-env-read-once-at-library-load.md) -- why the cuBLAS / cuBLASLt / BLAS-thread strings live in `platform_core`; setting them after library load is accepted in silence; zero cuBLASLt workspace removes split-K, what that measurably buys across cards, and what it explicitly does not buy

[Guard-pass as a fine-tune metric](../pages/code-style-guard-pass-instrument-limits.md) -- what code-style-eval can and cannot measure: truncation gates the metric before any checker runs, the sandbox's import boundary, why installing the corpus's deps changes the instrument and must enter the fingerprint, and the exact-McNemar power the 392-item corpus does not have

[Runner listeners and dropped jobs](../pages/fleet-runner-listener-isolation-and-dropped-jobs.md) -- why lavender's runner listeners sit in an unbounded `listeners.slice` with each job moved into a scope of the bounded `runners.slice`, why `MemoryLow` could not protect them, and how the hub's reap pass ends a Worker only when GitHub reads its runner not busy (the offline busy=true incident)

[A node on battery takes no check, and NixOS VM checks go to whichever node measures KVM](../pages/fleet-runner-battery-refusal-and-nixos-test-tag.md) -- why loki drained running NixOS VM checks off its charger: the probe's on_battery reading (a system battery discharging with no external supply online, lenovold's conservation mode and peripheral batteries excluded), the NODE_ON_BATTERY refusal, the 30-day tick history that keeps each verdict, and the measured nixos-test tag that routes MCPs/fleet-nixos instead of a pin to loki

[A node that cannot reach the internet takes no check](../pages/fleet-runner-egress-refusal.md) -- why lavender kept claiming checks after losing its IPv4 lease while still answering ssh over the tailnet: the probe's egress reading (curl --head to pypi.org and registry.npmjs.org from the node, any HTTP answer from either is reach, curl's absence unreadable), the NODE_EGRESS_LOST refusal between the battery and the load refusals, the tick that claims nothing, and the network-namespace case that proved it red first

[Runner job trees and the on-host runner audit](../pages/fleet-runner-disk-hygiene.md) -- why lavender's root reached 190 GB against its 150 GB ceiling: each runner install's `_work` kept its last job's torch venvs and clones until its next job; the job-completed hook that empties them as each job ends, the reaper restart that reaches a busy runner, what ci-clean still removes, and the lane case that runs the runner audit on lavender (0 DRIFT once the unread rw-game jar left the roster)

[loki's tunnel stall is the hub starting cloudflared](../pages/fleet-loki-tunnel-stall-cloudflared-start.md) -- why fleet ssh to loki timed out "during banner exchange": loki's connector and the hub's tunnels recorded nothing, a quiet machine on the same uplink saw no stall, and the seconds went into each per-call `cloudflared` hashing its own 40 MB executable on the CPU-starved hub; the A/B against one long-lived forwarder

[Which API packages are used](../pages/api-package-use-inventory.md) -- the 2026-11-01 inventory of every top-level package: live deploy read from Railway and the hosts, importers, last own change, fleet minutes and size, with a keep, archive or delete recommendation for the operator to pick from

[Centipede worker allocation](../pages/fleet-centipede-allocation.md) -- seven-worker admission, unchanged memory accounting and the limits of the pending full-suite Sedona experiment

[Native memory receipts for fleet checks](../pages/fleet-check-memory-receipts.md) -- original-unit journal collection before close, exact receipt identity and explicit historical recovery

[Stack image admission](../pages/fleet-stack-image-admission.md) -- one distributor inventory, exact image and network checks, real GPU device access and capability-based placement with database leases retained

[Drained node serve handover](../pages/fleet-node-serve-handover.md) -- age-expired runners use the existing safe idle handover instead of waiting another fire boundary

<!-- Add pages here as they're written. Format: [Title](../pages/<slug>.md) -- one-line description -->
