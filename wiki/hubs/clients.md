# Clients

Clients in `clients/`. DiscordBot, the one that integrated the platform's services, was archived on 2026-11-01 ([[api-package-use-inventory]]), and the game clients TankpitBot and RustedWarfareBot on 2026-12-02 with their wikis, at the tag `archive/2026-12-02-game-bots`. NavProbe consumes nothing and is a measurement instrument rather than a user-facing client:

- **NavProbe** — a reproducibility instrument for simulated navigation, not a bot: it drives someone else's simulator (MJX on JAX, MuJoCo-Warp) and answers whether a fixed seed and a fixed action sequence produce the same bytes. Standalone — `monorepo_guards` is its only in-repo dependency.

This hub covers each client's architecture, its integration surface into the shared platform libs, and client-specific quirks.

## NavProbe has its own dedicated wiki

It maintains a full three-tier, schema-conformant wiki and is the source of truth for its own domain — this hub does NOT restate any of it.

- [NavProbe wiki index](../../clients/NavProbe/wiki/index.md) — 5 hubs, 37 content pages (counted 2026-09-01): determinism measurement, rendered observations, instrument design, simulator adapters, platform constraints. A measurement page carries a `measured_with` block, because a determinism verdict without its seed, step count, batch width and backend states nothing.

  NavProbe measures determinism in *someone else's simulator*; `platform_core.determinism_env` configures it in *this monorepo's own training stack*. The two are the same question asked from opposite sides, and the shared finding — that reduction order is set by a variable read once at library load — is written up at [Reduction order is an environment variable read once](../pages/determinism-env-read-once-at-library-load.md).

Cross-platform client facts that would belong *here* rather than in a client-specific wiki are integration surfaces into the monorepo — `platform_core.logging` config, `monorepo_guards` conformance, hypothetical future `platform_workers` job-enqueue paths. None of that has been written yet; add pages here as those surfaces materialise.

<!-- Add pages here as they're written. Format: [Title](../pages/<slug>.md) -- one-line description -->
