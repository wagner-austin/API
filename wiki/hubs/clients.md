# Clients

`clients/` holds no client now. DiscordBot, the one that integrated the platform's services, was archived on 2026-11-01 ([[api-package-use-inventory]]), the game clients TankpitBot and RustedWarfareBot on 2026-12-02 with their wikis, at the tag `archive/2026-12-02-game-bots`, and NavProbe and OrderedKernels with API's second wave, at the tag `archive/2026-12-02-api-second-wave` (MCPs board task e990a28b). NavProbe's wiki, which recorded its determinism measurements, is kept at that tag under `clients/NavProbe/wiki/`.

The directory stays a declared package root (`scripts/make/project-roots.json`), so a client added later is selected, guarded and checked like any other package without a registry edit.

NavProbe measured determinism in *someone else's simulator*; `platform_core.determinism_env` holds the strings this monorepo's job submitter writes into every batch script. The shared finding, that reduction order is set by a variable read once at library load, is written up at [Reduction order is an environment variable read once](../pages/determinism-env-read-once-at-library-load.md).

<!-- Add pages here as they're written. Format: [Title](../pages/<slug>.md) -- one-line description -->
