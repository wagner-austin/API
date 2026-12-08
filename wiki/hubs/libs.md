# Libs

Shared libraries in `libs/` — the reusable core the tools build on. Search here BEFORE adding a cross-cutting helper.

- **platform_core** — infrastructure primitives: config, logging, errors, JSON utilities, run comparability and determinism, which `tools/fleet`, `tools/hpc3` and the wake tools import.
- **monorepo_guards** — the code-quality rule engine (20+ static analysis checks).

Every domain and ML library has been archived. `platform_discord`, `platform_music`, `platform_email`, `procart` and `instrument_io` left on 2026-11-01, and `platform_calendar`, `platform_codebase`, `platform_devpost`, `platform_kaggle`, `platform_stt`, `platform_langid` and `platform_translate` with API's second wave on 2026-12-04, at the tag `archive/2026-12-02-api-second-wave`. The ML research libraries `platform_ml`, `platform_workers`, `covenant_domain`, `covenant_ml` (its WRDS and CRSP markets research included), `covenant_nn`, `covenant_persistence`, `cleargbm` and `cleargbm_rs` left on 2026-12-08 with the pages that documented them, at the tag `archive/2026-12-08-ml-research` ([[api-package-use-inventory]]).

[Reduction order is an environment variable read once](../pages/determinism-env-read-once-at-library-load.md) -- `platform_core.determinism_env`: why the cuBLAS / cuBLASLt / BLAS-thread strings live in the dependency-free tier, the read-once-at-load timing trap, and `SetEnvProtocol`'s deliberately absent read side

<!-- Add pages here as they're written. Format: [Title](../pages/<slug>.md) -- one-line description -->
