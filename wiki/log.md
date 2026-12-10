# Wiki Operation Log

Append-only. Log structural operations (new hubs, decomposition, audits, cleanups). Routine page edits don't need a log entry — git history covers those.

## [2026-07-06] init | api monorepo wiki scaffolded
Hubs created: services, clients, libs, infrastructure
Notes: initial scaffold via /wiki-init. Empty pages/ — content added as subsystems get documented.

## [2026-07-07] first-batch | 3 starter pages
Pages written: monorepo-discipline, platform-workers-rq-pattern, service-port-map
Hubs updated: services (+1), libs (+1), infrastructure (+1)
Notes: all pages audited claim-by-claim against the code before landing — Redis client factory names, RQ harness helpers, monorepo-guards.toml location, service port assignments all verified in the source. Skipped writing more api pages this batch because deeper subsystem context (Kafka streaming in covenant-radar-api, Kohya-ss backend in Art-Trainer, MMS-LID in platform_langid) would require reading service internals; those pages should be written by someone who's touched the subsystem code, not paraphrased from READMEs.

## [2026-07-20] audit | all pages verified against current code
Pages audited: monorepo-discipline, platform-workers-rq-pattern, service-port-map (plus all 4 hubs + index)
Pages updated: index.md, hubs/services.md, hubs/libs.md, hubs/clients.md, pages/service-port-map.md, pages/platform-workers-rq-pattern.md, pages/monorepo-discipline.md (fact_checked bump only)

Findings and fixes (all applied):
1. **`doc-extract-api` service was missing from the wiki entirely.** Real service under `services/doc-extract-api/` with its own Dockerfile, poetry env, README, and layered `docker-compose.yml`. Uses port 8012 (host) → 8000 (container) per `services/doc-extract-api/docker-compose.yml:24`; runs `hypercorn` via Dockerfile CMD; depends on `psycopg` (postgres) and `platform_workers`. Added to: `index.md` services enumeration; `hubs/services.md` services list; `pages/service-port-map.md` port table with an inline note that the assignment is authoritative in the service's own compose file, not the root README. Root cause: root `README.md` Services table still doesn't list this service — the wiki inherited the omission because its citation chain terminates at the root README.
2. **"8012 is free" claim in service-port-map was wrong.** Corrected to "8013 is free". Also expanded step 3 of "Adding a new service" to describe the layered-compose pattern that doc-extract-api uses.
3. **`platform_devpost` lib was missing from `index.md` libs enumeration.** Added. (Already present in `hubs/libs.md`; added a one-line description parenthetical there to match the pattern of surrounding libs.)
4. **`qr-api` was cited as the canonical "doesn't need `platform_workers`" example — actually a heavy consumer.** `services/qr-api/src/qr_api/*` imports `redis_for_kv`, `run_rq_worker`, `WorkerConfig`, `readyz_redis_with_workers`, `RedisStrProto` across six modules. Corrected example to `github-stats-api` / `grandma-api` / `opportunity-radar-api` (grep-verified they have zero `platform_workers` or `rq` imports). Added an explicit "services that DO consume it today" list so the boundary is unambiguous.
5. **`readyz_redis` response shape was mis-described.** Wiki claimed "returns `{status: ready}` on success, 503 with a reason on failure". Actual: returns a `ReadyResponse` TypedDict `{"status": "ready"|"degraded", "reason": None|str}`; the consuming route maps `degraded` → HTTP 503. Fixed with the exact success/degraded shapes verified in `libs/platform_workers/src/platform_workers/health.py`.
6. **`platform_workers` RQ surface was under-documented.** The page named only `rq_queue` + `rq_retry` and called them "two thin helpers", but every service with a worker actually goes through `run_rq_worker(config: WorkerConfig)` as the entry point (see qr-api's `worker_entry.py`, etc.). Added a paragraph naming `run_rq_worker`, `WorkerConfig`, `get_current_job`, `rq_fetch_job` — verified as `__all__` / top-level `def`s in `rq_harness.py`. Added `readyz_redis_with_workers` alongside `readyz_redis` with its actual `SCARD`-on-workers-set behaviour.
7. **`hubs/clients.md` looked empty ("0 pages") — but the client `TankpitBot` maintains its own full three-tier wiki at `clients/TankpitBot/wiki/`.** Not a wiki bug per se, but a navigation gap: a new AI reading `api/wiki` would never find 50+ pages of TankpitBot knowledge. Added a section pointing at that wiki as the source of truth for tankpit facts, and defined what this hub SHOULD hold (monorepo-integration surfaces — none yet written).

Verified (no changes needed):
- `platform_workers` typed Redis factories — `redis_for_kv`, `redis_for_rq`, `redis_raw_for_rq`, `redis_for_pubsub` — all present at `libs/platform_workers/src/platform_workers/redis.py:{282,315,324,336}`.
- `rq_queue` + `rq_retry` — present at `rq_harness.py:{185,94}`.
- `monorepo_guards` rule count — the wiki says "20+"; actual is 25 `*_rules.py` files in `libs/monorepo_guards/src/monorepo_guards/`, each containing multiple rules. "20+" is correct and intentionally conservative.
- `monorepo-guards.toml` location — at repo root, path referenced in wiki resolves correctly.
- Every port `8000-8011` matched between README table, root `docker-compose.yml` port-map comment, and the wiki table.
- covenant-radar-api Kafka claim — `confluent-kafka = "^2.12"` in `services/covenant-radar-api/pyproject.toml:33`.
- PostgreSQL claim — root `docker-compose.yml` runs `postgres:16-alpine`; consumed by covenant-radar-api, doc-extract-api, and `covenant_persistence` lib.

Root causes recorded for the misses: (a) the wiki cites the root `README.md` as its primary for service enumeration, which itself omits doc-extract-api — future audits should cross-check `ls services/` against the README, not trust the README alone; (b) the qr-api "doesn't need workers" example was a guess based on the service name, not a grep of its imports.

`fact_checked` on all three content pages bumped to 2026-07-20.

## [2026-07-20] add | ClearGBM histogram split path page
Pages written: cleargbm-histogram-split-path
Hubs updated: libs (+1, 1 -> 2 pages)
Index updated: page count 3 -> 4; libs hub count 1 -> 2
Notes: written alongside the ClearGBM validation + reg_lambda fix session (libs/cleargbm/docs/VALIDATION_REPORT_2026-07-20.md). Page captures the durable knowledge — the two split paths (histogram at runtime, exact retained for tests), the O(K) claim with empirical verification (10k -> 1M samples: 0.92x ratio at K=64), sibling subtraction verified to 1e-15 per bin, the reg_lambda semantic fix that landed in this session's histogram.py + parallel.py, and the Rust vs Python fallback hook indirection. Every claim cites a code path with line-range or function locator. `confidence: high` on the pure math + verified empirical claims; the reg_alpha "not applied to split gain in either path" note is a design-boundary claim, not a bug claim.

## [2026-07-24] add + correct | leaf-normalized benchmarking; retired the Phase-I gap claim
Pages written: cleargbm-leaf-normalized-benchmarking
Pages updated: cleargbm-perf-experiments-2026-07-21 (Phase-I final benchmark marked SUPERSEDED; cnt_factor/counts-drop marked CLOSED)
Hubs updated: libs (+1 = 8 pages)
Index updated: total content pages 9 -> 10; libs hub count 7 -> 8

Notes: three corrections, each traced to a root cause rather than a restated number.

1. **The Phase-I gap (1.10x) does not reproduce and is retired.** Two independent causes. (a) The phase-I harness lived only in a session scratchpad (`scripts/benchmark_vs_lightgbm.py`, never committed) and was lost; every claim made after it disappeared was measured on the noisier phase-E shape, which also hardcoded "LightGBM numbers carry forward from an older manifest". Dividing a fresh cleargbm time by a stale LightGBM time is what produced a reported "1.40x gap" on 2026-07-24. (b) Its canonical statistic was the MIN of 5 repeats. Min is right about slow-side noise but wrong about the fast side: the first fits after idle run with full turbo headroom, a different power regime. Observed LightGBM seed 42 `min/med/mean/max = 0.486/0.828/0.740/0.874` -- one cold-start outlier drove a 1.751x +/- 0.538 gap where the median over the same samples gave 1.43x +/- 0.02. Replacement harness uses median, 2 discarded warmups, and alternates model order across seeds.

2. **counts-drop / cnt_factor is CLOSED, not open.** It was re-proposed as an interleaved-histogram "Phase 4". Rejected on two independent lines: it is already twice-measured (-5% and -16%, the latter with one-sided quality drift), and a max_bins sweep holding allocation count fixed shows cleargbm FLAT from 16->64 bins -- so at the benchmark's max_bins=64 the workload is not bound by histogram bytes, which is exactly what the change relieves. Also noted: cleargbm has no `min_sum_hessian_in_leaf`, so `counts` is the only leaf-size regularizer; LightGBM pairs derived counts with an exact hessian constraint, so adopting the approximation without that backstop is strictly worse than LightGBM's design.

3. **The headline "cleargbm is behind LightGBM" was mostly a measurement artifact.** cleargbm grows depth-wise, LightGBM leaf-wise with num_leaves=31. Measured leaf counts per tree: depth 3/4/5 match within 2%, but at the benchmark's depth 6 cleargbm builds 57.9 leaves vs LightGBM's 31.0 (1.87x). Authoritative 2026-07-24 run: cleargbm 1.2809s +/- 0.0638 vs LightGBM 0.8981s +/- 0.0719 -- raw 1.426x, leaf ratio 1.523x, **per-leaf 0.937x**, i.e. cleargbm is ~6% FASTER at equal tree size, with quality a statistical tie (cleargbm ahead on AUC-PR).

Harness now lives at `libs/covenant_ml/src/covenant_ml/benchmarking/` (layered, DI via Protocols, 100% statement+branch coverage) with entry point `libs/covenant_ml/scripts/benchmark_cleargbm_vs_lightgbm.py`. Placed in covenant_ml rather than cleargbm because covenant_ml already depends on both learners; cleargbm declares only numpy and would otherwise depend on its own competitor. Manifest: `libs/covenant_ml/docs/BENCHMARK_MANIFEST_2026-07-24.json`.

## [2026-07-21] add | cleargbm-perf-experiments-2026-07-21 empirical log
Pages written: cleargbm-perf-experiments-2026-07-21
Hubs updated: libs (+1 = 7 pages)
Index updated: total content pages 8 → 9
Notes: chronicles the 2026-07-21 perf-work session — five shipped commits (6.88s → 1.60s, 4.3× total speedup, gap to LightGBM 8.0× → 2.2×) plus three negative-result experiments (ordered arrays unpooled −4%, counts-backfill −5%, cnt_factor reconstruction −16% with quality drift). Meta-lesson recorded: splitting fused hot-loop work into more passes consistently loses more to overhead than it gains from bandwidth reduction — LightGBM patterns don't transfer 1:1 to cleargbm's context (sorted sample_indices, f64 everywhere, `unsafe_code = "forbid"`). Cross-links to tech-wiki pages that motivated each experiment (`~/PROJECTS/tech-wiki/pages/lightgbm-construct-histogram-inner.md`, `lightgbm-implicit-count-cnt-factor.md`, `lightgbm-score-t-float.md`, `lightgbm-prefetch-t0-macro.md`).

## [2026-07-21] update | cleargbm-perf-experiments phase I (bench harness fix — noise ceiling ±15% → ±1%)
Pages updated: cleargbm-perf-experiments-2026-07-21 (appended phase I section, retired phase-H final-benchmark table)
Notes: Austin flagged that bench noise (±0.15s on ~1s mean) was drowning sub-5% signals. Fixed via best-of-N in `benchmark_vs_lightgbm.py`: REPEATS_PER_MODEL=5 → 5 fits per seed × 3 seeds = 15 fits per model. Report MIN fit_time per seed (physically-correct estimator — CPU-work is bounded below, any slower run is background noise contamination; mean systematically overestimates by avg noise). Per-seed line now shows `fit=0.936s (min of 5: min/med/mean/max = 0.936/0.957/0.956/0.965s)` so noise band is visible. Result: LightGBM 0.83s ± 0.15s → **0.95s ± 0.01s**, cleargbm 0.98s ± 0.12s → **1.05s ± 0.01s**. Discriminable-Δ floor collapsed ~15% → ~1%. Cost: 5× wall-clock per bench. STABLE final: cleargbm **1.05s ± 0.01s** vs LightGBM 0.95s ± 0.01s = gap **1.10×** (10% slower). Cumulative 6.88s → 1.05s = 6.55× speedup, verified at ±1% precision. Wiki now carries an interpretable benchmark table for future experiments.

## [2026-07-21] update | cleargbm-perf-experiments phase H (LTO experiments + u32 sample_indices)
Pages updated: cleargbm-perf-experiments-2026-07-21 (appended phase H section)
Notes: two more experiments after phase G. (7) `[profile.release] lto = "fat"` regressed cleargbm 15% (1.05s → 1.20s); `lto = "thin"` was noise-neutral. Reverted — cargo defaults win here because our hot loop is already tight under `target-cpu=native` and LTO added no exploitable cross-crate boundary. (8) SHIPPED — sample_indices narrowed from usize (8 bytes on x86_64) to u32 (4 bytes) to match LightGBM's `data_size_t = int32` shape. New `crate::narrow::index_widen(u32) -> usize` — the second gated `#[expect(clippy::as_conversions)]` site in the crate (widening is infallible on all targets with usize ≥ 32 bits; try_from would add per-iteration branch in hot loop). Type-level lift across ~15 files: subsampling.rs, rng.rs (shuffle_partial), histogram/mod.rs (build_histogram* + reorder_grad_hess_into), hooks.rs (BuildHistogramFn), tree/{histograms,nodes,builder}.rs (BuildTreeInput.sample_indices, PendingNode, split_samples returns Vec<u32>, leaf_value_per_sample widen-at-write), pyo3_module (i64_slice_to_u32_vec at numpy boundary), all tests. 1133 lib tests pass. Result: cleargbm 1.05s → 0.98s ± 0.12s — mean ~7% better but well inside noise ceiling on this machine (bench stddev climbed 10× during phase H due to background process). Kept for structural cleanliness. Austin flagged the test-code refactor tax (50-100 literal edits per type lift across 5 test files) — testkit fixture-builder lift queued as follow-up (task #38).

## [2026-07-21] update | cleargbm-perf-experiments phase G (f32 gradient/hessian narrowing) — LightGBM parity within 1.13×
Pages updated: cleargbm-perf-experiments-2026-07-21 (appended phase G section)
Notes: SHIPPED — the LightGBM asymmetric-precision shape from `~/PROJECTS/tech-wiki/pages/lightgbm-score-t-float.md`. Narrow inputs (f32 gradients/hessians), wide accumulator (f64 histogram sums), widening via `f64::from(f32)` at write site (Rust equivalent of C++ `double += float`). New gated `crate::narrow::score_narrow` with the ONE `#[expect(clippy::as_conversions, clippy::cast_precision_loss)]` site in the entire crate — the rest still forbids `as` casts and precision-loss lints. Type-level lift across histogram/mod.rs, hooks.rs, tree/{histograms,nodes,builder}.rs, training/train.rs, and pyo3_module (numpy boundary narrows via `.iter().map(score_narrow).collect()`). Every test file that constructed Vec<f64> gradients/hessians updated to Vec<f32>. Result: cleargbm 1.23s → **1.05s ± 0.02s** (+15% faster), quality byte-parity except at f32 precision floor (AUC-ROC 0.6825 → 0.6822; AUC-PR 0.1416 → 0.1413; both within seed noise, still slightly higher AUC-PR than LightGBM's 0.1376). Gap to LightGBM: 1.47× → **1.13×**. Cumulative session: 6.88s → 1.05s (6.55× speedup); gap 8.0× → **1.13×** — within 13% of LightGBM. 1130 lib tests pass. Bench manifest: `libs/cleargbm/docs/BENCHMARK_MANIFEST_2026-07-21.json`.

## [2026-07-21] update | cleargbm-perf-experiments phase F (ordered-arrays-pooled + leaf-cache)
Pages updated: cleargbm-perf-experiments-2026-07-21 (appended phase F section)
Notes: two more experiments landed, BOTH wins. (4) ordered-arrays gather-elimination redone with proper amortization — hook-gated, per-node reorder reused across all n_features histogram builds AND across the smaller-child sibling-subtraction path (`libs/cleargbm_rs/src/histogram/mod.rs::build_histogram_ordered_trusted`, `hooks.rs`, `tree/histograms.rs`). Where experiment 1 lost 4% on unpooled allocation, the pooled version was neutral-to-slightly-positive. (5) LEAF-CACHE — profiling showed `predict_tree` at ~34% of wall-clock; tree builder already computes leaf value for every in-sample row, so `build_tree_with_leaf_assignment(input, hooks) -> (Tree, Vec<f64>)` returns the per-sample leaf assignments as a Vec (NaN sentinel for subsampled-out rows); training loop takes the fast path (direct lookup + add) and only falls back to `predict_tree` for NaN samples. When subsample=1.0 every row skips the tree walk. Result: cleargbm 1.60s → 1.23s (**+23% faster**), quality byte-identical (AUC-ROC/AUC-PR/log-loss/mean_pred/calibration_slope match to 4 decimals). Gap to LightGBM: 2.2× → **1.47×**. Cumulative session win: 6.88s → 1.23s = 5.6× speedup, gap 8.0× → 1.47×. Meta-lesson update: the two shipped wins share a pattern the three negatives lacked — amortization ratio matters (reuse over re-derive), and restructuring who owns already-computed information beats hot-loop micro-optimization once bytes-per-sample is minimized. 1124 lib tests pass; fresh bench at `libs/cleargbm/docs/BENCHMARK_MANIFEST_2026-07-21.json`.

## [2026-07-21] rewrite + add | cleargbm-histogram-split-path refreshed for Rust-only, 4 perf-roadmap pages added
Pages written: cleargbm-perf-column-major-sample-bins, cleargbm-perf-uint8-histogram-bins, cleargbm-perf-simd-histogram-accumulator, cleargbm-perf-leaf-wise-growth
Pages updated: cleargbm-histogram-split-path (rewritten to cite Rust sources; Python-fallback citations retired; fact_checked bumped to 2026-07-21)
Hubs updated: libs (+4, 2 -> 6 pages)
Index updated: total content pages 4 -> 8; libs hub count 2 -> 6
Notes: written after the cleargbm Rust-only refactor landed (commits bcca63a2, 1f20e166, 0696c31e, e8ddca8c, 98d57b2c). Each perf page is implementation-ready — cites the exact Rust file/line + function that needs to change, states expected impact against the 2026-07-21 benchmark baseline (cleargbm 6.88s ± 0.13s, LightGBM 0.87s ± 0.09s), lists prerequisites, and describes the test strategy. Order of implementation intended by the pages: column-major first (highest ROI, unblocks the rest), then uint8 bins, then SIMD, then leaf-wise (LAST — trades interpretability for capacity, do only if the other three don't close the gap). `confidence: high` on the column-major and uint8 pages (structural, cite fixed code); `confidence: medium` on SIMD and leaf-wise (impact estimates depend on ceiling assumptions not directly measured).

## [2026-07-24] correction | balanced-tree premise retracted from two pages
Pages updated: cleargbm-perf-leaf-wise-growth (§ "Interpretability cost" superseded; confidence note rewritten; fact_checked 2026-07-21 -> 2026-07-24; related +cleargbm-leaf-normalized-benchmarking), cleargbm-leaf-normalized-benchmarking (opening paragraph: "a full balanced tree" corrected)
Notes: both pages asserted that ClearGBM's depth-wise growth produces balanced trees with every leaf at roughly the same depth, and the leaf-wise page used that to argue leaf-wise growth would cost interpretability. A tree dump of a trained model refutes the premise: root-to-leaf path lengths range 4-6 at max_depth=5, 13 distinct features appear at depth 5 (so not oblivious either), and the leaf table already on the benchmarking page is itself disconfirming -- a full depth-6 tree has 64 leaves but ClearGBM measures 57.9 (47.15 on the authoritative run), because min_samples_split / min_samples_leaf / no-positive-gain retire branches early. The interpretability objection is therefore withdrawn, not weakened: the shape is already irregular, so leaf-wise changes which branches get deep, not whether any do. Rule-count runs the opposite way from the old assumption -- ClearGBM emits 47-58 leaves/tree against LightGBM's 31 for statistically tied quality, so depth-wise is the less readable of the two on a rules-to-read measure. Also recorded that no interpretability machinery (export_model_json, split-count importance, TreeSHAP, monotonic constraints) depends on tree shape, and that the real interpretability lever is oblivious trees -- a different change from leaf-wise. Meta-lesson: the claim had survived since 2026-07-21 because it was plausible from the algorithm name ("depth-wise") rather than read off a model; the disconfirming number was sitting in a table on a related page the whole time.

## [2026-07-30] add + correct | closed the cleargbm_rs doc gap left by the 2026-07-25 checkpoint
Pages written: cleargbm-f32-score-narrowing-reverted
Pages updated: cleargbm-perf-simd-histogram-accumulator (re-based against current code; fact_checked 2026-07-21 -> 2026-07-30), cleargbm-perf-experiments-2026-07-21 (Experiment 6 marked SUPERSEDED/REVERTED)
Hubs updated: libs (+1 = 9 pages; SIMD page description rewritten)
Index updated: total content pages 10 -> 11; libs hub count 8 -> 9

Notes: the crate's last commit is `8c06e47b` (2026-07-25) "checkpoint in-flight Rust core and ensemble work" — a rescue commit whose own message says the contents were "not authored or verified here." Nothing has touched `libs/cleargbm_rs` or `libs/cleargbm` since. Verified that checkpoint this session: `cargo fmt --check` clean, `cargo clippy --all-targets --all-features -D warnings` clean, 1209 Rust tests + 1 doc-test pass, `make rust-cov` segment gate 4027/4027 = 100.00%, guard 0 violations across 32 rule groups, ruff + strict mypy clean, 22 Python tests at 100% branch coverage. The code was finished; only its documentation was not.

Three fixes, each traced to the checkpoint rather than restated:

1. **`cleargbm-f32-score-narrowing-reverted` did not exist but was cited from code.** `src/narrow.rs:12` and `src/training/train.rs:199` both name that wiki slug as the source for reverting f32 grad/hess narrowing. The page was never written, so the only record of the decision was those two comments. Now written. Deliberately `confidence: medium`: the "8% slower" figure has no benchmark artifact anywhere — grep for f32/narrow/8% across `libs/cleargbm/docs/` returns nothing on this experiment, and the newest manifest (`BENCHMARK_MANIFEST_2026-07-24.json`, timestamp 2026-07-24T18:44:34) predates the revert. Mechanism is plausible (both widths fit in L2 at these node sizes once leaf-cache and ordered-arrays landed, so narrowing buys no bandwidth and adds a per-element widening); magnitude is unreproduced.

2. **A code comment contradicted its own code.** `src/histogram/mod.rs:104-107` still described the hot loop as reading f32 and widening via `f64::from(f32)`, while `HistogramRequest.ordered_gradients` is `&'a [f64]` and the loop adds f64 directly. Rewritten to state the f64-end-to-end reality and point at the new page. Only code change this session.

3. **The SIMD page described deleted code.** It was the last unshipped roadmap item but its "what's wrong today" cited a scalar `build_histogram` loop delegating to `HistogramBuffer::accumulate` with a per-sample bounds check and "zero unrolling" — all three false since `6a2d15b7`/the ordered-arrays work: `accumulate` is now test-only (every caller under `src/**/tests/`), the loop is `build_histogram_ordered_trusted` unrolled 8-wide, and the trusted path has no per-sample bounds check by design. Re-based, and the recommendation inverted: its Approach 1 conceded scatter has no native SIMD form on x86 and reduced to "load vectorized, unroll scalar scatters", which is exactly what the current hand-written loop already does — so only Approach 2 (bin-first reordering) is left, it has the same shape as the three already-measured pass-splitting losses, and the residual 1.426× raw gap is tree-shape (47.15 vs 30.96 leaves/tree) not histogram throughput, with per-leaf already 0.937×. Page now says do not start it as a perf play.

Also fixed, found while verifying the above: `cleargbm-histogram-split-path` cited `tree/builder.rs::compute_child_histograms`, which has lived at `tree/histograms.rs:199` since the `0fdb63f7` builder/nodes/histograms split. Locator corrected and `tree/histograms.rs` added to `source_paths`. `fact_checked` on that page deliberately NOT bumped — only this one citation was re-verified, not the page's O(K) measurement, reg_lambda history, or sigmoid-clip claims. It is still due a full audit.

Root cause for all three: the 2026-07-25 checkpoint committed a concurrent session's working tree to keep it recoverable, but that session never returned to update the wiki or reconcile its own comments — so the code advanced past its documentation and the citation chain broke in the middle. Rule for future rescue commits: a checkpoint of unverified work should carry a log entry naming what its docs still owe.

---
## [2026-07-31] correct | RustedWarfareBot was invisible to every monorepo-level doc
Pages written: none
Pages updated: none
Hubs updated: clients (rewritten — three clients enumerated with their lib surfaces; both game-bot wikis linked; TankpitBot page count corrected 50+ -> 67)
Index updated: clients hub description now names all three clients; libs line spells out covenant_domain/ml/nn/persistence and adds cleargbm_rs

Notes: `clients/RustedWarfareBot/` has its own README, Makefile, `agent/` JVM tree, `doctrines/`, `sweeps/`, and a full wiki, and is under active development — but appeared in **no** monorepo-level doc. Added to root `README.md` clients table, `docs/README.md` service-docs table, `docs/services.md` (a full entry, alongside a rewrite of the TankpitBot entry — which still advertised `RECOVER_FUEL`/`RECOVER_EQUIPMENT` modes and a `tankpit-probe` CLI that no longer exists), the directory trees in `docs/architecture.md` and `docs/development.md`, and the service→library matrix in `docs/architecture.md`.

Its matrix row is deliberately all-blank: RustedWarfareBot depends on `monorepo_guards` alone, no `platform_*` lib. Added a note under the matrix saying so, since a blank row otherwise reads as "not yet filled in" rather than "standalone by design".

The wiki's own structure needed no repair — 4 hubs, 11 pages, hub links resolve 1:1 against `pages/`, and every index count was already correct.

---
## [2026-07-31] audit | service README drift sweep; /healthz + /readyz contract made real
Pages written: none
Pages updated: pages/service-port-map.md (footnote 1 only — the "doc-extract-api is absent from the root README table" claim was stale; it is listed now)
Hubs updated: none
Index updated: none

Audited all 14 service READMEs against their code (routes registered, env vars read, pyproject deps, compose port mappings). Findings and fixes landed in the service docs, not here; the wiki-relevant part:

**The wiki's "every service exposes /healthz and /readyz" claim was false for four services** — grandma-api, transcript-api and opportunity-radar-api registered only `/healthz`, and procart-api registered `/health` and neither of the standard two. Rather than weaken the claim, the endpoints were added, so `pages/service-port-map.md` now describes the real contract: all 14 services expose both. transcript-api's `/readyz` checks Redis and worker presence (it enqueues STT jobs, so a reachable Redis with no worker is not ready); the other three have no queue or database and report ready whenever they serve, with the reasoning recorded in each handler's docstring. procart-api's `/health` was renamed rather than aliased, per the repo's no-backwards-compatibility rule, and its five referencing sites updated.

Also corrected in `transcript-api/src/transcript_api/api/routes/__init__.py:6`: its docstring had documented `GET /readyz — Readiness probe (checks Redis + workers)` for a route that was never registered. The docstring is now true rather than deleted.

Root cause worth recording: the health contract lived only in prose — the root README, this wiki, and each service's own README asserted it, but nothing enforced it. Four services drifted out of it without any check failing. A `monorepo_guards` rule asserting that every FastAPI service registers both routes would make the claim self-enforcing; not written this session.

---
## [2026-07-31] correct | doc-extract-api removed from the api monorepo
Pages written: none
Pages updated: pages/service-port-map.md (8012 row dropped, count 14 -> 13, Traefik router count thirteen -> twelve, footnotes renumbered), pages/platform-workers-rq-pattern.md (dropped from the platform_workers consumer list), hubs/services.md, index.md
Root docs updated: README.md services table

`services/doc-extract-api/` is gone. It was a superseded fork: the live implementation is `~/PROJECTS/MCPs/doc-extract-api`, which runs as the `mcp-doc-extract-api` container on 127.0.0.1:8018, carries 26 source modules to the api copy's 15, and tracks the corvis schema (`tenant_memberships`, `content_hash` dedup via `ON CONFLICT (tenant_id, content_hash)`, a `startup.py` that asserts expected migrations). Nothing in the api monorepo imported `doc_extract_api`, and the MCPs copy has the same pdfplumber + docTR extraction modules, so nothing was lost.

How the drift stayed invisible: the api copy's only link to corvis was through its *tests*, which walked up to `../MCPs/.env` for `DATABASE_TEST_URL` and wrote into `corvis_test`. Its production code was a snapshot of a schema corvis had moved past three times — `users` replaced by `accounts` + `tenant_memberships`, `content_hash` added NOT NULL, and `documents.category` promoted to a foreign key into the `document_categories` taxonomy (`irvine.council.agenda`-style slugs) while the service still validated against a flat 15-value list matching nothing. Those failures never surfaced because `make check` stops at the guard step, and this project's guards were red, so its tests had not run.

Rule this suggests: a service in this monorepo should not reach into another repo's `.env` for a database. That coupling is what let a dead fork keep "passing" while diverging from the schema it depended on.

## [2026-08-17] add+update | cleargbm boundary page, leaf-wise reference-implementation research folded in

Pages written: cleargbm-python-rust-boundary (new)
Pages updated: cleargbm-perf-leaf-wise-growth (design-alternative section: LightGBM's flat best_split_per_leaf_ + ArgMax vs this page's BinaryHeap sketch; the Shi-removal vs LightGBM-gain-poisoning fork a leaf-wise arm must decide; pointer to agent-board task 453c9234 which specifies growth_strategy + the paired-quality gate), cleargbm-histogram-split-path (stale _rust.py blob pin 17d203e5 -> 81518f4d; all 10 pins re-verified against the working tree before bumping fact_checked)
Hubs updated: libs (9 -> 10)
Index updated: total 11 -> 12
Notes: The boundary page records the post-ea7835d2 state: f7c61172 (07-21) deleted the compute path, ea7835d2 (08-17) deleted the packaging shim; maturin top-level module; _rust.py Protocol layer as the only Python mirroring Rust signatures. Primary-source backing for the leaf-wise design (captured serial_tree_learner.cpp, Shi 2007 thesis, XGBoost + Friedman papers) landed the same night in the TECH wiki, gradient-boosting-implementation hub; this wiki carries the codebase-side pointers only.

## [2026-08-18] update | NavProbe listed as a client; growth-policy scripts repointed after a package move

Hubs updated: clients (NavProbe added to the client list and to the dedicated-wiki section; the section header no longer says "both game bots", which was wrong twice over)
Index updated: clients hub description (NavProbe named, and the dedicated-wiki count corrected from two clients to three)
Pages updated: cleargbm-perf-leaf-wise-growth (footnote 11 repointed at the new script and package locations)
Root docs updated: README.md Clients table gains NavProbe
Notes: NavProbe had been on disk since 08-13 with 27 wiki pages of its own and appeared in neither the README nor this wiki, so the monorepo's own surface did not list one of its clients. It is a determinism instrument rather than a user-facing client and the hub says so, because filing it beside three bots without that sentence would misdescribe it.

The growth-policy experiment scripts moved from libs/cleargbm/scripts/ to libs/covenant_ml/scripts/, and the measurement logic they used to inline now lives in the covenant_ml.growth_policy package. The move was not tidying: libs/cleargbm depends only on numpy and cleargbm_rs, so xgboost, lightgbm and scikit-learn are all absent from its environment and the dataset path resolved only from libs/covenant_ml — the scripts could not have run where they were filed. libs/covenant_ml carries all three vendors plus the dataset at the exact relative path they read.

Rule this suggests: a script belongs in the package whose environment can run it, and "which venv has these imports" is worth checking before filing one. Two gates agreed the scripts were misplaced and neither was consulted at the time — libs/cleargbm's make check was red on them for strict-mypy, ruff ANN, the guards' print ban and its 100% coverage gate over scripts/, all at once.

## [2026-09-01] fill | the first two non-ClearGBM pages in a month, and a backend count that drifted

Pages written: `covenant-radar-backend-registry` (services), `determinism-env-read-once-at-library-load` (libs + infrastructure + clients)
Hubs updated: services, libs, infrastructure, clients
Index updated: 25 -> 27 pages; services 1 -> 2, libs 23 -> 24, infrastructure 1 -> 2; a stated coverage-shape paragraph added
Notes: this wiki was 22 ClearGBM pages out of 25. The index now says so in its own header, because a reader finding four hubs and no service pages should be told which silences are deliberate. Client depth IS deliberate — TankpitBot, RustedWarfareBot and NavProbe keep their own full wikis. Service and infrastructure depth is a real gap, and naming it is cheaper than letting the next session rediscover it.

**The clients hub carried stale counts for its own siblings**: TankpitBot 67 (actual 75) and NavProbe 27 (actual 37). Both now carry the date they were counted.

**The backend count.** `services/covenant-radar-api/README.md` says "Eleven model backends behind one interface — seven classifiers … plus four regressors", and elsewhere "all four `*_reg` backends". The seven is right. The four is not: `RegressorBackendName` is a `Literal` of five, so the total is twelve. The declaration is split across two libraries, which is how the miscount survives — `covenant_ml`'s `default_regressor_registry` wires three, and `mlp_reg` / `lstm_reg` come from `covenant_nn`. **Read the `Literal`, not either registry.**

Two commits date the divergence: `7e9b23d0` (2026-08-05) wrote the README's wording, `46b8d4a5` (2026-08-21) put the five-name Literal in `types_regression.py`. That second commit is a 32-file role split, so it dates the declaration's arrival in the file rather than in the codebase — the page says exactly that and no more, after the `no-deferral` rule refused an earlier draft that hedged with "not established here". The rule's message is worth repeating: *cite the source you DID read, or drop the claim*.

Not fixed here, deliberately: the README itself. Editing it to twelve buys agreement until the next backend lands. The durable form is a test asserting the README's count against `len(get_args(RegressorBackendName))`, which is a code change and belongs in its own commit.

**Why the determinism page is here rather than only in NavProbe's wiki.** `platform_core.determinism_env` is where this monorepo's run-comparability story actually lives, and it is unusually well-documented in place — measurements with dates, drivers and torch versions, and an explicit statement of what the control does NOT buy (not one of 72 SDPA digests moves, because the memory-efficient attention kernel is not a cuBLASLt call). NavProbe measures determinism in someone else's simulator; this configures it in ours. The clients hub now names that symmetry and links across, which is why the page declares three hubs.

Verified: both pages `wiki_audit_page` 0 errors / 0 warnings. The determinism page's first pass failed `hubs-membership-consistent` — the cross-link from hubs/clients.md counted as membership while the frontmatter listed only libs + infrastructure. The check reads prose links, not just inclusion-list lines.

## [2026-09-08] page | code-style QLoRA: guard conformance up, termination down
Pages written: code-style-qlora-terminates-worse-conforms-better
Hubs updated: services (+1), index 34 -> 35
Notes: the page exists because the aggregate result and the split result disagree
in SIGN, and only the split is informative. All 875 items read as uniform
degradation (guards -72, ruff -56); conditioned on both arms terminating
naturally, guards inverts to +18 at mid-p 0.020. The combined three-checker rate
-- the number a reader would quote -- is the AND of three checkers at a 3% floor
and is null in both corpora, so it reports "no effect" on a run containing two.
The page states the post-treatment-conditioning caveat rather than burying it:
termination is changed by the treatment, so the both-finished subset is not
random and the +18 is evidence rather than a randomised contrast.
Evidence was committed in 85632ff8 before the page was written; it had lived on
one machine, tracked by nothing, since 2026-09-04 for v1. Every source_paths
entry is blob-pinned, including the outcome and manifest records the tables
recompute from, so a later reader can re-derive every number rather than trust
the table.

## [2026-10-05] batch | covenant-radar and Model-Trainer service architecture
Pages written: covenant-radar-service-architecture, covenant-radar-domain-protocol,
covenant-radar-kafka-streaming, covenant-radar-optuna-optimisation,
model-trainer-service-architecture, model-trainer-finetune-strategy-seam,
model-trainer-run-record-provenance, model-trainer-known-answer-registry,
model-trainer-cloze-scoring-path
Hubs updated: services (+9), libs (+2, cross-listed), index 39 -> 48
Notes: board task 418aba78. Model-Trainer's existing pages were all research
results; these are the harness a session extends. Written from code, not the
loose docs under services/*/docs, which turned out stale in two places (the
ERNIE doc's "unsloth" strategy, removed 2026-08-17; the README's "three
domains", of which covenant is not one). Three findings are defects, not
documentation, and are recorded on the pages rather than fixed here:
the generic streaming worker the container runs never commits offsets and has
no dead-letter path; scripts.optimize discards its own determinism record and
fingerprints every run as unpinned; and RESEARCH.md's cleargbm entry says the
opposite of the second.

## [2026-10-25] new page | fleet-loki-tunnel-stall-cloudflared-start
Pages written: fleet-loki-tunnel-stall-cloudflared-start
Hubs updated: infrastructure (+1), index 49 -> 50
Notes: MCPs board task 8b70921f A2. loki's banner-exchange stalls were matched
against cloudflared's own records (loki's connector through cloudflared tail,
the hub's two tunnels) and found to start on the hub, in each per-call
cloudflared's SHA-256 of its own executable on a starved CPU; the fix is MCPs
board task 4c604f4d.

## [2026-10-28] update | WRDS evaluator reuse boundaries
Pages updated: wrds-equity-research-protocol
Notes: Board task 8b19319c. Re-read the frozen equity study, complete-calendar
outcomes, chronological split, resampling and paired-mean code. Pin their
sources and distinguish fixed window costs from turnover, fixed blocks from
moving blocks, and logical validation exclusion from permission isolation.
Record the verified queue audits and reuse the existing coordinator and journal.

## [2026-10-29] update | Research controller path ownership
Pages updated: wrds-equity-research-protocol
Notes: Board task 3261e090. The decoder now validates local Python and workspace
paths with the controller's filesystem semantics, while keeping remote roots,
entrypoints and images POSIX-only. Pin the repaired source and command reference;
keep controller portability distinct from the installed Linux runtime's provenance.

- 2026-10-29: Added evaluation-numerical-contracts: shared ranking correction, independent numerical tests, and explicit uncertainty/learning-curve/provenance limits (board 82a072db).

## [2026-10-30] decomposition | WRDS research navigation
Pages written: wrds-research-queue-admission, wrds-integration-ownership-review,
wrds-evaluation-reuse, crsp-monthly-study-design, crsp-monthly-data-contract,
crsp-monthly-holdings-validation, wrds-final-scoring, wrds-proposer-isolation,
wrds-baseline-readiness.
Pages updated: wrds-equity-research-protocol; libs hub and index.
Notes: Lifted all detailed paragraphs and all 28 footnotes from the former
555-line protocol at API 14b60b861 into focused pages, with source pins and
dated evidence attached. The existing slug is now the navigation entry; no
parallel wiki or repeated narrative. Replaced directional references with links
and corrected two stale implementation-status phrases. Board task daca401b.

## [2026-10-30] consolidation | Research index becomes a directory
Pages updated: Model-Trainer architecture, provenance, cloze, composition,
companioned training and trait instrument; Covenant Radar optimisation;
cartridge-QA retraction; Tankpit feature provenance; index and services hub.
Notes: Reduced docs/RESEARCH.md from 2,647 to 260 lines, retaining every
registered heading, all nine reviewed markers, the generated table and the
qualified producing commands. Detailed methods and findings stay in their
existing wikis. Exact per-project ranges at immutable API 4a145beef preserve
historical observations, missing-artifact disclosures and corrections without
maintaining a second copy. Updated consumers to that historical evidence;
the architecture page still pins the current registration list. The substantive
WRDS baseline remains unrun. Board task 52668052.

## [2026-10-30] verification | Research directory contracts
Pages updated: Tankpit feature provenance citations; current-index source pin
in Model-Trainer architecture.
Notes: The directory is now 265 lines after registering the existing
`hpc3.cli.execution_inspect` producer. Restored the exact headings required by
the existing registration test. Fleet job a2f25960 passed all 2,006 HPC3 tests
with 100% coverage at API dab06e0f4; independent audits closed both corrections
(board tasks a6a1243c and 554d0455). The eight affected API pages and Tankpit
feature-provenance page passed their published audits without errors or warnings.
OrderedKernels check 2365a4c4 passed 87 tests at 100% in 76 seconds after removing
repeated setup through the existing shared launcher and retaining lint as the
default target (API f561db26d, independently verified board task e5f71187).
The broader Model-Trainer check f6f71afb
failed on Sedona's missing Python headers, converter and writable data path;
its registration guard passed, but the suite is not green. Evidence is attached
to existing infrastructure task 01d642bd. The live-search verification is a
served case in the existing execution suite, not a second search mechanism.
Tankpit Linux check f67122d8 passed 7,663 tests at 100%; Windows CI run
41031155820 failed the previously reported cross-drive path handling, which is
recorded on the board separately from citation validation.
These checks establish documentation and registration behavior; they do not
establish a completed substantive WRDS baseline. Board task 52668052.

## 2026-10-30: freeze the monthly research runtime

Updated `wrds-baseline-readiness` with the separate installed monthly controller,
source and wheel identities, and native image build 58629088. Both generated
selfchecks and the image dependency check passed. The complete queue rehearsal,
substantive extraction and baseline remain outstanding. The operator's encrypted
bundle and evaluator key-custody requirement now precedes licensed staging.
Board tasks 474c840b and e6729a16; no new page or page-count change.

## 2026-10-30: bind encrypted inputs to monthly scoring

Updated `wrds-baseline-readiness` with required partition keys, checked private
storage, dataset-bound reconciliation and the separately installed encrypted
runtime. Native build 58629212 and two Linux fleet checks passed; GitHub Ubuntu
run 41054078619 passed all 4,836 cases at 100% coverage. The isolated proposer
and real admission controller produced the synthetic request queued as a332dd13.
The scheduled runner submitted native job 58629261 and automatically reconciled
its verified result; the queue closed passed. The live canary isolation probe
also passed. Native final-key delivery, forced-termination cleanup and WRDS-native
encrypted execution remain open. Board task e6729a16; no new page or page-count
change.

## 2026-10-30: reconcile encrypted research citations and scratch evidence

Full published-tree audit 8efe35ea found 35 stale source pins across 61 pages,
including 27 research pins. Re-read the changed sources and affected research
claims, corrected access-path and encrypted reconciliation descriptions, and
repinned ten research pages. Added native forced-kill and same-node follow-up
receipts to readiness, distinguishing eventual absence from immediate cleanup.
The eight non-research pin errors remain outside this correction; this entry
does not claim the whole wiki is clean. Board task e6729a16; page count unchanged.

## 2026-10-30: separate authoritative final release from compute consumption

Updated final-scoring and readiness pages for the private single-use grant at
API 66b17108f, replacing the compute-side journal interface. The existing
journal commits release before key acquisition; the worker consumes a durable
marker before opening and removing its delivered key. Added citations to real
subprocess scoring, concurrent consumption and failure tests. Rechecked seven
other research pages against the changed admission documentation and repinned
their unchanged numerical, validation and isolation claims. Native transport
and cluster final rehearsal remain open; installed runtime is still 44fa91cea.
Board task e6729a16; no new page or page-count change.

Verification: the first full gate at 66b17108f caught direct environment access
in the new subprocess test, despite all 4,850 tests passing. Reused the existing
shared environment reader in 9783dcd84; fleet gate f428dec3 on Serendipity passed
all 4,850 tests, 100% coverage, typing and guards. This is test/code evidence;
the grant extension has not received independent adequacy review.

## [2026-10-30] new page | Runner job trees and the on-host runner audit
Pages written: fleet-runner-disk-hygiene
Pages updated: fleet-runner-listener-isolation-and-dropped-jobs, hubs/infrastructure, index
Notes: records lavender's job-completed hook, the reaper's hook restarts, ci-clean's update and venv passes, and the lane's on-host runner audit (MCPs board tasks 621902c3 and faec98a5); repins the listener page's five stale sources after re-reading each cited line.

## 2026-10-31: recover licensed WRDS collection within bounded queue polls

Updated readiness and queue ownership for the successful licensed extraction
and encrypted collection. WRDS job 40554174 produced 24 declared outputs;
queue 872b9e09 verified them and the RunRecord after preserving a timed-out
transfer and reusing the completed allocation. Submission, collection and
verification now occupy separate polls. Added metadata-only provenance and a
live audit query that refuses changed record, output-count, wheel and final-bundle
identities. HPC3 staging, verifier corrections and the substantive baseline
remain pending. Board task da2a55dc; no new page or page-count change.

## 2026-10-31 — Bind collection closure to the executing controller

Audit a814e463 reopened collection because installation evidence did not
identify the closing interpreter or enforce verification-before-close. The
existing queue observation now measures both Python path and checksum. Adopted
queue 132859b5 reverified native 40554174 and the same RunRecord, then closed
passed with measured controller identity. The package check passed 2,578 tests;
95 actual host cases passed before the maintained fleet rollout. The revised
live query passed and seven altered-evidence probes returned zero. Readiness
retains pending independent acceptance, HPC3 staging and verifier hardening.
Board task da2a55dc; no new page or page-count change.

## 2026-10-31 — Verify sealed partitions and evaluator byte limits

Collection audit 9fe59092 verified both criteria at 20:37:43 UTC. The standalone
verifier now checks both exact ciphertext inventories before decryption and
enforces the evaluator-owned plaintext budget alongside the receipt. Real
encrypted regressions reproduced 17 failures before the correction; the full
corrected suite passed 4,988 tests at 100% statement and branch coverage. Installed
controller readback verified 581 application files. A ciphertext-only check of
the licensed collection verified all 20 files without acquiring keys or decoding
rows. Readiness retains HPC3 staging, licensed decoding and the study as remaining
work. Board task 9cbbc85f; no new page or page-count change.

## 2026-10-31 — Stage the encrypted licensed training bundle to HPC3

The existing staging command transferred 11 files, 1,789,968,254 bytes including
metadata, and verified each local and remote checksum plus certificate readback.
The program posted receipt bc09355e under its shared HPC reporting identity.
The positive audit predicate now returns one and seven altered-evidence probes
return zero. Final remote inventory contains only training/validation files and
the certificate under private directories; no final bundle or keys were sent.
Verifier audit a90c5a79 independently passed both criteria. Readiness records
the remaining compute-image update, licensed decoding and unrun study. Board
task a622165c; no new page or page-count change.

## [2026-11-01] audit | selection recovery and evidence corrections
Pages updated: the WRDS readiness, final scoring, queue admission, integration,
evaluation reuse and protocol pages; CRSP source, design and holdings pages;
evaluation-numerical-contracts. No pages or hub memberships were added.
The live board's reopened selection audit replaces the former pending-review
description. Four retained native allocations were measured and reconciled by
the corrected installed controller; their old queue requests still need the
explicit handover recorded as 04c0cdbe. The service itself recorded refusal to
select from an unsettled journal. These are synthetic operational measurements,
not a licensed baseline or complete winner-selection rehearsal.
Source-pin findings were traced to the selection reporter, exact-artifact
recovery lookup, caller tests, prior collection-phase repair and formatting.
The changed source and cited claims were reviewed before refreshing each pin.
GitHub run 41262419379 also exposed a real RET505 failure hidden by fleet
auto-fixing: the branch is corrected and the package's lint gate now checks
without rewriting source. Installed-runtime identities remain historical.
Published-page audits and search refreshes are recorded on a9b2927c. This
maintenance pass does not certify unrelated wiki pages or the substantive study.

The final published-page pass found three uncited paragraphs in readiness and
final scoring. Added locators to the recorded independent audit, recovery
service-report index and GitHub lint failure with the subsequent strict fleet
pass. The seven HPC pages had no source-pin errors; their 29 older citation
warnings remain explicitly tracked on existing task 52668052 rather than
being treated as verified historical measurements.

## [2026-11-01] maintenance | completed-controller handover implementation

Updated queue admission and baseline readiness with the published handover
contract, failed lint measurement, repaired 2,627-test fleet check and explicit
pending installation. Refreshed reviewed source pins in the existing ownership,
evaluation reuse and CRSP contract pages after lifting terminal verification
from poll into one shared implementation. No pages or hub counts changed.
Board tasks 04c0cdbe and 9dc6f80c distinguish operational recovery from the
lint repair; no live queue closure or licensed final evaluation is claimed.

## [2026-11-01] maintenance | installed controller handover and queue recovery

Recorded the verified repair audit, separate frozen queue adapter, real Linux
execution check, four installed handovers and four automatic queue closures.
The original requests, native allocation IDs and journal were preserved.
Updated readiness and queue ownership with service-report identities, actual
tampering refusals and read-only audit queries. Six unstarted requests were
replaced while retaining their admissions; their normal queue completion and
the selection rehearsal remain pending. No licensed final grant was released.

At 10:36:38 UTC the first fresh normal request also completed automatically,
with its queue receipt matching native job 58719001 and its verified result.
Added the service/queue evidence index and matching read-only audit query
results, including three altered-evidence refusals. Independent recovery
review and the full ten-trial selection study remain separate work.

## [2026-11-01] maintenance | service-authored synthetic selection evidence

Recorded the verified recovery audit and completion of all ten repeated
synthetic queue attempts. The measured controller published wrong-candidate,
wrong-seed, winner and repeated-selection reports through the existing service
reporter. Updated readiness and queue ownership with those reports and live
audit queries, while retaining independent selection review and licensed
execution as unfinished. No final grant was released.

## [2026-11-01] maintenance | verified selection and explicit resource policy

Recorded selection audit `72d4a03d` as VERIFIED and refreshed the readiness and
queue pages' source pins. The existing policy and recipe now carry mandatory
CPU and RAM requests; full suites passed 5,066 research and 2,162 HPC3 tests.
Documented the two corrected test defects and the remaining installed-controller
and native-preflight measurement. Licensed validation and final scoring remain
unrun; no study result is inferred from package checks.

## [2026-11-01] maintenance | synthetic queue-to-summary rehearsal completed

Recorded on wrds-baseline-readiness the five synthetic seeds that passed
through the shared queue as native jobs, the installed `summarize` over their
journal, and the reporter that posted its recomputed seed-averaged
moving-block reading. The journal was byte-identical before and after, and
`audit-probes.json` keeps the three read-only board queries that read it.
Evidence is under `tools/hpc3/artifacts/wrds-seed-summary-rehearsal-20261101`
(board task `673a4bc4`). This is a synthetic operational rehearsal; the
licensed baseline remains unrun and no final grant was released.

## [2026-11-01] create | api-package-use-inventory

Added the inventory the operator asked for of every top-level API package:
live deploy read from each default Railway host and the stack's hosts,
importers from every manifest's path dependencies, the last commit that is
neither multi-package nor one of a sweep, 30 days of fleet minutes, size and
RESEARCH.md registration, with a keep, archive or delete recommendation per
package. Nothing is archived until the operator picks (board task `a276f973`);
the Discord group's Railway state is unread without a credential and waits on
the operator. Linked from the infrastructure hub, whose count is now 7.

## [2026-11-01] maintenance | archive of twelve API packages

The operator had thirteen packages archived (board task `a276f973`); twelve
left in this change and data-bank-api follows with its callers' service mode.
Removed art-trainer-publishes-loras-another-repo-consumes, whose subject left,
and its services-hub link (services 21 pages, total 62). service-port-map
lists the seven services that remain, re-measured at seven `PathPrefix`
routers, with README.md and docker-compose.yml repinned; monorepo-discipline
repins README.md after its quoted lines moved unchanged. The clients and libs
hubs and api-package-use-inventory record what left and the tag
`archive/api-packages-2026-11-01` that keeps it.

## [2026-11-01] maintenance | data-bank-api archived with its callers' service mode

data-bank-api left the monorepo (board task `a9566810`) once covenant-radar-api
and Model-Trainer stopped storing through it. service-port-map lists six
services, re-measured at six `PathPrefix` routers, and now cites
covenant-radar-api's Dockerfile and compose and grandma-api's compose in place
of data-bank-api's deleted files; it also corrects the claim that every router
targets container port 8000 (grandma-api's targets 8080) and drops the private
DNS example, whose only instance left with the service.
covenant-radar-service-architecture says a missing model is now an error rather
than a download; model-trainer-service-architecture's HTTP row names the
filesystem stores; the cloze-scoring, declared-config and covenant pages are
repinned after reading each diff. monorepo-discipline re-sweeps its package
counts to 23 of 23 and repins README.md; platform-workers-rq-pattern re-lists
its three consumers and the readyz helper each calls. The services hub, the
index and api-package-use-inventory record the archive.

## [2026-11-01] decomposition | WRDS readiness evidence
Pages written: wrds-installed-runtime, wrds-operational-rehearsals, wrds-licensed-data-evidence, wrds-cleanup-evidence, wrds-baseline-20261101.
Pages updated: wrds-baseline-readiness, wrds-equity-research-protocol, crsp-monthly-holdings-validation, crsp-monthly-study-design, wrds-evaluation-reuse, wrds-integration-ownership-review, wrds-research-queue-admission, libs hub and index.
Notes: Replaced the 95,523-byte readiness diary with a short current-status page and focused fact/evidence pages. Underlying run artifacts remain authoritative; superseded narrative remains in git at fbff31147581c22e1a91a13108e89217c41a4380. Preserved the stopped licensed study and its cleanup gap, corrected the distinction between pre-entry and entry-date delisting, and documented the shared endpoint-validation correction. Board task c6bc5d05-22f5-4462-a1f7-eb40de1f28f1.

## [2026-11-01] evidence and audit | Encrypted CRSP protocol revision
Pages written: wrds-protocol-revision.
Pages updated: wrds-baseline-readiness, wrds-licensed-data-evidence, wrds-baseline-20261101, crsp-monthly-data-contract, libs hub and index.
Notes: Compared new revision claims and each identity with both real service reports, checked publication/verification against the shared implementation, and kept original extraction/study evidence historical. Reverified the unchanged source-reader claims before repinning crsp_extract after its manifest constructor was lifted for reuse. No observation decryption, runtime installation or successful baseline is inferred. The added page keeps transformation evidence out of the readiness summary. Board task 9a37c9a5-b981-4bf7-a4aa-5234b4ddcc96.

## [2026-11-01] evidence audit | Version-2 validation staging
Pages updated: wrds-licensed-data-evidence, wrds-baseline-readiness, wrds-protocol-revision.
Notes: Compared new staging claims with the controller, transfer and separate complete-tree service reports. Recorded eleven files plus certificate, unchanged pinned identities, 1,789,968,348 bundle bytes and both mode-0700 directories; marked staging complete while retaining pending runtime, cleanup and study work. Historical metadata-revision evidence remains scoped to its observation time. Board task 1fe61b29-b95e-42e6-b389-76a81e274c84.

## [2026-11-01] evidence audit | Corrected CRSP runtime installation
Pages updated: wrds-installed-runtime, wrds-baseline-readiness.
Notes: Bound the current controller and image identities to service inspections of 623 installed members, seven wheels and native build 58739821. Checked fourteen image files, two self-check passes and successful dependency checks. Retained the old queue adapter and stopped study as historical evidence; installation does not complete a current-runtime queue rehearsal, amended resource rules or a substantive baseline. Encrypted validation staging independently passed audit ac4a9dc7. Board task 1ec0dbcb-4c25-455f-9c16-b2b8e3177a68.

## [2026-11-01] evidence audit | Protocol-v2 automatic queue rehearsal
Pages updated: wrds-installed-runtime, wrds-operational-rehearsals, wrds-baseline-readiness.
Notes: Compared current-runtime claims with service preparation/native readings, shared queue completion and verified synthetic result bytes. Job 58740021 completed in seven seconds with four CPUs/16 GiB and sixteen verified inputs; the existing fleet worker reconciled it without a manual submit/reconcile call. The maintained pre-entry fixture is visible as an unfilled new purchase and separate prior-holding receivable. Kept licensed baseline execution, amended study rules and original failed-allocation cleanup outstanding. Board task be59eebf-5cfe-4116-986c-c84962f7cb18.

## [2026-11-01] new page | Corrected CRSP baseline freeze
Page added: wrds-baseline-v2-freeze; linked from libs and readiness, total 69 pages.
Notes: Recorded the explicit version-2 policy amendment, unchanged three candidate identities and five seeds, reduced baseline candidate ceiling, and feasible eight-CPU/128-GiB request. Service preparation read fifteen admitted attempts, native preflight admitted the request, and installed-controller inspection passed. No licensed evaluation or final release is claimed. The original failed allocation's separate cleanup audit passed. Board task 09113184-4de9-4a8b-8c77-d7ba3f24b92c.

## [2026-11-02] Study freeze | Licensed CRSP version 3
Pages written: wrds-baseline-v3-freeze
Pages updated: wrds-baseline-readiness, wrds-installed-runtime, wrds-operational-rehearsals, wrds-protocol-revision, wrds-licensed-data-evidence, libs hub, index
Notes: Publish immutable revision, complete encrypted readback, exact failed-span qualification and unchanged candidate matrix; distinguish queue submission from native completion and preserve failed-study history.

## [2026-11-02] Source diagnosis | All 27 version-3 refused paths
Pages written: wrds-v3-refused-path-diagnosis
Pages updated: wrds-baseline-readiness, wrds-baseline-v3-freeze, crsp-monthly-holdings-validation, crsp-monthly-study-design, wrds-baseline-20261101, libs hub, index
Notes: Native 58766611 reproduced 262000 paths and all 27 refusals with seventeen verified inputs. Record source flags, relative timing, the unchanged study journal and a narrow missing-price diagnostic correction; retain the protocol stop and separate required review/checks from collection success. Board task a9ad53ae-2ea9-4728-a9bb-d9d4795640c5.

## [2026-11-02] Qualification | CRSP outcome requirements
Page added: crsp-outcome-qualification; linked from readiness and libs, total 72 pages.
Notes: Re-read captured vendor definitions and existing path/partition owners. Separate execution assumptions, closed suspended spans, incomplete returns, late terminal values and prospective event-visibility checks. No new economic rule, vendor correction, candidate fitting or final release is claimed. Board task f963ee0b-7382-4d7a-a1db-9a7b4d5467a3.

## [2026-11-02] Diagnostic derivation | Encrypted CRSP cohort
Page added: wrds-encrypted-diagnostic-cohort; linked from qualification, readiness and libs, total 73 pages.
Notes: Checked each new claim against the current transformation, envelope, actual-trial rejection test and native reports. Preserve the first preempted attempt separately from its explicit retry; pending execution is not completion, subset derivation is not fresh extraction, and normal cleanup does not establish post-preemption reclamation. Board task 98379d28-9167-4467-ae1e-418eff3d91b5; live citation audit follows publication.

## [2026-11-02] Source comparison | Native encrypted vintage check
Page added: wrds-crsp-source-comparison; qualification, readiness and cohort pages updated; libs hub and index now 74 pages.
Notes: Preserve failed synthetic import attempt separately from two verified database rehearsals. Licensed job 40568218 found all 81920 queried rows unchanged; its diagnostic ciphertext reached HPC3 with a complete private-tree readback. No economic refusal, baseline, candidate fit or final release is declared resolved. Board task 80ad9ec5-9a56-46dd-a87b-0ae652d712ad; live citation audits follow publication.

## [2026-11-03] Corporate-action capture | Shared diagnostic owner
Page added: wrds-crsp-corporate-action-capture; linked from qualification, comparison and libs, total 75 pages.
Notes: Describe fixed event/detail projections and the lifted private capture lifecycle. Keep source implementation, fleet verification and native database evidence distinct; qualification remains open. Reverify affected source citations after moving the cohort reader and query bounds into shared owners. Board task fd32dc2e-b3c0-4e24-977c-8708667453e6.

## [2026-11-03] Action-case inspection | Reuse audit anchors and monthly windows
Page added: wrds-crsp-action-case-inspection; capture linked, libs hub and index now 76 pages.
Notes: Document authenticated case joins and their privacy and economic limits. Fleet verification and native rehearsal remain pending under board task 4fca73b7-9c36-47a9-a705-7541813c9338. Reverify existing cohort, capture, comparison and extraction claims after lifting the shared readers.

## [2026-11-03] Action-case evidence | Native replay and licensed coverage
Pages written: wrds-crsp-action-case-evidence.
Pages updated: wrds-crsp-action-case-inspection, wrds-crsp-corporate-action-capture, crsp-outcome-qualification, wrds-baseline-readiness; libs hub and index now 77 pages.
Notes: Preserve the failed strict-typing check and its corrected full-fleet pass. Native jobs 40569412 and 40569430 completed through existing controllers; synthetic output matches its fleet oracle exactly and the licensed join covers all 27 cases. Economic qualification remains open; independent review of task 4fca73b7-9c36-47a9-a705-7541813c9338 and live page audits follow publication.

## [2026-11-03] Version-5 boundary policy | Prospective decision for all 27 refusals
Page added: crsp-v5-boundary-policy; linked from crsp-outcome-qualification and the libs hub, index now 78 pages.
Notes: Two declared rule changes (unfilled entries without a closing trade; a delisting on an unsold exit with labels dated by late values) give 13 first refusals an explicit rule; NT held, MV, DG and both open tails keep refusing. Not installed, not run on licensed data; independent review and the native full-panel scan remain. Board task f963ee0b-7382-4d7a-a1db-9a7b4d5467a3.

## [2026-11-03] verification | Research directory search and producer checks
Pages updated: none.
Notes: MCPs 91afd89ed extended the served search case `execution/tests/served/research-wiki-search.test.ts` to name each case's wiki and to cover every wiki page the compact `docs/RESEARCH.md` links, adding 17 records in api-codebase, hpc3, tankpitbot and rustedwarfarebot; fleet job fd828ecb ran its 36 cases green through mcp-proxy-a on demure. Check review f9f52704 (audit f4a01e90) accepted the search and destination evidence and asked that the registration guard also be shown passing in the two other RunRecord producers, `services/Model-Trainer` and `tools/code-style-eval`. Model-Trainer's check was red at the consolidation commit on host prerequisites only, with the registration and entrypoint guards at 0 violations; it has passed on the fleet since 2026-11-01. The substantive WRDS baseline remains unrun. Board task 52668052-3978-48a8-9761-5059cc07b6fa.

## [2026-11-04] create | Battery refusal and the nixos-test tag
Pages created: fleet-runner-battery-refusal-and-nixos-test-tag (hub infrastructure; index now 79 pages, infrastructure 8).
Notes: Records why loki drained running NixOS VM checks off its charger and the two measured readings that replaced the pin: the linux probe's on_battery (a system battery discharging with no external supply online; lenovold's firmware conservation mode read Discharging on its charger at 2026-11-04T03:06Z and was refused until API e175d2a82 read the adapter beside it), the NODE_ON_BATTERY refusal, the runner's onBattery tick field kept 30 days by MCPs migration 903, and the nixos-test tool tag MCPs/fleet-nixos requires. MCPs board task 3268afdf-05b6-4757-b296-b698422f34fd.

## [2026-11-05] create | Weight-space programming on our own models
Pages created: model-trainer-weight-space-programming (hub services; index now 80 pages, services 22).
Notes: Records Model-Trainer's weight-program harness and its two HPC3 runs. Job 58906732: an LLM-written edit took a MountainCar policy from 0 to 1,024 of 1,024 episodes. Job 58906742: an LLM-written ablation of GPT-2's induction heads raised greedy loops from 44 to 125 of 256 against the untouched control. The records, programs and reader briefs are committed under services/Model-Trainer/results/weight-space. Board task 7964f9f6-68d6-43c2-8565-bb8e387ca694.

## [2026-11-25] create | The egress refusal
Pages created: fleet-runner-egress-refusal (hub infrastructure; index now 81 pages, infrastructure 9).
Pages updated: fleet-runner-battery-refusal-and-nixos-test-tag, repinned to the probe, refusal and probe-test blobs the egress change moved; its refusal quote moved from node_refusal.py:96-104 to :99-107 and its lenovold test quote from :489 to :506, each re-read at the new blob and unchanged in wording.
Notes: Records why lavender went on claiming checks on 2026-11-25 after losing its IPv4 lease while still answering ssh, and the reading that stops it: the capacity probe asks pypi.org and registry.npmjs.org from the node with curl --head, any HTTP answer from either is reach, and machine_refusal refuses a node that reached neither with NODE_EGRESS_LOST. MCPs board task e70cdf05-1c2e-4db1-b52b-93e8cd9fd4b5.

## [2026-12-03] create | Centipede allocation experiment
Pages created: fleet-centipede-allocation (hub infrastructure; index now 82 pages, infrastructure 10).
Notes: Records the seven-worker admission boundary with unchanged 1.5 GiB per worker, the six intended red cases against the eight-worker registry, and the selected current full-suite candidate. Full Sedona runtime and final memory remain unmeasured. Board task f5126fdd.

## [2026-12-03] create | Native fleet memory receipts
Pages created: fleet-check-memory-receipts (hub infrastructure; index now 83 pages, infrastructure 11).
Notes: Documents original-unit journal collection before verdict close, strict identity and byte validation, retained transcript evidence and explicit recovery without a replacement check. Board task ce72b966.

## [2026-12-03] create | Stack image admission
Pages created: fleet-stack-image-admission (hub infrastructure; index now 84 pages, infrastructure 12).
Notes: Records the strict distributor inventory, daemon image-ID and GPU device checks, and unpinned placement with database leases retained. Live rollout evidence remains separate. Board task 404747c3.

## [2026-12-03] create | Drained node serve handover
Pages created: fleet-node-serve-handover (hub infrastructure; index now 85 pages, infrastructure 13).
Notes: Records the measured 134-second Sedona idle gap, the guarded age-expiry handover and exhaustive regression. This bounded repair is not an aggregate publication timing result. Board task 48e0b98d.

## [2026-12-04] cleanup | API's second wave archived
Hubs updated: services, libs and clients name the thirteen packages that left (four services, seven libraries, two clients) and the tag archive/2026-12-02-api-second-wave; the index drops the navprobe sibling wiki and recounts the services and clients hubs' scope.
Pages updated: api-package-use-inventory (a second-wave section; docs/RESEARCH.md repinned), service-port-map (two services and two PathPrefix routers re-measured; README.md and docker-compose.yml repinned, Model-Trainer's compose and Dockerfile pinned in place of grandma-api's), monorepo-discipline (README.md repinned at the moved lines; the strict and coverage sweep re-run, 12 of 12), platform-workers-rq-pattern (its consumers re-grepped).
Notes: No page was created or removed, so the index count stays at 85. MCPs board task e990a28b.

## [2026-12-08] cleanup | API's ML research archived
Pages removed: 73, read at the tag archive/2026-12-08-ml-research (API f007695295c8): the 22 ClearGBM pages, the covenant-radar, Model-Trainer, code-style, corpus-attachment, evaluation-contract and platform-workers pages, the WRDS and CRSP markets study pages, and service-port-map. Hub removed: services.
Hubs updated: libs names the eight libraries that left and keeps platform_core and monorepo_guards; infrastructure drops the code-style cross-listing and its intro now describes the fleet and the unused compose stack; clients describes determinism_env by its remaining writer. The index recounts to 3 hubs and 12 pages (libs 1, infrastructure 12, clients 1) and drops the WRDS entry point.
Pages updated: api-package-use-inventory (a third-wave section; covenant-radar's data/external moved to provenance at the tag; docs/RESEARCH.md repinned), determinism-env-read-once-at-library-load (the platform_ml tier replaced by hpc3's sbatch renderer; every footnote re-read at its new lines; blob repinned), monorepo-discipline (strictness sweeps 2 of 2; README.md repinned at its new lines 81-82; the Rust-guards bullet dropped). SCHEMA's examples now name paths that exist.
Notes: MCPs board task 067cc19d, ruling "yes to both. were clenaing up".

## [2026-12-10] update | Stack capability retired
Pages updated: fleet-stack-image-admission (retitled; the stack tag's inventory, image and GPU admission removed with linux_stack_probe.py; the three former stack projects now require testdb and cxx; every source repinned). Hub updated: infrastructure's entry renamed to match.
Notes: No page was created or removed, so the index count stays the same. MCPs board task c95335d2.
