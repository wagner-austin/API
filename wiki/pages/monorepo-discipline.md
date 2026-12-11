---
title: Monorepo Discipline — strict mypy, 100% coverage, monorepo-guards
tags: [monorepo, typing, testing, guards, workspace-discipline]
related:
  - "[[determinism-env-read-once-at-library-load]]"
source_paths:
  - tools/fleet/src/fleet/core/lane_budget.py
  - tools/fleet/src/fleet/core/run_summary.py
  - tools/fleet/src/fleet/core/linux_unit_end.py
  - tools/fleet/src/fleet/core/run_registry.py
  - tools/fleet/src/fleet/core/check_figures.py
  - tools/fleet/tests/test_lane_budget.py
  - tools/fleet/tests/test_lane_budget_native.py
  - "tools/maketools/src/maketools/budget_run.py"
  - "tools/maketools/src/maketools/lift.py"
  - "tools/maketools/tests/test_lift_selection.py"
  - "tools/maketools/tests/test_budget_deadline_real.py"
  - monorepo-guards.toml
  - libs/monorepo_guards
  - README.md
source_git_blobs:
  "tools/fleet/src/fleet/core/lane_budget.py": bc88a55b4f59d33b0853fa35ddb1a664656f6a5c
  "tools/fleet/src/fleet/core/run_summary.py": 06f90da5b4d3c93acaa582fbb32ee98c37f74c13
  "tools/fleet/src/fleet/core/linux_unit_end.py": 7f2f3ba48bbc9ac09949d0a52cb8bda85f62b21a
  "tools/fleet/src/fleet/core/run_registry.py": ba1a678a98c5d734c734bc31f6c48df76a307321
  "tools/fleet/src/fleet/core/check_figures.py": 126f8659ffbbf5ef140b968d2e14e04cf53496ef
  "tools/fleet/tests/test_lane_budget.py": 4abcc65d20380044751a1265d484c498e5220199
  "tools/fleet/tests/test_lane_budget_native.py": 99d9a55639f2ee1ba9876f9b2a1a7b193fc4ebdd
  "tools/maketools/src/maketools/budget_run.py": df8a39d0cf3fc9a4ad9ec0a296f89a0ea055d44d
  "tools/maketools/src/maketools/lift.py": 5c1e7d251fd8a8d9f6c8732c3789888e3d9ab863
  "tools/maketools/tests/test_lift_selection.py": 5fc42ef71d31b13ad73eac3484376b5e7c259c32
  "tools/maketools/tests/test_budget_deadline_real.py": 321f3917922b6e6fa3ce9efce472c90256747653
  "monorepo-guards.toml": 496d1d68863cdea918fb7a0f94153179d711805e
  "README.md": 9710d8f4f053a1ffc73c13d7d3f86e29fe6a8dbe
provenance:
  - "2026-12-11, MCPs board task 47f957cd: repinned lane_budget.py, linux_unit_end.py, and test_budget_deadline_real.py after refreshing tools/maketools/lift-lock.json against MCPs main moved check_budget to corvis_stdlib.check_budget and process-stop modules to process_stop; re-read each file and confirmed only import paths moved with no behavioral or claim change."
  - "2026-12-08, MCPs board task 067cc19d: API's ML research was archived at the tag archive/2026-12-08-ml-research, taking every package out of services/ and all but platform_core and monorepo_guards out of libs/. The strictness sweeps in footnotes 2, 3 and 5 were re-run over the two libraries left (2 of 2), their representative file moved from libs/covenant_ml to libs/platform_core, and the coverage example moved from covenant-radar-api to tools/hpc3. The related link to the archived platform-workers page was replaced. README.md was rewritten for the tree that remains, which moved the two quoted lines from 135-136 to 81-82 unchanged; footnote 1 is re-read verbatim there and the blob repinned. The Rust-guards bullet and the 'Python + Rust checks' phrase were dropped: monorepo_guards carries no Rust rule module, and no crate remains."
  - "2026-12-04, MCPs board task e990a28b: README.md repinned after API's second wave removed four service rows, their make targets and the client and library lines above the quoted lines, which moved them from 156-157 to 135-136 unchanged; footnote 1 is re-read verbatim at the new lines. The strict-mypy and coverage sweep was re-run the same day over every pyproject.toml at depth 2 under libs/ and services/: 12 of 12 on each, the eleven retired libraries and services being the difference, and the per-package coverage example now names covenant-radar-api in place of the archived transcript-api."
  - "2026-12-03, MCPs board task 6eca3783: README.md repinned after the game bots' archive removed the TankpitBot and RustedWarfareBot client rows above the quoted lines, which moved them from 158-159 to 156-157 unchanged; footnote 1 is re-read verbatim at the new lines."
  - "2026-11-01, MCPs board task a9566810: README.md repinned again after data-bank-api's archive removed its table row and its make up-databank line above the quoted lines, which moved them to 158-159 unchanged and re-read verbatim there. The strict-mypy and coverage counts were re-swept the same day over every pyproject.toml at depth 2 under libs/ and services/, 23 of 23 on each, and the per-package coverage example now names transcript-api in place of the archived data-bank-api."
  - "2026-11-01: README.md repinned after the archive of thirteen packages (MCPs board task a276f973) removed table rows above the quoted lines, which moved them from 171-172 to 162-163 unchanged; footnote 1 is re-read verbatim at the new lines. The page's package counts are as of fact_checked and were not re-counted by this edit."
  - "repinned 2026-09-11 after checking the one thing that could have staled this page: whether any RULE disappeared. None did. The orchestrator's rule references went 42 to 44 and the set difference of its registered rule names between the pinned tree and HEAD is empty in the removed direction -- the tree's +4264/-260 is new rules arriving (research-registration, replicated-gain, shim, workflow-job-timeout among them) plus their tests. The three deleted definitions are private helpers (_package_of, _imported_symbols and one __init__), none of which this page cites."
  - "A TREE PIN IS A BLUNT INSTRUMENT and this repin does not pretend otherwise: it certifies that no rule was withdrawn, not that every sentence here still describes how a rule is implemented. A claim about a specific rule's internals should be re-read against that rule's own module before it is relied on."
  - "2026-10-06: the libs/monorepo_guards tree pin is removed, not repinned. git-blob-hash-pin now refuses a pin on a directory (board task a6b2c4c9), because a tree hash moves with every commit beneath it and names no file; the directory stays in source_paths, where source-path-exists checks it resolves. The page's claims were not re-verified by this edit, and fact_checked is unchanged."
fact_checked: "2026-08-14"
confidence: high
hubs: [infrastructure]
---

# Monorepo Discipline

The api monorepo enforces three cross-cutting rules on every service and library: **strict mypy (zero `Any`)**, **100% test coverage (statements + branches)**, and **`monorepo_guards` static analysis** (20+ Python checks). Any service or lib that violates the rules fails `make check` and cannot merge.[^1]

## Strict mypy — zero `Any`

Every `pyproject.toml` in `libs/` runs mypy in strict mode — verified across both of them[^2]. Explicit `Any` — as annotation, cast target, or return type — is a lint failure[^2]. Third-party libraries without type stubs get typed wrappers in the appropriate `platform_*` lib; the service consumes the wrapper, not the untyped import.

This makes function signatures the ground truth: reading a service's `main.py` and `api/*.py` tells you the request/response shape without running the code. It also makes refactors safe — mypy catches every consumer at edit time[^1].

## 100% coverage — statements + branches

Coverage runs statement-level AND branch-level — `branch = true` and `fail_under = 100` in both libraries[^3]. A partially-covered `if x is None` branch fails even when the statement lines are hit. This forces test authors to think through the negative and edge paths, not just the happy path.

Coverage is per-package[^3]. `tools/hpc3` covers its own code; it doesn't count coverage of `libs/platform_core` (which has its own 100%). Tests that reach into another package to hit its lines are a smell — mock the shared lib's public interface (via DI hooks, not `unittest.mock`) and test the wrapper's behavior locally.

## `monorepo_guards` — the static analysis rule engine

Lives in [`libs/monorepo_guards/`](../../libs/monorepo_guards/). Config in [`monorepo-guards.toml`](../../monorepo-guards.toml). 20+ rules that fire from every service's `make lint`[^4]. Categories:

- **Anti-patterns** — banned imports, banned function calls, banned dependency shapes
- **Contract enforcement** — required helpers, required error handlers, required lifecycle wiring

Adding a new rule is a small PR in `libs/monorepo_guards/`[^4]. Any service or lib that starts violating the new rule after the merge fails `make lint` — which is the point.

## Why the three together

Any one of these alone leaves gaps[^1]. Together:
- **mypy** catches type-shape drift at edit time (before the tests run).
- **coverage** catches logic paths that no test exercises (before the drift ships).
- **guards** catch anti-patterns that pass typecheck AND tests but produce production incidents (bare error capture, missing lifecycle, forked helpers).

Each layer catches drift the others miss[^5]. Removing any one opens a class of incident that historically produced a real fire.

## Practical implications

- **Never `Any`** — not as a shortcut, not as "I'll type it later." Use `TypedDict`, `Protocol`, or a typed wrapper.
- **Never `# type: ignore`** without a comment naming the specific mypy bug or third-party gap it works around.
- **Never `pragma: no cover`** except at genuine unreachable boundaries (e.g. `if __name__ == "__main__":` in a library).
- **Never `# noqa`** to silence a monorepo_guard — fix the underlying pattern.

If your change makes any of the three rules seem too restrictive, that's usually a signal the change is fighting the architecture, not that the rule needs an exception[^5].

## Runtime check deadlines and shared source pins

API’s `check-budget` arms the shared MCPs deadline before running the required make target through the shared child reaper. A deadline that fires fails with exit 3 after settling process cleanup; early completion retains the child outcome through the existing budget verdict. Cleanup remains part of the measured wall time. The real-process cases exercise a detached child that ignores TERM and the outcomes of checks ending before the deadline.[^runtime-deadline]

The shared files are byte-for-byte lifts. Each `lift-lock.json` entry records its own upstream commit and content digest. Use `lift-refresh <mcps> <revision> [PATH...]` to advance selected local paths; omitting paths advances every entry. Selection preserves every unselected file’s bytes, digest and revision, and every selected source is read before any file is written. Unknown selected paths are refused. This lets the deadline implementation advance without silently changing the optional mutation implementation.[^selective-lifts]

For a Linux fleet job, the outer native unit also starts its budget before installation, workspace preparation and the recipe. Its stopping callback reads the service manager's monotonic active timestamps into a separate receipt, and records a timeout before process cleanup. A timed-out unit first records the instant its stop began, before its notice, and reads nothing of its transcript, because the whole callback runs inside the unit's stop grace, which a loaded node can spend first (MCPs board task 61dd2bd4). The collector's tail read then prints the stores and phases the build spent, read from the transcript's own store and phase lines up to that instant (MCPs board task ea0b4bdf). Without those lines, a stopped run recorded no phase, because its summary line is printed only after the recipe returns. Before the unit's cgroup is torn down, the stopping callback also writes the cgroup's pressure stalls to a separate file through the shared `slice_load` renderer, and the tail read appends those stalls together with any BuildKit step lines from `prebuild.log` (MCPs board task 92ddf3a9). The collector appends that receipt after recipe output; the last native frame supersedes the shorter inner make verdict. An explicit missing receipt cannot fall back to that inner verdict. Timeout overrides a premature success. A successful recipe without a native receipt or with a failed native ending becomes a machinery failure; an existing recipe failure remains failed. The duration and threshold use the existing shared maketools budget functions rather than a second rounding rule. This source contract requires the matching MCPs helper to be installed before the API runner is rolled; its source alone is not evidence of delivery or of every lane finishing within five minutes.[^native-lane]

[^1]: [README.md](../../README.md) `:81-82` — verbatim: "**Type Safety**: mypy strict mode, zero `Any` types, zero `cast`, zero `type: ignore`" and "**Test Coverage**: 100% statement + branch coverage enforced". **Quote corrected 2026-08-05:** this footnote previously read "Type Safety: mypy strict mode, zero `Any` types. 100% Test Coverage: Statements and branches" and cited a "§ Services table" it does not come from. Neither half matched the file — the Type Safety line has since been extended with `zero cast, zero type: ignore`, and the coverage line was reworded, so the string "100% Test Coverage" appears nowhere in README.md. Re-read from the file rather than repinned.
[^2]: Verified 2026-07-31 by sweeping every `pyproject.toml` at depth ≤ 2 under `libs/` and `services/`: 36 of 36 declared `strict = true`. Re-swept 2026-11-01 after the day's archives took thirteen packages out: 23 of 23 declare it. Re-swept 2026-12-04 after API's second wave took eleven more out of `libs/` and `services/`: 12 of 12. Re-swept 2026-12-08 after the ML archive emptied `services/` and left two libraries in `libs/`: 2 of 2. `libs/platform_core/pyproject.toml:34,39-42` is representative — `strict = true` plus `disallow_any_unimported`, `disallow_any_expr`, `disallow_any_decorated`, and `disallow_any_explicit` all `true`, which is what makes an explicit `Any` a failure rather than a warning.
[^3]: Same sweep, 2026-07-31; re-checked 2026-08-14 after the trailing-slash under-pin was found — this page's `libs/monorepo_guards/` entry had been pinned to that package's `.gitignore` rather than to its tree, so nothing under it was watched. The only change since is `ExceptionsRule._log_call_any` in `exceptions_rules.py`, which added `write_line` to the set of calls that count as surfacing a failure in an `except` body (the sanctioned output channel of the stdlib-only clients). This page states the three rules' intent and asserts nothing about that regex, so no claim moved. 36 of 36 `pyproject.toml` files declared both `branch = true` and `fail_under = 100`, with no exceptions, and the 2026-11-01 re-sweep found 23 of 23, the 2026-12-04 one 12 of 12, and the 2026-12-08 one 2 of 2. `libs/platform_core/pyproject.toml:78,83` is representative. Per-package scoping follows from each package carrying its own `[tool.coverage]` block rather than a repo-level one.
[^4]: `libs/monorepo_guards/src/monorepo_guards/` — 30 modules defining 33 `*Rule` classes across 31 distinct rule names (counted 2026-07-31), so "20+ rules" holds with margin. Config at `monorepo-guards.toml` in the repo root.
[^5]: [synthesis] over the three verified layers — `pyproject.toml` at depth ≤ 2 under `libs/` (2 of 2 declaring `strict = true`, and 2 of 2 declaring both `branch = true` and `fail_under = 100`, as of 2026-12-08, `services/` being gone), plus `libs/monorepo_guards/src/monorepo_guards/` (30 modules, 33 `*Rule` classes, 31 distinct rule names). Those measurements are [^2], [^3] and [^4]; this footnote adds no source of its own. **Documented negative:** the assertion that removing a layer "historically produced a real fire" is an editorial judgement — no incident record exists for it in this repo, and none is cited.

[^runtime-deadline]: `tools/maketools/src/maketools/budget_run.py` § run_check_budget; `tools/maketools/tests/test_budget_deadline_real.py` § test_deadline_receipt_fails_and_stops_a_detached_term_ignoring_descendant and § test_real_checks_ending_before_deadline_keep_their_make_outcome.
[^selective-lifts]: `tools/maketools/src/maketools/lift.py` § LiftEntry and § refresh_lifts; `tools/maketools/tests/test_lift_selection.py` § test_selected_refresh_preserves_unselected_bytes_hash_and_revision, § test_unknown_selection_refuses_before_reading_upstream_or_writing and § test_an_absent_selected_source_does_not_partially_write_earlier_files.
[^native-lane]: `tools/fleet/src/fleet/core/lane_budget.py` § stopping_script, tail_line and read_lane_budget; `tools/fleet/src/fleet/core/run_summary.py` § the module docstring, sh_stop_phases_lines and read_run_summary; `tools/fleet/src/fleet/core/run_registry.py` § stopping_script; `tools/fleet/src/fleet/core/linux_unit_end.py` § unit_end_script; `tools/fleet/src/fleet/core/check_figures.py` § read_budget_reading; `tools/fleet/tests/test_lane_budget.py` § test_required_preparation_and_rehearsal_time_cannot_disappear and test_native_finalization_cannot_keep_a_premature_success; `tools/fleet/tests/test_lane_budget_native.py` § test_native_manager_retains_whole_elapsed_and_timeout_before_cleanup.
