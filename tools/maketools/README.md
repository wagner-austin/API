# maketools

What the monorepo's Makefile recipes call instead of a shell.

```bash
make check            # lint + test, 100% statements and branches
make lint-makefiles   # every tracked Makefile against the grammar
```

## Why it exists

Until 2026-09-20 all 55 Makefiles here set `SHELL := powershell.exe` and
`make test` ran `scripts/run-tests.ps1`, so `make check` could run on a
Windows node and nowhere else. The fleet dispatcher (`tools/fleet`) could
not send a project to the one Linux node, and CI's `packages.yml` kept a
hand-maintained duplicate of every Makefile's steps because the Linux
runners could not call the Makefile. Board task `33bb86ce` carries the
measurement and the decision; MCPs did the same a day earlier (`b835753b`).

Every node now runs Linux, and every recipe runs under `/bin/sh -eu -c`
(`scripts/make/shell.mk`) as one plain command per line. Anything with
logic moves into this package and is called by path with the **system**
interpreter, `python3`, so nothing has to be installed first:

```make
test:
	$(PYTHON) ../../tools/maketools/scripts/run.py test
```

`scripts/run.py` puts `src` and `libs/platform_core/src` on the path by
the same route every `scripts/guard.py` takes to `monorepo_guards`; the
three `platform_core` modules used (`errors`, `error_codes_tooling`,
`json_utils`) are standard library all the way down.

## The grammar

A recipe line is one plain command. Allowed: the command and its arguments,
`@echo`, make's own `$(VAR)`, `make -C <dir>`, single or double quotes
around an argument. Banned, and refused by `lint-makefiles`, because each
is logic that belongs in a script a test can run:

| banned | because |
|---|---|
| `&&`, `\|\|`, `;` | a chain of commands in one line |
| `$$VAR`, `$$(...)`, backticks | shell variables and substitution |
| `[ test ]`, `if`, `for`, `while`, `case`, `until` | a condition or a loop |
| `>`, `<`, `\|` | a redirection or a pipe |
| `cd` | a directory change (`make -C` or a script) |
| `SHELL :=`, `.SHELLFLAGS`, `$(shell ...)` outside `shell.mk` | the shell chosen anywhere but `shell.mk`, or run while make parses |

Both arms of a conditional are checked, recipes and shell functions alike.

The launcher always starts a new process session and reaps descendants on
exit; the pre-run sweep handles wreckage left by an uncatchable launcher
kill (board task `11a47bc4` removed the Windows job-object, PowerShell/CIM
snapshot and signal arms).

## The commands

| command | what it does |
|---|---|
| `align --repo PATH --commit SHA [--drop SHA,SHA]` | move a main checkout (this one, or a peer such as a session host's `../corvis-stick`) to a commit its origin's default branch contains, read from `origin/HEAD`; the route `make align-commit [REPO=<path>]` takes because the hub's hook refuses hand-run git verbs that move a checkout with linked trees; a local commit the target carries (patch-equivalent, or every path's blob equal) is dropped and named, one it does not carry is refused unless `--drop` names it, and tracked dirt or an untracked path the target tracks refuses the move |
| `venv-check` | remove `.venv` when `poetry run mypy --version` cannot answer, so the `poetry sync` that follows builds a fresh one |
| `lock-check` | verify the package's committed `poetry.lock` without resolving anything: `poetry check --lock` against its own `pyproject.toml`, and `paths-lock.json` against its path dependencies' declarations; a stale lock is refused `MAKETOOLS_LOCK_STALE` (below) |
| `lock` | the one writer of both files: `poetry lock`, then `paths-lock.json` from the declarations it resolved against, then `lock-check` over what it wrote |
| `guard` | run `poetry run python -m scripts.guard` when the package has a shim; say "not applicable, 0 rules run" when it has none |
| `test [--no-sweep] [pytest args...]` | the shared launcher: a new Linux session and a descendant reap, the pre-run sweep, `--max-worker-restart=0`, a per-run `COVERAGE_FILE` under `runs/` with a cleanup scoped to that token, and one BLAS thread per worker |
| `reap-stale [--older-than-minutes N]` | the standalone sweep: candidates older than N minutes whose ancestry names this project, reaped only when the whole set is idle across a 5-second CPU sample |
| `lint-makefiles` | the grammar, the pass-banner rule, the budget rule, the poetry rules (`--no-cache` on every install and sync, no `poetry lock` in any recipe), and the read-only verification rule (no `ruff check --fix` or mutating `ruff format` on verification paths) over every tracked Makefile |
| `check-budget` | run this package's `_check-unbudgeted` and time it: print `CHECK BUDGET` with its seconds, or exit 3 with a `CHECK OVER BUDGET` block when it passed but took over 300 s (below) |
| `concurrent TARGET TARGET...` | `make TARGET` for each target as concurrent children of one package, each child's output captured to its own file and printed as one block headed by its verdict and seconds, in the order named; exits with the first failed target's code, naming every failure. Whether `make -j --output-sync` replaces it now that every node runs GNU Make 4.4.1 is board task `3bee27e8`. The targets must not depend on each other (below) |
| `lift-check`, `lift-refresh MCPS REVISION` | hold each file `lift-lock.json` names to its pinned bytes from MCPs; re-lift them all from an MCPs commit and re-pin (below) |
| `env [NAME=VALUE \| NAME?=VALUE \| NAME=]... [--draw NAME=LOW-HIGH]... [--then "cmd"] -- argv...` | run a command with variables set, defaulted, unset or drawn from a range, every assigned name substituted into the argv as `@NAME@`; `--then` runs a second command whatever the first's status and the first non-zero status of the two is the verdict |
| `fan-out TARGET PARENT...` | `make -C <child> TARGET` in every child directory of each parent that has a Makefile, running all of them and naming every failure |
| `compose-up DIR [--git-commit] [--build-progress X]`, `compose-down DIR...` | `docker compose` bring-up per service directory (with `GIT_COMMIT` from `git rev-parse HEAD` when asked) and the matching teardown |
| `hooks install\|check` | set or verify `core.hooksPath` |
| `require-tool NAME HINT` | refuse with the hint when a tool is not on PATH |
| `uv-venv-check`, `venv-exec NAME ARGS...`, `venv-embed CMD...` | the `uv` venv of a Rust-backed package, an executable from its `.venv/bin`, and a command that embeds Python against that venv |
| `native-wheel --crate DIR --package NAME` | install a crate's newest maturin wheel into the package venv |

## The five-minute budget on `make check`

The operator, 2026-10-04: "ideally make check should be like 5 min for
every repo" (MCPs board task `1b152218`). Every package's `check:` is the
`check-budget` call, then the banner, with the check's old prerequisites
moved to `_check-unbudgeted`; `lint-makefiles` refuses any other shape
(`src/maketools/makefile_budget_rule.py`), a fan-out excepted by the shape
of its recipe. A passing check past 300 s exits 3 naming its time and its
banner never prints; a failing check keeps its own code. Nothing raises
the budget: a slow package is made lighter, and its own board task names
its time meanwhile.

The rule is MCPs' `packages/maketools/src/maketools/check_budget.py`,
LIFTED byte for byte to `src/maketools/check_budget.py`, never forked.
This repository is public and its CI has no MCPs beside it, so it cannot
call MCPs' published maketools the way corvis-stick and chat do.
`lift-lock.json` pins the file to the MCPs commit it came from and the
sha256 of its LF bytes; `make lint` ends with `lift-check`, so an edit to
the copy fails by name, and `make lift-refresh REVISION=<sha>` (reading
the MCPs checkout beside this one) is the only way the copy and its pin
move.

A package whose lint is long can run it BESIDE its suite instead of before
it: `_check-unbudgeted` runs what every half needs first (`venv-check`,
`lock-check`, `poetry sync`), then `concurrent` with read-only targets that
need nothing from one another, for example ruff check/format-check, the guard,
mypy and the suite.
`make lint` and `make test` keep their own recipes. The first was a game
client archived on 2026-12-02 (board task `28e47ae3`): on sedona at `c20080a69` its tests took
371 s on four workers after about 154 s of lint, all of it charged.

## A check verifies the lock; only `lock` writes it

Every package's `lint` and `test` used to open with `poetry lock`, a full
resolution on every run (MCPs board task `972ea464`). On the GitHub runner
`libs/covenant_nn`'s two took 292 s and 99 s of a 454 s check whose suite
ran 26 s (API CI run 46048435508 at `773acfb75`), and its committed lock was
stale against `libs/cleargbm_rs`'s dev extras all along, repaired unseen by
every check. The recipes now run `lock-check` instead, and
`lint-makefiles` refuses a recipe that runs `poetry lock`
(`src/maketools/makefile_poetry_lock_rule.py`).

`poetry check --lock` alone would not do: poetry's `content-hash` digests
only the package's own `pyproject.toml`, so a path dependency gaining a
dependency leaves it at exit 0. `paths-lock.json` beside the lock records,
for every directory package the lock names, the sha256 of the declarations
a dependent's resolution reads (name, version, Python range, main
dependencies and extras), so a dev group, a tool's settings or a reordering
in `libs/platform_core` does not stale thirty locks.

Changing a package's dependencies, or a library's that others depend on
by path: run `python3 <relative path>/tools/maketools/scripts/run.py lock` in
each package whose `lock-check` then refuses, and commit its `poetry.lock`
and `paths-lock.json` with the change.

## Where the process table comes from

The reaper reads Linux `/proc`. Its parser accepts a proc root and a row
reader through dependency injection; tests exercise real process discovery,
termination, vanished processes and permission failures.
