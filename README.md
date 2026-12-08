# API Platform

Typed Python monorepo holding the fleet stack's tools, the agent board's wake
bridges, the HPC3 submitter and the two libraries they share. Strict mypy (no
`Any`, no `cast`, no `type: ignore`) and 100% statement + branch test coverage.

## Start here

**Doing research, auditing an experiment, or reproducing a number?** Read
**[`docs/RESEARCH.md`](docs/RESEARCH.md)** first. It is the index of every body
of work on this machine that produces numbers someone compares, including the
two that live outside this repository, and says for each one what provenance
it carries and what it does not.

## Archived

API's ML research was archived on 2026-12-08 (MCPs board task 067cc19d) and
lives on at the tag `archive/2026-12-08-ml-research`: services/Model-Trainer
and services/covenant-radar-api, the libraries cleargbm, cleargbm_rs,
covenant_domain, covenant_ml, covenant_nn, covenant_persistence, platform_ml
and platform_workers, the tools code-corpus and code-style-eval, and their hpc3
workspaces and run records.

Thirteen packages nothing used were archived on 2026-11-01 and live on only at
the tag `archive/api-packages-2026-11-01`: Art-Trainer, handwriting-ai,
turkic-api, qr-api, music-wrapped-api, procart-api, data-bank-api, DiscordBot,
platform_discord, platform_music, platform_email, instrument_io and procart.

Thirteen more were archived on 2026-12-04 as API's second wave (MCPs board task
e990a28b) and live on at the tag `archive/2026-12-02-api-second-wave`: four
side-project services (GitHub stats, speech translation, opportunity
discovery, transcripts), the seven libraries only they used, and the two
remaining clients (the navigation reproducibility probe and the ordered GEMM
kernels).

## Libraries

| Library | Description |
|---------|-------------|
| [platform_core](libs/platform_core) | Errors, config, JSON validation, logging, run records and comparability, cluster layout |
| [monorepo_guards](libs/monorepo_guards) | The static-analysis rules every package's `make lint` runs |

## Tools

| Tool | Description |
|------|-------------|
| [fleet](tools/fleet) | Dispatch `make check` and measurement jobs to the machines on the tailnet, with a ledger, per-node budgets and an event feed |
| [hpc3](tools/hpc3) | Submit digest-verified jobs to UCI's HPC3 Slurm cluster without billing or losing them |
| [maketools](tools/maketools) | What every Makefile recipe here calls instead of a shell |
| [commit-scope](tools/commit-scope) | Refuse a commit carrying staged paths its author did not declare |
| [board-watch](tools/board-watch) | Subscribe a shell to the agent board's change feed |
| [hpc-wake](tools/hpc-wake) | The board's event pump: one scheduled tick runs every wake bridge |
| [ci-wake](tools/ci-wake), [fleet-wake](tools/fleet-wake), [fleet-health-wake](tools/fleet-health-wake), [lock-wake](tools/lock-wake) | Wake bridges announcing CI verdicts, fleet results, fleet health and fleet-lock transitions on the board |

`tools/fleet-execution`, `tools/fleet-execution-runners` and
`tools/maketools-execution` are the suites that run fleet and maketools code
against real processes.

## Checks

```bash
# One package, here
cd libs/platform_core && make check

# One package, on the fleet (required on a session host)
make -C libs/platform_core check-fleet TASK=<board task id>

# Every package, here
make lint
make test
```

`make infra` still starts `docker-compose.yml` (Redis, Kafka, PostgreSQL, a
gateway), with `make down`, `make status` and `make logs`; no package here
uses it since the services were archived.

See [docs/](docs/) for detailed documentation.

## Code Standards

- **Type Safety**: mypy strict mode, zero `Any` types, zero `cast`, zero `type: ignore`
- **Test Coverage**: 100% statement + branch coverage enforced
- **Linting**: Ruff formatting and linting
- **Architecture**: Protocol-based dependency injection, `_test_hooks.py` pattern

## Requirements

- Python 3.11+
- Poetry
- Make
- Docker + Docker Compose, only for `make infra`

## License

MIT
