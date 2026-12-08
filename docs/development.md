# Development

This repository holds the fleet stack's tools, the HPC3 submitter and the two
libraries they share. Its services and ML research packages were archived:
the ML research on 2026-12-08 (tag `archive/2026-12-08-ml-research`, MCPs
board task 067cc19d), after earlier waves at `archive/api-packages-2026-11-01`
and `archive/2026-12-02-api-second-wave`. Read code from those tags; nothing
here runs it.

## Prerequisites

- Python 3.11+
- Poetry
- Docker and Docker Compose, only for `make infra`

## Project structure

```
API/
├── libs/
│   ├── platform_core/       # Errors, config, JSON, logging, run records
│   └── monorepo_guards/     # The guard rules every package's lint runs
├── tools/                   # fleet, hpc3, maketools, the wake bridges and their execution suites
├── clients/                 # README only since the second wave
├── scripts/                 # CI package selection and repository maintenance
├── wiki/                    # The API wiki
└── docs/                    # This directory and the research index
```

The directories whose children are packages are declared once, in
`scripts/make/project-roots.json`, which CI's package selection, MCPs'
pushed-tests and tools/fleet's registry coverage test all read.

## Running a package's checks

```bash
cd libs/platform_core
poetry install
make check
```

On a session host, where local `make check` and `make test` are refused, run
the package's check on the fleet instead:

```bash
make -C libs/platform_core check-fleet TASK=<board task id>
```

Every package with a `check:` target must be a project in
`tools/fleet/registry/`, which `tools/fleet/tests/test_registry_covers_packages.py`
enforces.

## Code standards

### Type safety

All code uses strict mypy with no `Any` types:

```toml
[tool.mypy]
strict = true
disallow_any_generics = true
disallow_subclassing_any = true
```

### Test coverage

100% test coverage is required:

```toml
[tool.coverage.report]
fail_under = 100
```

See [Testing Patterns](testing-patterns.md) for techniques to achieve 100%
coverage without mocks.

### Linting

Ruff handles linting and formatting:

```bash
poetry run ruff check .
poetry run ruff format .
```

## Adding a library or tool

1. Create the package under `libs/` or `tools/`:
   ```
   libs/new-lib/
   ├── src/new_lib/
   │   └── __init__.py
   ├── tests/
   ├── scripts/guard.py     # the canonical shim, byte for byte
   ├── pyproject.toml
   └── Makefile
   ```

2. Reference it from a consumer:
   ```toml
   [tool.poetry.dependencies]
   new-lib = { path = "../../libs/new-lib", develop = true }
   ```

3. Register it as a fleet project so its check can run on the fleet.

## Shared infrastructure

`docker-compose.yml` declares Redis, Kafka, PostgreSQL and a gateway, which
`make infra` starts and `make down`, `make status` and `make logs` manage. No
package in this tree uses them since the services were archived.

## Troubleshooting

### Tests failing with import errors

```bash
poetry install
poetry run pytest
```
