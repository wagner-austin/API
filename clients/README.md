# clients/

Standalone applications, each a Poetry package with strict typing and 100% test
coverage. None is current: every client this directory held has been archived,
and a new one joins the root Makefile's `fan-out` as soon as it carries a
Makefile of its own.

## Archived clients

NavProbe, the reproducibility instrument for simulated navigation, and
OrderedKernels, the fixed-order GEMM kernel package, were archived on 2026-12-04
with API's second wave (MCPs board task e990a28b). They live on at the tag
`archive/2026-12-02-api-second-wave`. The HPC3 images that install the
`ordered_kernels` wheel build it from the commit their spec pins
(`tools/hpc3/specs/abl-image.json`, `abl-cu128-image.json`), which still holds it.

DiscordBot, the one client that consumed the monorepo's services, was archived on
2026-11-01 with the services it called, together with its guide to adding a service
client (`docs/adding-clients.md`). Both live on at the tag
`archive/api-packages-2026-11-01`.

TankpitBot and RustedWarfareBot, the game clients that reverse-engineered a
network protocol and instrumented an obfuscated game runtime, were archived on
2026-12-02 with their wikis and their HPC3 projects. They live on at the tag
`archive/2026-12-02-game-bots`.

## Design Principles

A client follows these conventions:

- **Strict typing**: No `Any`, `cast`, `type: ignore`, or `.pyi` stubs
- **100% test coverage**: Statement and branch coverage enforced

## Development

A client has a Makefile with standard targets:

```bash
make lint   # Run guard checks, ruff, mypy
make test   # Run pytest with coverage
make check  # Run both lint and test
```

## Requirements

- Python 3.11+
- Poetry for dependency management
