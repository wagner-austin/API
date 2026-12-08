# platform-core

The primitives API's tools share: structured errors, JSON and TOML narrowing,
logging, configuration from the environment, the cluster documents a submitter
and its payloads both read, run comparability and determinism records, and the
MCP and board clients the wake bridges use.

Every service, and every ML library that leaned on this package, left API in
three archives: on 2026-11-01, with API's second wave on 2026-12-04 (tag
`archive/2026-12-02-api-second-wave`), and with the ML research on 2026-12-08
(tag `archive/2026-12-08-ml-research`). The modules that existed only for
them, among them the FastAPI handlers, health checks, security dependency,
validators, job and metrics events, the statistical power helpers and the
Model-Trainer and covenant-radar settings, left with them and are read at
those tags.

Import from the module that defines a name; the package root re-exports
nothing (see `platform_core/__init__.py` for the measured reason).

## Modules

### Errors

| Module | Holds |
|--------|-------|
| `platform_core.errors` | `AppError`, which carries a code and a message, and the re-exported vocabulary |
| `platform_core.error_codes` | `ErrorCodeBase`, the `StrEnum` every family extends, and the platform's own `ErrorCode` |
| `platform_core.error_codes_tooling` | One enum per tool: `Hpc3ErrorCode`, `CiWakeErrorCode`, `MaketoolsErrorCode` and the rest |
| `platform_core.error_codes_fleet` | `FleetErrorCode`, what the fleet dispatcher refuses |
| `platform_core.cli_boundary` | The one place a command-line refusal becomes a message instead of a traceback |

```python
from platform_core.errors import AppError, ErrorCode

raise AppError(ErrorCode.CONFIG_ERROR, "credentials file has no FLEET_TOKEN line")
```

### Values from text

| Module | Holds |
|--------|-------|
| `platform_core.json_utils` | `JSONValue`, `load_json_str` / `load_json_bytes` / `dump_json_str`, and the `require_*` narrowing helpers |
| `platform_core.toml_utils` | `loads_toml`, TOML read into the same `JSONValue` type |
| `platform_core.members` | Narrowing an untrusted word to a member of a `StrEnum` |
| `platform_core.env_file` | The one parser for `KEY=VALUE` credentials files |
| `platform_core.config` | Environment readers (`_optional_env_str` and the typed parsers) and their test hooks |

### Logging and reporting

| Module | Holds |
|--------|-------|
| `platform_core.logging` | `setup_logging`, `get_logger`, `LogLevel` and `LogFormat` |
| `platform_core.request_context` | The request id a log line carries |
| `platform_core.report_line` | One flushed line to a scheduled tool's report stream |
| `platform_core.load_report` | A measuring program posting its own reading on its board task |

### Cluster documents

The documents a cluster submitter and the payloads it runs both read and
write. They live here rather than in `tools/hpc3` so a payload's compute image
can speak them without carrying the submitter (ssh, `sbatch`, console scripts).
`hpc3` imports every one of them from here; there is no second definition.

| Module | Holds |
|--------|-------|
| `platform_core.cluster_layout` | Project names, `<project>.<name>` job names, and the `<root>/<project>` directories derived from them |
| `platform_core.stage_manifest` | `StagedFile` / `StageManifest`: which bytes a staging operation places, by digest |
| `platform_core.stage_provenance` | The required record of where staged bytes came from |
| `platform_core.sweep_member` | `SweepMember`, and `require_artifact_in_command`, which every run document's `artifact` is held to |
| `platform_core.exported_env_audit` | Whether a variable a launcher exports into a job is read by anything |

```python
from platform_core.sweep_member import decode_sweep_member, encode_sweep_member

member = decode_sweep_member(
    {"suffix": "s0", "command": "python x.py --out /r/s0.json", "artifact": "/r/s0.json"}
)
assert encode_sweep_member(member)["artifact"] == "/r/s0.json"
```

### Runs, comparability and determinism

| Module | Holds |
|--------|-------|
| `platform_core.run_record` | What an experiment emits, and what it takes to subtract two of them |
| `platform_core.comparability` | Whether two measured numbers may be subtracted |
| `platform_core.environment_record` | Which machine a run used and which library versions it resolved |
| `platform_core.determinism_record` | What determinism a run had |
| `platform_core.determinism_env` | The cuBLAS, cuBLASLt and BLAS-thread variables, which must be set before the library loads |
| `platform_core.determinism_cpu` | Pinning a CPU numeric stack and reporting what was pinned |
| `platform_core.host_execution` | Cases that execute on a real host, and the run that proves they did |
| `platform_core.event_journal` | Transactional hash-chain persistence |
| `platform_core.journal_cursor` | Following an append-only JSONL journal by byte offset |

### Clients and processes

| Module | Holds |
|--------|-------|
| `platform_core.mcp_client` / `mcp_exchange` | Calling one MCP tool over HTTP, with its deadline |
| `platform_core.mcp_testing` | Test doubles for the MCP transport |
| `platform_core.board` | Posting to the agent board as a service |
| `platform_core.session_label` | The acting session's board label, asked of the ledger |
| `platform_core.stack_endpoints` | Where the MCPs stack's services are reached from this machine |
| `platform_core.http_client` | The typed HTTP client protocol |
| `platform_core.process_input` | Bounded subprocess input without a caller-thread pipe write |
| `platform_core.cli_args` | Argument reading shared by the command-line entry points |
| `platform_core.entrypoint_audit` | Which modules in a command directory are commands |
| `platform_core.testing` | Shared test utilities |

## Development

```bash
make lint   # guard checks, ruff, mypy
make test   # pytest with coverage
make check  # lint + test
```

On a session host run `make check-fleet TASK=<task id>` instead; local checks
are refused there.

## Requirements

- Python 3.11+
- 100% statement and branch coverage enforced
