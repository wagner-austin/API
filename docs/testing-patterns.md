# Testing Patterns

How the packages here reach 100% coverage without mocks. The examples are
illustrative; `tools/hpc3/src/hpc3/cli/_test_hooks.py` is a live module built
this way. The services and libraries these examples were first written
against (`platform_workers`, `covenant_persistence`) were archived on
2026-12-08 at the tag `archive/2026-12-08-ml-research`.

## Core principles

1. **No mocks** - No `unittest.mock`, `MagicMock`, `@patch`, or `monkeypatch.setattr`
2. **No coverage exclusions** - No `# pragma: no cover` or `exclude_lines` config
3. **Real code paths** - Tests execute actual production code
4. **Dependency injection** - Use test hooks for external dependencies

The only acceptable `monkeypatch` usage is `setenv`/`delenv` for environment variables.

## Test hooks pattern

### Problem: testing `if __name__ == "__main__"`

The standard `if __name__ == "__main__": main()` guard cannot be tested by
calling `main()`: coverage never sees the guard line run.

`runpy.run_module("module", run_name="__main__")` runs it, but it
**re-executes the module fresh**, so any module-level state the test set is
lost:

```python
# This DOES NOT work:
import entry
entry._test_runner = fake_runner  # set on the imported module

runpy.run_module("entry", run_name="__main__")
# ^ fresh execution creates a NEW _test_runner = None and ignores the fake
```

### Solution: a separate test hooks module

Put the hooks in a **separate module** that the entry point **imports**. When
`runpy` re-executes the entry point, the import finds the hooks module already
in `sys.modules`, holding the test's values:

```
cli/
├── __init__.py
├── _test_hooks.py    # the injection seam
└── entry.py          # imports _test_hooks
```

**`_test_hooks.py`**:
```python
"""Test hooks for the entry point."""

from __future__ import annotations

from typing import Protocol


class RunnerProtocol(Protocol):
    def __call__(self, argv: list[str]) -> int: ...


def _real_runner(argv: list[str]) -> int:
    ...  # the production implementation


# Production uses the real runner; tests assign a fake before running __main__.
runner: RunnerProtocol = _real_runner
```

**`entry.py`**:
```python
import sys

from . import _test_hooks


def main() -> int:
    return _test_hooks.runner(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
```

**Test**:
```python
def test_main_guard_executes_main() -> None:
    import runpy
    import sys

    received: list[list[str]] = []

    def _recording_runner(argv: list[str]) -> int:
        received.append(argv)
        return 0

    _test_hooks.runner = _recording_runner
    module_name = "my_package.cli.entry"
    saved_module = sys.modules.pop(module_name, None)

    with pytest.raises(SystemExit) as exited:
        runpy.run_module(module_name, run_name="__main__", alter_sys=False)

    if saved_module is not None:
        sys.modules[module_name] = saved_module
    _test_hooks.runner = _real_runner
    assert exited.value.code == 0
    assert len(received) == 1
```

### Why this works

1. The test sets `_test_hooks.runner = fake`
2. `runpy.run_module` re-executes `entry.py` fresh
3. The fresh execution does `from . import _test_hooks`
4. Python finds `_test_hooks` already in `sys.modules` (from step 1)
5. The fresh execution sees the fake runner
6. The guard line executes and calls `main()`, which uses the fake

## Factory hooks for code that reaches the world

Code that opens a connection or makes a request takes the act through a hook
holding the real implementation, typed by a Protocol, so a test swaps in a
fake with no conditional in the code under test. hpc3's CLI does this for the
POST it makes to the board:

```python
from platform_core.mcp_client import McpPostProtocol, urllib_mcp_post

#: Production posts with urllib; a test assigns a fake that answers in-process.
mcp_post: McpPostProtocol = urllib_mcp_post
```

## Every fake has a real twin

A fake stands in for the world only beside a test that runs the real
implementation, and at least one such test makes it fail the way the world
fails it: a timeout, a nonzero exit, a refused connection. A seam whose real
side no test runs is a seam whose real side is unverified.

## Error type handling

When catching a dynamically loaded exception type, assign it to a typed
variable so mypy sees a concrete type rather than `Any`:

```python
psycopg = __import__("psycopg")
operational_error: type[Exception] = psycopg.OperationalError
```

## Summary

| Pattern | Use case |
|---------|----------|
| Separate `_test_hooks` module | Testing the `if __name__ == "__main__"` guard |
| Factory hooks typed by a Protocol | Code that opens connections or makes requests |
| A real twin per fake | Proving the real side of every seam |
| `type[Exception]` annotations | Catching dynamically loaded exception types |
| `monkeypatch.setenv` | Environment variables (the only acceptable monkeypatch) |
