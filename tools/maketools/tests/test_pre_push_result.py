"""Run API's real pre-push shell and inspect its shared success-receipt call.

The shared policy is tested in MCPs. This boundary fixture records the actual
status and nested indicator passed by API, including early exits, so a missing
trap cannot masquerade as a green integration (board task 14fb9894).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Final

import pytest
from platform_core.json_utils import dump_json_str

from maketools import _test_hooks

ROOT: Final = Path(__file__).resolve().parents[3]
TIP: Final = "a" * 40
ZERO: Final = "0" * 40
LAUNCHER: Final = """import json, os, sys
with open(os.environ["CALLS"], "a", encoding="utf-8") as log:
    log.write("|".join(sys.argv[1:]) + "\\n")
sys.exit(json.loads(os.environ["EXITS"]).get(sys.argv[1], 0))
"""


def hook_result(
    tmp_path: Path, exits: dict[str, int], mirror: bool
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    """Execute the whole hook with only its external commands replaced.

    Args:
        tmp_path: Scratch repository.
        exits: Exit statuses of shared commands.
        mirror: Whether the push targets the configured wiki mirror.

    Returns:
        Shell outcome and the shared command invocations it made.
    """
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "wiki-mirror.remote", "wiki"],
        check=True,
        capture_output=True,
    )
    hooks = tmp_path / ".githooks"
    hooks.mkdir()
    for name in ("pre-push", "python.sh"):
        (hooks / name).write_text(
            (ROOT / ".githooks" / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (hooks / "published_maketools.py").write_text(LAUNCHER, encoding="utf-8")
    wake = tmp_path / "wake"
    python = wake / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python.chmod(0o755)
    calls = tmp_path / "calls"
    result = subprocess.run(
        ["sh", str(hooks / "pre-push"), "wiki" if mirror else "origin", "file:///remote/API"],
        cwd=tmp_path,
        input=f"HEAD {TIP} refs/heads/main {ZERO}\n",
        env={
            **_test_hooks.environ(),
            "CALLS": str(calls),
            "EXITS": dump_json_str(exits),
            "CI_WAKE_HOME": str(wake),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return result, [line.split("|") for line in calls.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    ("exits", "mirror", "status", "nested"),
    [
        ({"push-staging": 3, "push-published": 3}, False, 0, ""),
        ({"push-staging": 3, "push-published": 3, "pushed-fleet-check": 1}, False, 1, ""),
        ({"push-staging": 3, "commit-tasks": 7}, False, 7, ""),
        ({"push-staging": 0}, False, 0, "1"),
        ({}, True, 0, "1"),
    ],
)
def test_real_hook_reports_outer_success_failure_and_nested_exits(
    tmp_path: Path, exits: dict[str, int], mirror: bool, status: int, nested: str
) -> None:
    result, calls = hook_result(tmp_path, exits, mirror)
    assert result.returncode == status, result.stderr
    assert calls[-1] == ["push-result", str(status), nested]
    assert sum(call[0] == "push-result" for call in calls) == 1
    checked = any(call[0] == "pushed-fleet-check" for call in calls)
    assert checked is (not mirror and "push-published" in exits)


def test_real_hook_refuses_when_recording_its_success_fails(tmp_path: Path) -> None:
    result, calls = hook_result(
        tmp_path, {"push-staging": 3, "push-published": 3, "push-result": 1}, False
    )
    assert result.returncode == 1, result.stderr
    assert calls[-1] == ["push-result", "0", ""]
    assert sum(call[0] == "push-result" for call in calls) == 1
