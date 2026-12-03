"""Execute the collector with real shell, jq, cache files and failure exits."""

from __future__ import annotations

import pathlib
import shlex
import subprocess

import pytest
from platform_core.json_utils import dump_json_str, load_json_str

from fleet.core.unit_memory import MemorySource, read_unit_memories
from fleet.core.unit_memory_journal import (
    journal_command,
    memory_read_script,
    separate_memory_response,
)
from tests._unit_memory import RUN_ID, UNIT, native_record


def _collect(
    root: pathlib.Path, *, state: str = "inactive", journal_exit: int = 0
) -> subprocess.CompletedProcess[str]:
    """Run production shell with only the system service endpoints substituted.

    Args:
        root: Real dispatch directory, including spaces and punctuation.
        state: Native unit state reported by systemctl.
        journal_exit: journalctl status, including a partial-output failure.
    Returns:
        Actual shell process result; jq and every filesystem operation are real.
    """
    script = (
        "set -eu\n"
        f"systemctl() {{ printf '%s\\n' {shlex.quote(state)}; }}\n"
        "journalctl() {\n"
        f"  printf '%s\\n' \"$@\" > {shlex.quote(str(root / 'matches'))}\n"
        f"  cat {shlex.quote(str(root / 'journal'))}\n"
        f"  return {journal_exit}\n"
        "}\n"
        "printf 'recipe output\\n'\n" + memory_read_script(run_id=RUN_ID, target=str(root))
    )
    return subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=False, timeout=10
    )


def test_real_collection_retains_exact_original_units_and_reuses_the_saved_read(
    tmp_path: pathlib.Path,
) -> None:
    root = tmp_path / "dispatch ' quoted"
    root.mkdir()
    record = native_record(peak=9 * 1024**3, swap=None)
    (root / "journal").write_text(dump_json_str(record) + "\n", encoding="utf-8")
    first = _collect(root)
    assert first.returncode == 0, first.stderr
    tail, raw = separate_memory_response(first.stdout)
    assert tail == "recipe output\n"
    assert raw is not None and load_json_str(raw) == [record]
    assert read_unit_memories(raw, run_id=RUN_ID, source=MemorySource.CGROUP)[0].unit == UNIT
    saved = (root / "unit-memory-journal.json").read_bytes()
    transcript = (root / "result.txt.log").read_bytes()
    assert transcript == ("\nFLEET_MEMORY_JOURNAL " + saved.decode()).encode()
    assert (root / "matches").read_text().splitlines() == [
        "--quiet",
        "--no-pager",
        "--all",
        "--output=json",
        "SYSLOG_IDENTIFIER=fleet-unit-memory",
        f"_SYSTEMD_UNIT=fleet-{RUN_ID}.service",
        "+",
        "SYSLOG_IDENTIFIER=fleet-unit-memory",
        f"_SYSTEMD_UNIT={UNIT}",
    ]
    (root / "journal").unlink()
    second = _collect(root, journal_exit=17)
    assert second.returncode == 0, second.stderr
    assert second.stdout == first.stdout
    assert (root / "result.txt.log").read_bytes() == transcript
    assert (root / "unit-memory-journal.json").read_bytes() == saved


@pytest.mark.parametrize("state", ["active", "deactivating", "activating"])
def test_stop_hooks_finish_before_any_journal_snapshot(tmp_path: pathlib.Path, state: str) -> None:
    result = _collect(tmp_path, state=state)
    assert result.returncode == 0, result.stderr
    assert separate_memory_response(result.stdout) == ("recipe output\n", None)
    assert list(tmp_path.iterdir()) == []


def test_failed_unit_without_retained_measurement_is_explicitly_empty(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "journal").write_text("", encoding="utf-8")
    result = _collect(tmp_path, state="failed")
    assert result.returncode == 0, result.stderr
    assert separate_memory_response(result.stdout) == ("recipe output\n", "[]")
    assert (tmp_path / "unit-memory-journal.json").read_text() == "[]\n"


def test_partial_native_read_failure_does_not_publish_a_cache(tmp_path: pathlib.Path) -> None:
    (tmp_path / "journal").write_text(dump_json_str(native_record(peak=8, swap=0)))
    result = _collect(tmp_path, journal_exit=17)
    assert result.returncode == 17
    assert result.stdout == "recipe output\n"
    assert (tmp_path / "unit-memory-journal.json").exists() is False
    assert (tmp_path / "result.txt.log").exists() is False


def test_failed_transcript_append_cannot_publish_an_unrecorded_cache(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "journal").write_text(dump_json_str(native_record(peak=8, swap=0)))
    (tmp_path / "result.txt.log").mkdir()
    result = _collect(tmp_path)
    assert result.returncode == 1
    assert (tmp_path / "unit-memory-journal.json").exists() is False
    (tmp_path / "result.txt.log").rmdir()
    retried = _collect(tmp_path)
    assert retried.returncode == 0, retried.stderr
    assert (tmp_path / "unit-memory-journal.json").is_file() is True


def test_historical_query_names_both_original_units_and_only_the_system_manager() -> None:
    assert shlex.split(journal_command(RUN_ID, MemorySource.JOURNAL)) == [
        "journalctl",
        "--quiet",
        "--no-pager",
        "--all",
        "--output=json",
        "_PID=1",
        "_UID=0",
        "MESSAGE_ID=ae8f7b866b0347b9af31fe1c80b127c0",
        f"UNIT=fleet-{RUN_ID}.service",
        "+",
        "_PID=1",
        "_UID=0",
        "MESSAGE_ID=ae8f7b866b0347b9af31fe1c80b127c0",
        f"UNIT={UNIT}",
    ]
