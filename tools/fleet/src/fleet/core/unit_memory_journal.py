"""Read memory from the native journal independently of a recipe's transcript."""

from __future__ import annotations

import shlex

from fleet.core import names
from fleet.core.unit_memory import JOURNAL_MARKER, RESOURCE_MESSAGE_ID, MemorySource


def journal_command(run_id: str, source: MemorySource) -> str:
    """Select only this run's two possible units and the explicit native producer.

    Args:
        run_id: Original queue run id.
        source: Capture helper or historical system manager resource records.
    Returns:
        One journalctl command, with each match shell-quoted separately.
    """
    base = names.task_name(run_id)
    common = (
        ["SYSLOG_IDENTIFIER=fleet-unit-memory"]
        if source is MemorySource.CGROUP
        else ["_PID=1", "_UID=0", f"MESSAGE_ID={RESOURCE_MESSAGE_ID}"]
    )
    key = "_SYSTEMD_UNIT" if source is MemorySource.CGROUP else "UNIT"
    matches = [*common, f"{key}={base}.service", "+",
               *common, f"{key}={base}-loopback.service"]
    return "journalctl --quiet --no-pager --all --output=json " + shlex.join(matches)


def memory_read_script(*, run_id: str, target: str) -> str:
    """Append one collector-owned frame after the transcript and retained metadata.

    Args:
        run_id: Original run whose result is being collected.
        target: Its still-retained dispatch directory.
    Returns:
        Shell text waiting for native stop hooks, retaining and printing an exact
        JSON journal array. A missing journal reading is an empty array, never zero.
        Every read/query/encoding failure propagates; no pipeline hides an exit.
    """
    unit = shlex.quote(f"{names.task_name(run_id)}.service")
    raw = shlex.quote(f"{target}/unit-memory-journal.jsonl")
    saved = shlex.quote(f"{target}/unit-memory-journal.json")
    log = shlex.quote(names.log_path(target))
    return (
        f"state=$(systemctl show {unit} --property=ActiveState --value)\n"
        'case "$state" in\n'
        "  inactive|failed) ;;\n"
        f"  *) printf '\\n{JOURNAL_MARKER}null\\n'; exit 0 ;;\n"
        "esac\n"
        f"if [ ! -f {saved} ]; then\n"
        f"  {journal_command(run_id, MemorySource.CGROUP)} > {raw}\n"
        f"  jq --compact-output --slurp . {raw} > {saved}.tmp\n"
        f"  record=$(cat {saved}.tmp)\n"
        f"  printf '\\n{JOURNAL_MARKER}%s\\n' \"$record\" >> {log}\n"
        f"  mv {saved}.tmp {saved}\n"
        "fi\n"
        f"record=$(cat {saved})\n"
        f"printf '\\n{JOURNAL_MARKER}%s\\n' \"$record\"\n"
    )


def separate_memory_response(output: str) -> tuple[str, str | None]:
    """Separate the final collector frame, ignoring lookalikes in recipe stdout.

    Args:
        output: Entire successful tail-read response.
    Returns:
        Transcript/metadata and native JSON array, or None while stop hooks run.
    Raises:
        ValueError: A successful collector did not write its required final frame.
    """
    tail, separator, last = output.rstrip("\n").rpartition("\n")
    if not separator or not last.startswith(JOURNAL_MARKER):
        raise ValueError("FLEET_MEMORY_INVALID: collector memory frame missing")
    raw = last[len(JOURNAL_MARKER) :]
    return tail, None if raw == "null" else raw


__all__ = ["journal_command", "memory_read_script", "separate_memory_response"]
