"""Read the native unit's complete lane against the shared required-check budget.

The service manager's active timestamps cover preparation and the recipe.
ExecStop records them before cleanup; the collector reads the separate file
after the unit settles. Recipe output cannot replace that final record.
"""

from __future__ import annotations

import re
import shlex
from datetime import timedelta
from typing import Final

from corvis_stdlib.check_budget import BUDGET_SECONDS, charged_seconds, exceeds_budget
from maketools.check_deadline import deadline_line

from fleet.core import names
from fleet.core.build_steps import sh_stop_prebuild_steps_lines
from fleet.core.linux_isolated_build import EXEC_LANE_CGROUP, EXEC_USER
from fleet.core.run_summary import sh_stop_phases_lines
from fleet.core.slice_load import (
    CHECK_CGROUP,
    pressure_state_path,
    pressure_stopped_path,
    sh_stop_pressure_lines,
)

#: The collector's final frame, separate from the recipe's inner verdict.
MARKER: Final = "FLEET_LANE_BUDGET"
#: A collector frame, whose last occurrence supersedes recipe output.
LINE: Final = re.compile(rf"^{MARKER}: (.*)$", re.MULTILINE)


def receipt_path(target: str) -> str:
    """Name the native clock record beside the build's transcript."""
    return f"{target}/lane-budget.txt"


def stopping_path(target: str) -> str:
    """Name the callback run as the unit first enters its stopping state."""
    return f"{target}/unit-stopping.sh"


def timeout_path(target: str) -> str:
    """Name the native timeout receipt, retained through cleanup."""
    return f"{target}/lane-timeout.txt"


def stopped_path(target: str) -> str:
    """Name the record of the instant a stop at the budget began."""
    return f"{target}/lane-stopped.txt"


def stopping_script(*, target: str, unit: str, prologue: str) -> str:
    """Capture native elapsed microseconds and print a timeout before killing work.

    A unit stopped at its deadline first records the instant its stop
    began (:func:`stopped_path`), and reads nothing of its transcript: the
    whole callback runs inside the unit's stop grace
    (``TimeoutStopSec``, :data:`maketools.process_tree_stop.STOP_GRACE_SECONDS`),
    which a loaded node can spend before a transcript is read, as fleet job
    0bd525e6's was on pendragon (MCPs board task 61dd2bd4). The tail read
    prints the phases and stores it spent from that instant
    (:func:`tail_line`), after the unit is gone.
    """
    quoted_unit = shlex.quote(unit)
    receipt = shlex.quote(receipt_path(target))
    timeout = shlex.quote(timeout_path(target))
    stopped = shlex.quote(stopped_path(target))
    log = shlex.quote(names.log_path(target))
    notice = shlex.quote(deadline_line(unit))
    stop_pressure = "\n".join(
        f"  {line}"
        for line in sh_stop_pressure_lines(
            state_file=pressure_state_path(target),
            output=pressure_stopped_path(target),
            cgroups=(CHECK_CGROUP, EXEC_LANE_CGROUP),
        )
    )
    return (
        f"{prologue}"
        'stopped_at="$(date -u +%s)"\n'
        'if [ "${SERVICE_RESULT:-}" = timeout ]; then\n'
        f"  printf '%s\\n' \"$stopped_at\" > {stopped}\n"
        f"  printf '%s\\n' {notice} >> {log}\n"
        f"  printf '%s\\n' timeout > {timeout}\n"
        f"{stop_pressure}\n"
        "fi\n"
        f'began="$(systemctl show {quoted_unit} -p ActiveEnterTimestampMonotonic --value)"\n'
        f'ended="$(systemctl show {quoted_unit} -p ActiveExitTimestampMonotonic --value)"\n'
        'case "$began:$ended" in *[!0-9:]*|:*|*:) exit 2;; esac\n'
        '[ "$began" -gt 0 ] && [ "$ended" -ge "$began" ]\n'
        f"printf '%s %s\\n' \"$((ended - began))\" '{BUDGET_SECONDS}' > {receipt}\n"
        f'if [ "$((ended - began))" -gt {BUDGET_SECONDS * 1_000_000} ]; then\n'
        f"  printf '%s\\n' over-budget > {timeout}\n"
        "fi\n"
    )


def tail_line(target: str) -> str:
    """Append the collector's native clock record after the recipe's transcript.

    A unit stopped at its budget also gets the phases and stores its build
    spent up to the instant its stop began, read off the whole transcript
    here, where no stop grace bounds the read
    (:func:`fleet.core.run_summary.sh_stop_phases_lines`, MCPs board tasks
    ea0b4bdf and 61dd2bd4); they are the read's last lines.
    """
    receipt = shlex.quote(receipt_path(target))
    stopped = shlex.quote(stopped_path(target))
    stopped_pressure = shlex.quote(pressure_stopped_path(target))
    read_stop = "; ".join(
        [
            *sh_stop_phases_lines(log=names.log_path(target), stopped="stopped_at"),
            f"if [ -f {stopped_pressure} ]; then cat {stopped_pressure}; fi",
            *sh_stop_prebuild_steps_lines(target=target, exec_user=EXEC_USER),
        ]
    )
    return (
        f"if [ -f {receipt} ]; then "
        f'lane="$(cat {receipt})"; else lane=unavailable; fi; '
        f"printf '{MARKER}: %s\\n' \"$lane\"; "
        f'if [ -f {stopped} ]; then stopped_at="$(cat {stopped})"; {read_stop}; fi'
    )


def read_lane_budget(tail: str) -> tuple[bool, int, int] | None:
    """Return exceeded, rounded seconds and bound from the last native clock record."""
    matches = list(LINE.finditer(tail))
    if not matches:
        return None
    value: str = matches[-1].group(1)
    if value == "unavailable":
        return None
    match = re.fullmatch(r"([0-9]+) ([0-9]+)", value)
    if match is None:
        raise ValueError(f"native lane budget receipt is malformed: {value!r}")
    bound = int(match.group(2))
    if bound != BUDGET_SECONDS:
        raise ValueError(f"native lane budget {bound} differs from required {BUDGET_SECONDS}")
    elapsed = timedelta(microseconds=int(match.group(1)))
    return exceeds_budget(elapsed), charged_seconds(elapsed), bound


__all__ = [
    "LINE",
    "MARKER",
    "read_lane_budget",
    "receipt_path",
    "stopped_path",
    "stopping_path",
    "stopping_script",
    "tail_line",
    "timeout_path",
]
