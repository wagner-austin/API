"""Read the native unit's complete lane against the shared required-check budget.

The service manager's active timestamps cover preparation and the recipe.
ExecStop records them before cleanup; the collector reads the separate file
after the unit settles. Recipe output cannot replace that final record.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from datetime import timedelta
from typing import Final

from corvis_stdlib.check_budget import BUDGET_SECONDS, charged_seconds
from corvis_stdlib.span_bounds import NETBOOT_BOUND_SECONDS
from maketools.check_deadline import deadline_line

from fleet.contracts.source import InstallStep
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

#: Install phase marking an explicitly requested netboot lane (MCPs board task 9accc673).
NETBOOT_LANE_PHASE: Final = "netboot-lane"

#: Allowed native lane budgets: the 300 s routine budget, or 1800 s for the explicit netboot lane.
ALLOWED_LANE_BOUNDS: Final[frozenset[int]] = frozenset({BUDGET_SECONDS, NETBOOT_BOUND_SECONDS})


def lane_budget_seconds(install: Sequence[InstallStep]) -> int:
    """Return the native unit budget for a recipe's install phases.

    Routine checks are strictly bounded by :data:`BUDGET_SECONDS` (300 s).
    Only an explicitly requested netboot lane (declaring the ``netboot-lane``
    install phase) uses :data:`NETBOOT_BOUND_SECONDS` (1800 s).
    """
    if any(step["phase"] == NETBOOT_LANE_PHASE for step in install):
        return NETBOOT_BOUND_SECONDS
    return BUDGET_SECONDS


def require_lane_bound(budget_seconds: int) -> int:
    """Refuse any native lane budget outside :data:`ALLOWED_LANE_BOUNDS`."""
    if budget_seconds not in ALLOWED_LANE_BOUNDS:
        raise ValueError(
            f"native lane budget {budget_seconds} is not in allowed bounds "
            f"{sorted(ALLOWED_LANE_BOUNDS)}"
        )
    return budget_seconds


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


def stopping_script(
    *, target: str, unit: str, prologue: str, budget_seconds: int = BUDGET_SECONDS
) -> str:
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
    bound = require_lane_bound(budget_seconds)
    quoted_unit = shlex.quote(unit)
    receipt = shlex.quote(receipt_path(target))
    timeout = shlex.quote(timeout_path(target))
    stopped = shlex.quote(stopped_path(target))
    log = shlex.quote(names.log_path(target))
    notice = shlex.quote(
        deadline_line(unit)
        if bound == BUDGET_SECONDS
        else (
            f"CHECK STOPPED AT ITS BUDGET: {unit} was still running when its {bound}s "
            "budget was spent, so it fails and every process it started is being stopped."
        )
    )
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
        f"printf '%s %s\\n' \"$((ended - began))\" '{bound}' > {receipt}\n"
        f'if [ "$((ended - began))" -gt {bound * 1_000_000} ]; then\n'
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
    bound = require_lane_bound(int(match.group(2)))
    elapsed = timedelta(microseconds=int(match.group(1)))
    return elapsed > timedelta(seconds=bound), charged_seconds(elapsed), bound


__all__ = [
    "ALLOWED_LANE_BOUNDS",
    "LINE",
    "MARKER",
    "NETBOOT_LANE_PHASE",
    "lane_budget_seconds",
    "read_lane_budget",
    "receipt_path",
    "require_lane_bound",
    "stopped_path",
    "stopping_path",
    "stopping_script",
    "tail_line",
    "timeout_path",
]
