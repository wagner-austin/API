"""The host-target deadline case accepts exactly make's measured reports (MCPs board task d79eb023).

``test_host_target_run``'s deadline case reads a real make stopped by a real
``timeout``, so which report make prints is a race it cannot choose. These
cases decide its acceptance without the race: every measured whole report is
accepted, the list fleet job 3c2ca5f5 logged when the old exact case failed
is accepted as logged, and a sequence no run printed (a lone line from one
report, one report repeated or two run together, nothing at all) is refused.
"""

from __future__ import annotations

from typing import Final

import pytest

from tests._make_interrupted import MEASURED_REPORTS, make_interrupted

#: The commit the logged run staged.
LOGGED_HEAD: Final[str] = "67107f25193ec0fa356737631e88c66b748a3507"

#: What the deadline case read in fleet job 3c2ca5f5 (API 14016b76d, node
#: serendipity), copied from the assertion's left side in
#: serendipity:/home/corvis/fleet/stage/logs/tools-fleet-serendipity-1796259223.log.
LOGGED_3C2CA5F5: Final[tuple[str, ...]] = (
    "67107f25193ec0fa356737631e88c66b748a3507 started",
    "67107f25193ec0fa356737631e88c66b748a3507 make: *** wait: No child processes.  Stop.",
    "67107f25193ec0fa356737631e88c66b748a3507 make: *** Waiting for unfinished jobs....",
    "67107f25193ec0fa356737631e88c66b748a3507 make: *** wait: No child processes.  Stop.",
    "host target slow of games/desk at 67107f25193ec0fa356737631e88c66b748a3507 on lavender, "
    "run games-desk-lavender-1757000000: stopped at its deadline of 1 s (timeout exited 124); "
    "retire ended",
)

TERMINATED: Final[str] = "h make: *** [Makefile:10: slow] Terminated"
ECHILD: Final[tuple[str, ...]] = (
    "h make: *** wait: No child processes.  Stop.",
    "h make: *** Waiting for unfinished jobs....",
    "h make: *** wait: No child processes.  Stop.",
)


def test_the_two_measured_reports_are_the_whole_acceptance() -> None:
    assert make_interrupted("h") == frozenset({(TERMINATED,), ECHILD})
    assert len(MEASURED_REPORTS) == 2


def test_the_report_fleet_job_3c2ca5f5_logged_is_accepted_as_logged() -> None:
    assert LOGGED_3C2CA5F5[0] == f"{LOGGED_HEAD} started"
    assert LOGGED_3C2CA5F5[1:-1] in make_interrupted(LOGGED_HEAD)


@pytest.mark.parametrize(
    "unmeasured",
    [
        (),
        ("h make: *** Waiting for unfinished jobs....",),
        ("h make: *** wait: No child processes.  Stop.",),
        (TERMINATED, TERMINATED),
        (TERMINATED, TERMINATED, TERMINATED, *ECHILD),
        (TERMINATED, *ECHILD),
        (*ECHILD, TERMINATED),
        ECHILD[:2],
        ("h make: *** [Makefile:10: slow] Error 1",),
        ("h finished",),
    ],
)
def test_a_report_no_run_printed_is_refused(unmeasured: tuple[str, ...]) -> None:
    assert unmeasured not in make_interrupted("h")


def test_a_report_under_another_commit_is_refused() -> None:
    assert (TERMINATED,) not in make_interrupted("other")
