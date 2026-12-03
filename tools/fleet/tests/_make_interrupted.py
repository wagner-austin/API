"""What GNU make prints when timeout's TERM stops the host-target case's slow recipe.

MCPs board task d79eb023. ``timeout`` signals make and the recipe's
``sleep`` together, so make either reports its interrupted recipe or, when
its handler waits on a child its own reap already took, prints its ECHILD
sequence. Each WHOLE sequence below was measured, not reasoned: GNU Make
4.4.1 on serendipity, 2026-12-03, the case's ``slow`` recipe under
``timeout --kill-after=30 1 make slow`` in six concurrent loops of 80, 480
runs, status 124 in every one: the Terminated line alone in 457, the ECHILD
sequence in 23, and nothing else. Fleet job 3c2ca5f5 logged the same ECHILD
sequence (``test_make_interrupted.LOGGED_3C2CA5F5``). The recipe's line
number is the case's Makefile's (``test_host_target_run.MAKEFILE``, where
``slow`` is line 10).
"""

from __future__ import annotations

from typing import Final

#: make's whole report for the stopped recipe, each measured, without the
#: ``make: *** `` prefix make writes before each line.
MEASURED_REPORTS: Final[tuple[tuple[str, ...], ...]] = (
    ("[Makefile:10: slow] Terminated",),
    (
        "wait: No child processes.  Stop.",
        "Waiting for unfinished jobs....",
        "wait: No child processes.  Stop.",
    ),
)


def make_interrupted(head: str) -> frozenset[tuple[str, ...]]:
    """Each whole report make printed for ``slow`` stopped at its deadline, as the case reads it.

    Args:
        head: The staged commit, which prefixes every line the case reads.

    Returns:
        Each measured report, one tuple per run's lines between ``started``
        and the case's summary.
    """
    return frozenset(
        tuple(f"{head} make: *** {said}" for said in report) for report in MEASURED_REPORTS
    )
