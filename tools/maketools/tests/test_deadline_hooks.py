"""API binds the canonical deadline without a second timer policy (board task e7066006)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from maketools import _test_hooks
from maketools.budget_run import DeadlineContext, run_check_budget
from maketools.check_deadline import UNSTOPPED, CheckDeadline, DeadlineStop, cleanup_lines
from process_stop.process_tree_stop import TreeStop
from tests.conftest import World


def context() -> DeadlineContext:
    """Bind the same explicit effects the API runner supplies."""
    return DeadlineContext(
        now=lambda: datetime.fromtimestamp(_test_hooks.now(), UTC),
        arm_timer=_test_hooks.arm_timer,
        become_subreaper=_test_hooks.become_subreaper,
        stop_descendants=_test_hooks.stop_descendants,
    )


def test_settlement_cancels_the_timer_and_ignores_a_late_firing(world: World) -> None:
    deadline = CheckDeadline(-1, "fixture", seams=context())
    assert world.subreapers == 1
    assert [timer.seconds for timer in world.timers] == [0.0]
    assert deadline.settle() is UNSTOPPED
    assert world.timers[0].cancelled
    world.timers[0].action()
    assert world.stops == 0
    assert cleanup_lines(UNSTOPPED) == []


def test_firing_records_the_stop_and_survivors_without_hiding_them(world: World) -> None:
    world.tree_stop = TreeStop(stopped=2, survivors=(91,))
    deadline = CheckDeadline(300, "fixture", seams=context())
    world.timers[0].action()
    stop = deadline.settle()
    assert stop == DeadlineStop(True, TreeStop(2, (91,)), timedelta(0))
    assert cleanup_lines(stop) == [
        "  cleanup: 2 process(es) sent TERM, and KILL to any still alive 5s later; "
        "the stop took 0.0s after the budget.",
        "  1 outlived KILL and are still alive: pid(s) 91.",
    ]
    assert world.stops == 1


class ExpiringWorld(World):
    """A command that reaches its armed deadline before answering a status."""

    def run_inheriting(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        new_session: bool,
        timeout_seconds: int,
    ) -> int:
        code = super().run_inheriting(
            argv, cwd=cwd, env=env, new_session=new_session, timeout_seconds=timeout_seconds
        )
        self.timers[0].action()
        return code


@pytest.mark.parametrize("child_code", [0, 2, -15])
def test_expiry_wins_over_every_child_outcome(
    world: World, tmp_path: Path, child_code: int
) -> None:
    expiring = ExpiringWorld()
    expiring.inheriting_code = child_code
    expiring.bind()
    assert run_check_budget(tmp_path, "fixture") == 3
    assert expiring.stops == 1
    assert expiring.timers[0].cancelled
    assert expiring.lines[-1] == (
        "  cleanup: 0 process(es) sent TERM, and KILL to any still alive 5s later; "
        "the stop took 0.0s after the budget."
    )
