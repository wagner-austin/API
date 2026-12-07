"""An expired serve hands over as soon as launching and settling drain.

MCPs board task 48e0b98d: Sedona retired its final run at16:24:36Z on
2026-12-03 but waited until16:26:50Z to hand over its expired serve. The
existing roll-only early handover left age-expired serves idle until the
next three-minute boundary. Exercise the actual loop with the existing
clock seam, independently scheduling launch, watched-run and settle ends.
"""

from __future__ import annotations

from concurrent.futures import Future

import pytest

from fleet.cli import node_serve
from fleet.core import _test_hooks
from tests.conftest import DEMO_NOW, FakeClock, pin_clock
from tests.test_node_serve import SECOND_FIRE, Steps


class DrainingWatch:
    """A run drains before its final report finishes being written."""

    def __init__(self, clock: FakeClock, settled_at: int) -> None:
        """Bind independently chosen end times.

        Args:
            clock: The existing simulated clock.
            settled_at: Offset at which the final settle completes.
        """
        self.clock = clock
        self.settled_at = settled_at
        self.close_reads: list[int] = []

    def closed(self) -> int:
        """Return whether the final report has been written."""
        return int(self.clock.seconds >= DEMO_NOW + self.settled_at)

    def wait_closed(self, seen: int, timeout: float) -> bool:
        """Advance the sleep hook until the settled count moves."""
        if self.closed() != seen:
            return True
        _test_hooks.sleep(timeout)
        return self.closed() != seen

    def still_watched(self) -> int:
        """Keep a run watched until five seconds before its settle ends."""
        return int(self.clock.seconds < DEMO_NOW + self.settled_at - 5)

    def close_if_idle(self) -> bool:
        """Refuse closure until the final report is written."""
        self.close_reads.append(self.clock.seconds - DEMO_NOW)
        return self.closed() == 1


class DrainingSteps(Steps):
    """A launch drains before the run and its final report."""

    def __init__(self, clock: FakeClock, settled_at: int) -> None:
        """Bind the end of launching ten seconds before settlement.

        Args:
            clock: The existing simulated clock.
            settled_at: Offset at which the final settle completes.
        """
        super().__init__(clock, queued=lambda at: frozenset(), rolled=(), fill=lambda at: None)
        self.settled_at = settled_at

    def launching(self) -> int:
        """Keep the launch active until ten seconds before settlement."""
        return int(self.clock.seconds < DEMO_NOW + self.settled_at - 10)


@pytest.mark.parametrize("drain_polls", range(3, 26))
def test_expired_serve_hands_over_on_the_poll_after_all_work_drains(drain_polls: int) -> None:
    """The first handover at150s is busy; drainage ends before330s.

    Expected times are chosen independently: the launch ends ten seconds
    before settlement, the watched run five seconds before, and the final
    report at the chosen five-second poll. None authorizes an early close.
    """
    clock = pin_clock(DEMO_NOW)
    settled_at = 150 + 5 * drain_polls
    steps = DrainingSteps(clock, settled_at)
    watch = DrainingWatch(clock, settled_at)

    served = node_serve.serve_loop(
        watch,
        Future(),
        alias="sedona",
        started=DEMO_NOW,
        serve_seconds=60,
        poll_seconds=5,
        steps=steps.bound(),
    )

    assert served["handed_over"] == DEMO_NOW + settled_at
    assert served["fire"] == SECOND_FIRE
    assert served["reason"] == "served 150 s of its 60 s, nothing left to settle"
    assert served["fills"] == 1
    assert watch.close_reads == [settled_at - 5, settled_at]
    assert [call for call in steps.calls if not call.startswith("queued@")] == [
        "collect@0",
        "fill@0",
        "collect@150",
    ]
