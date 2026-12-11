"""This process as a check's subreaper, for the real twins (MCPs board task 02d73619).

A test that runs the real :func:`process_stop.process_tree_stop.become_subreaper`,
itself or through :func:`process_stop.child_reaper.run_reaped`, leaves the
pytest worker the subreaper of everything it starts after; these fixtures
make it an ordinary parent again. ``subreaper`` also makes it the subreaper
first, for a test of what a subreaper does; ``subreaper_undone`` leaves that
to the code under test, so the test still proves the code did it.
"""

from __future__ import annotations

import sys
from collections.abc import Generator
from pathlib import Path
from typing import Final

import pytest

from process_stop.process_tree_stop import (
    PR_SET_CHILD_SUBREAPER,
    become_subreaper,
    set_process_option,
)

#: How a command is run as the reaper of its tree: this interpreter and the
#: launcher in this package's ``scripts``, read from where this file sits.
REAPED: Final[tuple[str, ...]] = (
    sys.executable,
    str(Path(__file__).resolve().parents[1] / "scripts" / "reaped.py"),
)


@pytest.fixture()
def subreaper() -> Generator[None]:
    """This process made the subreaper for the test, and an ordinary parent again after.

    Yields:
        None, once, around the test.
    """
    become_subreaper()
    yield
    set_process_option(PR_SET_CHILD_SUBREAPER, 0)


@pytest.fixture()
def subreaper_undone() -> Generator[None]:
    """This process made an ordinary parent again after the code under test made it the subreaper.

    Yields:
        None, once, around the test.
    """
    yield
    set_process_option(PR_SET_CHILD_SUBREAPER, 0)
