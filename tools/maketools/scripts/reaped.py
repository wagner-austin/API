"""The reaper's launcher: ``python <path>/packages/process-stop/scripts/reaped.py COMMAND...``.

MCPs board task 02d73619. Run with any interpreter, installed into nothing:
the one thing this file does that ``python -m process_stop.child_reaper``
could not is put the package's ``src`` on the path from wherever the caller
runs, so a check started by maketools on the system interpreter and a
mutation run in a package's venv reach the same reaper. Everything else is
:func:`process_stop.child_reaper.run_reaped`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Final

SOURCE_ROOT: Final[Path] = Path(__file__).resolve().parent.parent / "src"


def main(argv: list[str]) -> int:
    """Insert ``src`` on the path and run the command reaped, here.

    Args:
        argv: The command and its arguments.

    Returns:
        The command's exit code, or 128 plus the signal that ended it.
    """
    if str(SOURCE_ROOT) not in sys.path:
        sys.path.insert(0, str(SOURCE_ROOT))
    from process_stop.child_reaper import run_reaped

    return run_reaped(argv, working_directory=Path.cwd(), environment=os.environ)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
