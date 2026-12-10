"""Run-end teardown commands rendered into a check's build script (MCPs board task 51b30b5d).

Split out of :mod:`fleet.core.dialect` so that file stays under the 600-line
ceiling. When a project declares ``source.teardown`` steps (such as dropping
its per-run test database), the build defines :data:`TEARDOWN_FUNCTION` once
and invokes it both after the recipe (passed or failed) and on any failed
install step, always restoring the run's ``$status`` before the summary and
result file are written.
"""

from __future__ import annotations

from typing import Final

from fleet.contracts.source import InstallStep
from fleet.core.phase_markers import sh_phase_lines
from fleet.core.shared_venv import closes_lock

#: Shell function name defined and called by a build with teardown steps.
TEARDOWN_FUNCTION: Final = "run_teardown"


def sh_teardown_function_lines(
    teardown: tuple[InstallStep, ...],
    *,
    target: str,
    log: str,
    in_venv: bool,
) -> list[str]:
    """Define :data:`TEARDOWN_FUNCTION` for a build's declared teardown steps.

    Args:
        teardown: The project's declared teardown steps, run at the export root
            in order after the recipe or a failed install step.
        target: Absolute remote directory holding the export, its root.
        log: The run's transcript path.
        in_venv: True when the project declares ``shared_venv`` so each
            teardown command closes the virtualenv lock descriptor.

    Returns:
        The ``sh`` function definition lines, or ``[]`` when ``teardown`` is
        empty. Preserves ``$status`` across every teardown step so a failing
        check or install step keeps its own exit code.
    """
    if not teardown:
        return []
    body: list[str] = [
        f"{TEARDOWN_FUNCTION}() {{",
        "  saved_status=$status",
        f"  cd '{target}'",
    ]
    for step in teardown:
        command = " ".join(step["argv"])
        run = closes_lock(command) if in_venv else command
        body.append(f"  printf '$ %s\\n' '{command}' >> '{log}'")
        body.extend(
            f"  {line}" for line in sh_phase_lines(phase=step["phase"], command=run, log=log)
        )
    body.extend(("  status=$saved_status", "}"))
    return body


__all__ = ["TEARDOWN_FUNCTION", "sh_teardown_function_lines"]
