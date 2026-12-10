"""The containers a docker project's run left on execdocker's daemon, removed by its retire.

MCPs board task 5418dfd3. A docker project's build runs as execdocker
(:mod:`fleet.core.linux_isolated_build`), and every container its suite
starts belongs to that user's rootless daemon, in ``user@<uid>.service``,
never to the build's unit. Stopping the unit ends the suite's processes and
none of its containers.

MEASURED on diphtheria on 2026-12-10T15:30Z: PID 1189149, ``docker-init`` of
container ``osrs-lab-quick-gate-selection-1189035``, had run for 185266 s.
osrs-lab's ``quick-run/selection-test.sh`` had started it at
2026-12-08T12:02:20Z in run ``osrs-lab-quick-run-diphtheria-1796731332`` as
its warm Gradle container, ending in ``exec sleep infinity``. The run's
transcript ends ``FLEET_UNIT_ENDED: ... systemd result success (killed
TERM)``: a stop. The script's EXIT trap removes that container, but a stop
sends the whole unit SIGTERM and SIGKILL
:data:`maketools.process_tree_stop.STOP_GRACE_SECONDS` later, and the trap
first ran a ``docker exec ... rm -rf``, so it never reached its ``docker
rm``. The retire then removed the run's copy, and the container went on
running over a deleted directory.

SO THE RETIRE REMOVES THEM, whatever ended the run. Every ending reaches the
one retire (:mod:`fleet.core.retire`): the settle of a finished run or of one
stopped past its lease, every stop that closes a row (a cancel), and the
retire the record owes for a run that never settles (a lost one). Before it
removes the run's copy, it lists the daemon's containers, running or not,
in ONE ``docker ps`` (so a container another check removes meanwhile cannot
fail a second call), and ``docker rm --force --volumes`` each whose mount's
source is one of the run's directories or a path under it. The copy is
named by the run (:func:`fleet.core.linux_isolated_build.exec_root`), so no
other run's container mounts it. ``--volumes`` takes only the container's
anonymous volumes; a named cache volume stays. ``docker rm --force`` of a
container already gone exits 0, so a container that removes itself (``docker
run --rm``) between the listing and the removal is not an error.

A daemon that does not answer the listing fails the retire, which then
stops with :data:`LANE_UNREAD` before anything is removed; the run is retired
again later, as for any retire that fails (:mod:`fleet.core.retire_owed`).

What this cannot find: a container that mounts nothing of the run's
directories. No field the daemon keeps names the run that started it.
"""

from __future__ import annotations

import re
from typing import Final

#: The word each container the removal took is printed after: then its id.
REMOVED_WORD: Final = "removed-container"
#: The error the removal stops with when the daemon does not list its containers.
LANE_UNREAD: Final = "FLEET_RETIRE_LANE_UNREAD"

_REMOVED: Final = re.compile(rf"^{REMOVED_WORD} ([0-9a-f]{{64}})$", re.MULTILINE)


def sh_remove_run_containers_lines(sources: tuple[str, ...], *, docker: str) -> list[str]:
    """The ``sh`` lines that remove every container mounting a run's directories.

    Args:
        sources: The run's directories, each safe inside ``sh`` double quotes
            (``$exec_home`` expands there) and with no comma, since ``docker
            ps`` joins a container's mounts with commas.
        docker: The command that reaches the lane's daemon:
            :data:`fleet.core.linux_isolated_build.EXEC_SESSION` and
            ``docker`` from the retire, ``docker`` alone from inside a build.

    Returns:
        The lines, which print ``removed-container <id>`` for each container
        removed, and stop with :data:`LANE_UNREAD` when the listing fails.
    """
    if not sources:
        raise ValueError("the removal needs at least one directory of the run")
    variables = " ".join(f'-v s{index}="{source}"' for index, source in enumerate(sources))
    matches = " || ".join(
        f'm[i] == s{index} || index(m[i], s{index} "/") == 1' for index in range(len(sources))
    )
    program = (
        '{ n = split(substr($0, index($0, " ") + 1), m, ","); '
        f"for (i = 1; i <= n; i++) if ({matches}) {{ print $1; break }} }}"
    )
    unread = f"{LANE_UNREAD}: execdocker's daemon did not list its containers"
    return [
        f"lane_listed=$({docker} ps --all --no-trunc --format '{{{{.ID}}}} {{{{.Mounts}}}}') || "
        f'{{ echo "{unread}" >&2; exit 1; }}',
        f"lane_held=$(printf '%s\\n' \"$lane_listed\" | awk {variables} '{program}')",
        f'for lane_id in $lane_held; do {docker} rm --force --volumes "$lane_id" > /dev/null; '
        f'echo "{REMOVED_WORD} $lane_id"; done',
    ]


def removed_containers(output: str) -> tuple[str, ...]:
    """The containers a removal printed it took, in its order.

    Args:
        output: What the script that ran the removal printed.

    Returns:
        Each removed container's full id.
    """
    return tuple(f"{match.group(1)}" for match in _REMOVED.finditer(output))


__all__ = ["LANE_UNREAD", "REMOVED_WORD", "removed_containers", "sh_remove_run_containers_lines"]
