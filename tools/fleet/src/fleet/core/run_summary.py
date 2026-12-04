"""Which cache generation a check ran in, and where its time went.

MCPs board tasks abb0a10e and 74d10d85. Four checks overran their 300 s
budget on 2026-11-01 because each was its package's first on its node in a
cache generation without its cp311 wheels, and fetched them inside the
check's clock. The fix moved those fetches into an install phase named
``deps`` before the clock, and its proof was a check that began a fresh
generation with its fetch in ``deps`` and its ``check`` phase inside budget.
Both audits found that proof unreadable by any query: the queue row said
``budget=within:213s/300s`` and nothing else, the same as a warm run's, and
the generation and the phase seconds were in the transcript and a cache
directory's name, which a session read over ssh.

The phase lines are no help to the verdict either: it reads the transcript's
last :data:`~fleet.core.verdict.LOG_TAIL_LINES` lines, and a long suite pushes
the install phases far above them (covenant_ml's 10,865-line transcript puts
its two ``deps`` lines 10,800 lines up). So every build prints one line
last, after the recipe or a failed install step::

    FLEET_RUN: generation=1793525277 began=yes phases=deps:7s,deps:46s,check:214s

naming the generation it read (``$generation``, :mod:`fleet.core.tool_caches`),
whether it began it, and each phase's whole seconds in order
(``$phases``, :mod:`fleet.core.phase_markers`). The verdict copies the three
onto the queue row and the thread (:func:`fleet.core.verdict.judge`).

A BUILD STOPPED AT ITS BUDGET NEVER PRINTS THAT LINE (MCPs board task
ea0b4bdf). ``$phases`` lives in the build's shell, which the native deadline
kills before the recipe returns, so fleet job 3ebeb953 (lenovold, 2026-12-04)
reported ``phases=unread`` and left no phase row, although its transcript
said it spent 5 s installing, 201 s building workspaces cold and 10 s making
its test database before its suite ran into the budget. The claim reads a
node's preparation from those rows (MCPs ``packages/db`` claim-budget, board
task 5d55c2e1), so the run that measured a cold build was the one it never
learned from. The unit's stopping script (:mod:`fleet.core.lane_budget`)
therefore prints::

    FLEET_STOP_PHASES: install:5s,workspace-build:201s,test-database:10s,check:85s

read from the transcript's own phase lines: each lane phase that ended with
the seconds its ended line says, and the one still running with the seconds
from its started line's instant to the instant the stop began. A lane phase
is one that started while no other was running; the lines a locked check
prints inside ``check`` (``setup``, ``lint`` and ``test``, which overlap) are
inside it and are not counted again. A transcript whose phase lines do not
pair up, or that holds none, reads :data:`UNREAD`, never ``none`` or a zero.
"""

from __future__ import annotations

import re
import shlex
from typing import Final

from typing_extensions import TypedDict

from fleet.core.phase_markers import PHASE_MARKER

#: The transcript line's opening token.
RUN_SUMMARY_MARKER: Final = "FLEET_RUN"

#: The line, as :func:`sh_run_summary_line` prints it.
RUN_SUMMARY: Final[re.Pattern[str]] = re.compile(
    rf"^{RUN_SUMMARY_MARKER}: generation=(\S+) began=(yes|no) phases=(\S+)$", re.MULTILINE
)

#: What a field reads when the tail holds no summary line.
UNREAD: Final = "unread"

#: The opening token of the line a stopped build's phases are printed on.
STOP_PHASES_MARKER: Final = "FLEET_STOP_PHASES"

#: The line, as :func:`sh_stop_phases_lines` prints it.
STOP_PHASES: Final[re.Pattern[str]] = re.compile(rf"^{STOP_PHASES_MARKER}: (\S+)$", re.MULTILINE)

#: The ``awk`` program that reads a stopped build's lane phases off its
#: transcript, given the stop's instant as ``stopped`` in whole seconds since
#: the epoch. ``epoch`` turns a phase line's UTC instant into those seconds by
#: the proleptic Gregorian day count, so it needs no ``date -d`` and runs
#: under any POSIX ``awk``. ``depth`` counts a lane phase's own name opened
#: again inside it, so only its own ended line closes it.
STOP_PHASES_AWK: Final = (
    "function epoch(stamp,  y, m, era, yoe, doy) {\n"
    "  y = substr(stamp, 1, 4) + 0; m = substr(stamp, 6, 2) + 0\n"
    "  if (m <= 2) y = y - 1\n"
    "  era = int(y / 400); yoe = y - era * 400\n"
    "  doy = int((153 * (m > 2 ? m - 3 : m + 9) + 2) / 5) + substr(stamp, 9, 2) - 1\n"
    "  return (era * 146097 + yoe * 365 + int(yoe / 4) - int(yoe / 100) + doy - 719468) * 86400"
    " + substr(stamp, 12, 2) * 3600 + substr(stamp, 15, 2) * 60 + substr(stamp, 18, 2)\n"
    "}\n"
    f"match($0, /{PHASE_MARKER} [a-z][a-z0-9-]* (started|ended) /) == 0 {{ next }}\n"
    "{ split(substr($0, RSTART), field, \" \") }\n"
    "field[4] !~ /^[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]Z$/"
    " { broken = 1; next }\n"
    'field[3] == "started" && lane == "" { lane = field[2]; began = field[4]; depth = 1; next }\n'
    'field[3] == "started" && field[2] == lane { depth = depth + 1; next }\n'
    'field[3] == "ended" && lane == "" { broken = 1; next }\n'
    'field[3] == "ended" && field[2] == lane && depth > 1 { depth = depth - 1; next }\n'
    'field[3] == "ended" && field[2] == lane {\n'
    '  if (field[5] != "after" || field[6] !~ /^[0-9]+$/) { broken = 1; next }\n'
    '  ended = ended sep lane ":" field[6] "s"; sep = ","; lane = ""\n'
    "}\n"
    "END {\n"
    '  if (lane != "" && stopped < epoch(began)) broken = 1\n'
    '  if (lane != "") ended = ended sep lane ":" (stopped - epoch(began)) "s"\n'
    f'  print (broken || ended == "" ? "{UNREAD}" : ended)\n'
    "}\n"
)


class RunSummary(TypedDict):
    """What one build's summary line says.

    Attributes:
        generation: The cache generation the build read, or ``unread``.
        began: ``yes`` when this build began that generation, ``no`` when an
            earlier build had, or ``unread``.
        phases: ``<phase>:<seconds>s`` for each phase in order, comma-joined;
            ``none`` for a build that ran none; or ``unread``.
    """

    generation: str
    began: str
    phases: str


def sh_run_summary_line(log: str) -> str:
    """The ``sh`` line that prints the summary into the transcript.

    Args:
        log: The transcript's path, appended to.

    Returns:
        The line, run after the generation is read and after every phase.
    """
    return (
        f"printf '{RUN_SUMMARY_MARKER}: generation=%s began=%s phases=%s\\n' "
        f'"$generation" "$generation_began" "${{phases:-none}}" >> \'{log}\''
    )


def sh_stop_phases_lines(*, log: str, stopped: str) -> list[str]:
    """The ``sh`` lines that print a stopped build's phases into its transcript.

    Args:
        log: The transcript's path, read and appended to.
        stopped: The shell variable holding the stop's instant in whole
            seconds since the epoch, taken once when the stop began, so the
            time spent reading the transcript is charged to no phase.

    Returns:
        The lines: the phases read by :data:`STOP_PHASES_AWK` into
        ``$stop_phases`` (a failing ``awk`` fails the caller under
        ``set -e``), then :data:`STOP_PHASES_MARKER`'s line.
    """
    quoted = shlex.quote(log)
    return [
        f'stop_phases="$(awk -v stopped="${stopped}" {shlex.quote(STOP_PHASES_AWK)} {quoted})"',
        f"printf '{STOP_PHASES_MARKER}: %s\\n' \"$stop_phases\" >> {quoted}",
    ]


def read_run_summary(tail: str) -> RunSummary:
    """Read the build's summary off its transcript tail.

    Args:
        tail: The transcript's last lines.

    Returns:
        The last summary line's three fields. A build stopped before it
        printed one reads its phases off the last :data:`STOP_PHASES_MARKER`
        line and its generation and whether it began it as :data:`UNREAD`,
        which it never printed; a build with neither line reads each
        :data:`UNREAD`.
    """
    last: re.Match[str] | None = None
    for match in RUN_SUMMARY.finditer(tail):
        last = match
    if last is not None:
        return RunSummary(
            generation=f"{last.group(1)}", began=f"{last.group(2)}", phases=f"{last.group(3)}"
        )
    stopped: re.Match[str] | None = None
    for match in STOP_PHASES.finditer(tail):
        stopped = match
    return RunSummary(
        generation=UNREAD,
        began=UNREAD,
        phases=UNREAD if stopped is None else f"{stopped.group(1)}",
    )


#: One phase of :attr:`RunSummary.phases`, as :mod:`fleet.core.phase_markers`
#: appends it: ``<phase>:<seconds>s``.
PHASE_ENTRY: Final[re.Pattern[str]] = re.compile(r"^([a-z][a-z0-9-]*):(\d+)s$")


class PhaseSeconds(TypedDict):
    """One phase's whole seconds.

    Attributes:
        phase: Its name.
        seconds: Its seconds, summed over each time the build ran it.
    """

    phase: str
    seconds: int


def phase_seconds(summary: RunSummary) -> list[PhaseSeconds]:
    """Each phase a build's summary names, with its seconds, typed.

    A phase the build ran twice (two ``deps`` installs, MCPs board task
    abb0a10e) is one entry carrying both runs' seconds, in the order it first
    ran: MCPs keeps one row per phase (migration 957's key).

    Args:
        summary: The build's summary (:func:`read_run_summary`).

    Returns:
        The phases in first-run order; none for a build that ran none or a
        summary that was not read.

    Raises:
        ValueError: When an entry is not ``<phase>:<seconds>s``, which no
            build prints (:func:`fleet.core.phase_markers.sh_phase_lines`).
    """
    if summary["phases"] in (UNREAD, "none"):
        return []
    totals: dict[str, int] = {}
    for entry in summary["phases"].split(","):
        match = PHASE_ENTRY.match(entry)
        if match is None:
            raise ValueError(f"phase entry {entry!r} is not <phase>:<seconds>s")
        totals[match.group(1)] = totals.get(match.group(1), 0) + int(match.group(2))
    return [PhaseSeconds(phase=phase, seconds=seconds) for phase, seconds in totals.items()]


__all__ = [
    "PHASE_ENTRY",
    "RUN_SUMMARY",
    "RUN_SUMMARY_MARKER",
    "STOP_PHASES",
    "STOP_PHASES_AWK",
    "STOP_PHASES_MARKER",
    "UNREAD",
    "PhaseSeconds",
    "RunSummary",
    "phase_seconds",
    "read_run_summary",
    "sh_run_summary_line",
    "sh_stop_phases_lines",
]
