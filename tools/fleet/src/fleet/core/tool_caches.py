"""The package managers' caches on a fleet node, one generation at a time.

WHY GENERATIONS (MCPs board task 346abc45). npm's and poetry's caches are
shared by every build on a node and nothing bounded them: measured
2026-10-18, poetry's held 10 to 23 GB on each node, up to 4.6 GB of it unread
for 14 days, and neither tool evicts anything by age. Removing single files
from them is not safe: measured the same day, an npm index line left without
its content file made the next install fail with ENOENT, and a poetry
metadata file left without its body made every later lock fail with
``IncompleteRead``. So the fleet never edits a cache's files; it owns each
cache as a whole directory. A build reads the generation
:data:`~fleet.core.names.CURRENT_GENERATION_NAME` names under
``<cache root>/tools``, starting a new one, named by the epoch second it
starts, once that one is :data:`GENERATION_DAYS` days old, and writes the
name it read into its own run directory
(:data:`~fleet.core.names.GENERATION_MARKER_NAME`), from which
:mod:`fleet.core.cache_generations` knows which generations a live run still
reads and removes the rest whole.

A cache is then at most two generations, each a tool's own complete cache.
The cost is one cold install per project per node every
:data:`GENERATION_DAYS` days, in the install phase before a check's clock
starts.

Playwright's browsers are a generation's too (audit e736ed5f, A3). Outside
the generations only ``playwright install`` bounded them, by removing each
browser no live link names, and only when an install ran: measured
2026-10-18, every node held 0.67 to 1.39 GB of them under ``<cache
root>/ms-playwright``, serendipity two chromium revisions, 1200 and 1228. In
a generation they go whole with it, and Playwright's own removal does not
run inside one (:data:`PLAYWRIGHT_KEEP_BROWSERS`). Poetry's virtualenvs are
in the project (:data:`~fleet.core.names.POETRY_IN_PROJECT`), so the retire
removes them with the run.
"""

from __future__ import annotations

from typing import Final

from fleet.core import names

#: The variable, and its value, that keep ``playwright install`` from
#: removing the browsers it finds no live link for (MCPs board task
#: b96f9da1). A run links its Playwright package into the cache's ``.links``
#: and the retire removes the run, so every link but the installing run's
#: names a package that is gone, and Playwright's removal took every other
#: revision. On 2026-11-05 at 20:29:57Z an API clients/TankpitBot check on
#: lavender installed chromium 1243 for Python Playwright 1.63, and the
#: removal took 1228, which MCPs's Playwright 1.61 launches: fleet job
#: fcc7c2e3, MCPs/mcp-shared at c55918964 on lavender, failed all 11 of its
#: browser cases with "Executable doesn't exist". The generation is what
#: bounds the browsers, as it bounds every cache here.
PLAYWRIGHT_KEEP_BROWSERS: Final = ("PLAYWRIGHT_SKIP_BROWSER_GC", "1")

#: How long a generation is the one builds start in.
GENERATION_DAYS: Final = 14

#: :data:`GENERATION_DAYS` in seconds, as the scripts compare it.
GENERATION_SECONDS: Final = GENERATION_DAYS * 86400

#: How long a generation that stopped being current is kept even with no
#: marker naming it: a build reads the current name and writes its marker
#: one line later, so an hour covers any build that read it.
REMOVAL_GRACE_SECONDS: Final = 3600

#: The removal rule as a POSIX sh function, ``remove_unused TOOLS MARKERS``:
#: every generation under TOOLS that is not current, that
#: ``generations_in_use MARKERS`` does not print, and that stopped being
#: current over :data:`REMOVAL_GRACE_SECONDS` ago goes whole. The caller
#: defines ``generations_in_use``: a fleet node by
#: :data:`SH_STAGE_GENERATIONS_IN_USE`, a CI runner host by the markers of
#: the runner installs running a job (:mod:`fleet.core.ci_clean`). Every
#: file operation takes the caller's ``$as`` prefix, empty or ``sudo -n``.
#: The fleet nodes run it after each retire
#: (:mod:`fleet.core.cache_generations`) and ci-clean daily on a CI runner
#: host; it prints one line.
SH_REMOVE_UNUSED: Final = (
    "remove_unused() {",
    "    tools=$1",
    "    markers=$2",
    f'    if ! $as test -f "$tools/{names.CURRENT_GENERATION_NAME}"; then',
    '        echo "cache-generations: $tools: none yet"',
    "        return 0",
    "    fi",
    f'    current=$($as cat "$tools/{names.CURRENT_GENERATION_NAME}")',
    "    now=$(date +%s)",
    '    used=$(generations_in_use "$markers")',
    "    total=0",
    "    removed=0",
    "    kb=0",
    '    for entry in $($as ls "$tools"); do',
    f'        [ "$entry" != {names.CURRENT_GENERATION_NAME} ] || continue',
    '        case "$entry" in',
    "            *[!0-9]*)",
    '                echo "cache-generations: $tools/$entry is no generation" >&2',
    "                exit 1",
    "                ;;",
    "        esac",
    "        total=$((total + 1))",
    '        [ "$entry" != "$current" ] || continue',
    '        if printf \'%s\\n\' "$used" | grep -qxF "$entry"; then continue; fi',
    "        newest=$((entry > current ? entry : current))",
    f"        [ $((now - newest)) -gt {REMOVAL_GRACE_SECONDS} ] || continue",
    '        size=$($as du -sk "$tools/$entry" | cut -f1)',
    '        $as rm -rf "$tools/$entry"',
    "        removed=$((removed + 1))",
    "        kb=$((kb + size))",
    "    done",
    '    echo "cache-generations: $tools: generation $current current, '
    'removed $removed of $total ($((kb / 1024)) MB)"',
    "}",
)

#: A fleet node's ``generations_in_use STAGE``: the name each
#: :data:`~fleet.core.names.GENERATION_MARKER_NAME` in a run directory still
#: on the node holds. A run's export is two directories below the node's
#: stage root, in its enclosure (:func:`fleet.core.names.run_enclosure`,
#: MCPs board task 6beb7d14), and an execdocker copy one below that user's
#: (:func:`fleet.core.linux_isolated_build.exec_root`), so both depths are
#: read: a marker missed is a generation removed under a running build.
SH_STAGE_GENERATIONS_IN_USE: Final = (
    "generations_in_use() {",
    f'    $as find "$1" -mindepth 2 -maxdepth 3 -name {names.GENERATION_MARKER_NAME} '
    "-exec cat {} +",
    "}",
)


def tool_caches_directory(cache_root: str) -> str:
    """Where a cache root keeps its generations.

    Args:
        cache_root: The cache root, a node's (:func:`fleet.core.names.cache_root`)
            or execdocker's.

    Returns:
        ``<cache_root>/tools``.
    """
    return f"{cache_root}/{names.TOOL_CACHES_DIRECTORY}"


def sh_build_lines(*, tools: str, marker: str, run_as: str, says_began: bool) -> tuple[str, ...]:
    """The lines a Linux build runs before its first install step.

    Args:
        tools: A shell word naming the generations directory, quoted by the
            caller.
        marker: A shell word naming the run directory's marker file.
        run_as: The prefix every file operation takes, ``""`` for the
            build's own user or ``"sudo -n "`` for execdocker's caches.
        says_began: Whether the lines also set ``$generation_began``. A fleet
            build does, for its summary line; the runners' job-started hook
            reads no such line, so its installed bytes stay as they were
            (fleet job 76234b88 compared them).

    Returns:
        The lines. They leave ``$tool_cache`` naming the generation the
        build reads, ``$generation`` its name, and, when asked,
        ``$generation_began`` ``yes`` when this build started it, else
        ``no``: a build that began its generation fetched every package it
        installs, and its verdict line says so (:mod:`fleet.core.run_summary`).
    """
    current = f'"$tools/{names.CURRENT_GENERATION_NAME}"'
    return (
        f"tools={tools}",
        f'{run_as}mkdir -p "$tools"',
        "now=$(date +%s)",
        *(("generation_began=no",) if says_began else ()),
        f"if ! {run_as}test -f {current} || "
        f"[ $((now - $({run_as}cat {current}))) -ge {GENERATION_SECONDS} ]; then",
        *(("    generation_began=yes",) if says_began else ()),
        '    pending_dir="$tools/$now/.pending-$$"',
        f'    {run_as}mkdir -p "$pending_dir"',
        f'    printf \'%s\\n\' "$now" | {run_as}tee "$pending_dir/.pending" > /dev/null',
        f'    {run_as}mv -f "$pending_dir/.pending" {current}',
        f'    {run_as}rmdir "$pending_dir"',
        "fi",
        f"generation=$({run_as}cat {current})",
        f"printf '%s\\n' \"$generation\" | {run_as}tee {marker} > /dev/null",
        'tool_cache="$tools/$generation"',
    )


__all__ = [
    "GENERATION_DAYS",
    "GENERATION_SECONDS",
    "PLAYWRIGHT_KEEP_BROWSERS",
    "REMOVAL_GRACE_SECONDS",
    "SH_REMOVE_UNUSED",
    "SH_STAGE_GENERATIONS_IN_USE",
    "sh_build_lines",
    "tool_caches_directory",
]
