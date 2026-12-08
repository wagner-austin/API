"""Remote script rendering and output parsing for loki bounded live runs.

Board task 7cd68d35 (paired with MCPs 061d417c). Renders two self-contained
bash scripts executed via :func:`fleet.core.remote.attempt_script`:

1. :func:`render_live_run_script`: unpacks a staged commit tar into the desktop
   tree preserving Gradle build outputs (``build/`` and ``.gradle/``), applies
   optional ``run-files/<run_file>.mk`` defaults plus explicit overrides, and
   executes ``quick-run/host.sh all`` under a hard timeout with an EXIT trap.
2. :func:`render_teardown_script`: unconditionally stops every Java process
   inside ``osrs-manual-desktop-1``, waits until zero Java processes remain,
   restores the RuneLite profile via ``watched-run/watched-run.sh restore``,
   and verifies ``LIVE_RUN_TEARDOWN_OK 0_JAVA_PROCESSES``.
"""

from __future__ import annotations

import re
import shlex
from typing import Final

from typing_extensions import TypedDict

from fleet.contracts.live_run import LiveRunDesktopConfig, LiveRunRequest

#: Extra budget above ``stand_seconds`` for build, deploy, login, and logout.
LIVE_RUN_BUILD_OVERHEAD_SECONDS: Final[int] = 600

#: Teardown marker emitted ONLY when 0 Java processes remain and profile restored.
TEARDOWN_OK_MARKER: Final[str] = "LIVE_RUN_TEARDOWN_OK 0_JAVA_PROCESSES"

_TRACE_RE: Final[re.Pattern[str]] = re.compile(r"^TRACE\s+\S+/([0-9a-f-]+)\.ndjson\s*$", re.M)
_OBJECTIVE_RE: Final[re.Pattern[str]] = re.compile(
    r"^OSRS_LOGIN_OBJECTIVE_ENDED\s+(.+?)\s*$", re.M
)
_FAILURE_RE: Final[re.Pattern[str]] = re.compile(r"^FAILURE\s+(\S+)\s*$", re.M)
_STAGE_RE: Final[re.Pattern[str]] = re.compile(r"^STAGE\s+(gate|deploy|run)\s+(\d+)\s+ms\s*$", re.M)


class LiveRunSummary(TypedDict):
    """Structured outcome parsed from one bounded live run's stdout/stderr.

    Attributes:
        trace_id: Extracted trace UUID, or None when no client trace wrote.
        objective_ended: ``OSRS_LOGIN_OBJECTIVE_ENDED`` payload, or None.
        failure_path: Failure bundle directory path, or None.
        gate_ms: Build gate duration in ms, or None.
        run_ms: Live client run duration in ms, or None.
        teardown_ok: Whether post-run teardown verified 0 Java processes.
        detail: Concise one-line verdict posted to the job and board task.
    """

    trace_id: str | None
    objective_ended: str | None
    failure_path: str | None
    gate_ms: int | None
    run_ms: int | None
    teardown_ok: bool
    detail: str


def _docker_exec_prefix(desktop: LiveRunDesktopConfig) -> str:
    """Build the shell-quoted ``docker exec`` command prefix for ``desktop``.

    Args:
        desktop: Validated desktop declaration.

    Returns:
        String suitable for ``QUICK_RUN_IN_DESKTOP``.
    """
    return (
        f"docker exec -u {desktop['desktop_user']} "
        f"-e PULSE_SERVER={desktop['pulse_server']} {desktop['container']}"
    )


def _desktop_tree_path(desktop: LiveRunDesktopConfig) -> str:
    """Compute the container-side path corresponding to ``desktop['tree_dir']``.

    Args:
        desktop: Validated desktop declaration.

    Returns:
        Container path inside ``desktop_home``.
    """
    host_prefix = desktop["host_home"].rstrip("/") + "/"
    rel = desktop["tree_dir"][len(host_prefix) :]
    return f"{desktop['desktop_home'].rstrip('/')}/{rel}"


def render_teardown_script(desktop: LiveRunDesktopConfig) -> str:
    """Render an idempotent desktop teardown script guaranteeing 0 Java procs.

    Kills every Java process inside ``desktop['container']``, waits up to 15 s
    until ``/proc/[0-9]*/cmdline`` reports zero Java processes, runs
    ``watched-run.sh restore`` when present, and prints
    :data:`TEARDOWN_OK_MARKER` (exiting non-zero otherwise).

    Args:
        desktop: Validated desktop declaration.

    Returns:
        Complete bash script body.
    """
    container = shlex.quote(desktop["container"])
    user = shlex.quote(desktop["desktop_user"])
    pulse = shlex.quote(f"PULSE_SERVER={desktop['pulse_server']}")
    desktop_home = shlex.quote(desktop["desktop_home"])
    watched_script = shlex.quote(f"{_desktop_tree_path(desktop)}/watched-run/watched-run.sh")
    return "\n".join(
        (
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"in_desktop=(docker exec -u {user} -e {pulse} {container})",
            "java_pids() {",
            '  "${in_desktop[@]}" bash -c \'for line in /proc/[0-9]*/cmdline; do',
            '    first=$({ tr "\\0" "\\n" < "$line"; } 2>/dev/null | head -n 1)',
            '    case "$first" in java|*/java) pid=${line#/proc/};'
            ' printf "%s " "${pid%/cmdline}" ;; esac',
            "  done'",
            "}",
            "pids=$(java_pids || true)",
            'if [ -n "${pids// }" ]; then',
            '  "${in_desktop[@]}" kill -KILL $pids 2>/dev/null || true',
            "  for _ in $(seq 1 15); do",
            "    pids=$(java_pids || true)",
            '    [ -z "${pids// }" ] && break',
            "    sleep 1",
            "  done",
            "fi",
            "remaining=$(java_pids || true)",
            'if [ -n "${remaining// }" ]; then',
            '  echo "LIVE_RUN_TEARDOWN_FAILED: java pids still alive: ${remaining% }" >&2',
            "  exit 1",
            "fi",
            f'if "${{in_desktop[@]}}" test -f {watched_script}; then',
            f'  "${{in_desktop[@]}}" env WATCHED_RUN_HOME={desktop_home}'
            f" bash {watched_script} restore",
            "fi",
            f"echo {shlex.quote(TEARDOWN_OK_MARKER)}",
            "",
        )
    )


def render_live_run_script(
    desktop: LiveRunDesktopConfig,
    request: LiveRunRequest,
    *,
    archive_path: str,
    sha: str,
) -> str:
    """Render the host script that stages ``archive_path`` and runs ``host.sh all``.

    Syncs the unpacked commit into ``desktop['tree_dir']`` while preserving
    ``build/`` and ``.gradle/``, loads any optional ``run-files/<run_file>.mk``
    defaults through ``make -C quick-run settings``, applies explicit overrides
    from ``request``, and runs ``quick-run/host.sh all`` under a hard timeout.

    Args:
        desktop: Validated desktop declaration on loki.
        request: Validated live-run request.
        archive_path: Host path of the uploaded ``git archive`` tar file.
        sha: Full 40-hex commit id being executed.

    Returns:
        Complete bash script body.
    """
    tree_q = shlex.quote(desktop["tree_dir"])
    home_q = shlex.quote(desktop["host_home"])
    dhome_q = shlex.quote(desktop["desktop_home"])
    in_desktop_q = shlex.quote(_docker_exec_prefix(desktop))
    archive_q = shlex.quote(archive_path)
    sha_q = shlex.quote(sha)
    timeout_s = request["stand_seconds"] + LIVE_RUN_BUILD_OVERHEAD_SECONDS

    override_lines: list[str] = [
        f"export QUICK_RUN_TREE={tree_q}",
        f"export QUICK_RUN_HOME={home_q}",
        f"export QUICK_RUN_DESKTOP_HOME={dhome_q}",
        f"export QUICK_RUN_IN_DESKTOP={in_desktop_q}",
        f"export SOURCE_COMMIT={sha_q}",
        "export SOURCE_CHANGES=0",
    ]
    if request["run_file"] is not None:
        run_q = shlex.quote(request["run_file"])
        override_lines.extend(
            (
                'while IFS="=" read -r _k _v; do',
                '  [ -n "$_k" ] || continue',
                '  export "$_k=$_v"',
                f"done < <(make -s -C {tree_q}/quick-run settings RUN={run_q})",
            )
        )
    if request["character"] is not None:
        override_lines.append(f"export CHARACTER={shlex.quote(request['character'])}")
    if request["objective"] is not None:
        override_lines.append(f"export OBJECTIVE={shlex.quote(request['objective'])}")
    override_lines.append(f"export STAND={request['stand_seconds']}")
    if request["record"] is not None:
        override_lines.append(f"export RECORD={shlex.quote(request['record'])}")
    if request["profile"]:
        override_lines.append(f"export PROFILE={shlex.quote(' '.join(request['profile']))}")
    if request["world"] is not None:
        override_lines.append(f"export WORLD={request['world']}")
    if request["runs"] is not None:
        override_lines.append(f"export RUNS={request['runs']}")

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "unpack=$(mktemp -d)",
        f'cleanup() {{ rm -rf "$unpack" {archive_q}; }}',
        "trap cleanup EXIT",
        f'tar -xf {archive_q} -C "$unpack"',
        f"mkdir -p {tree_q}",
        (
            "rsync --archive --delete --delete-excluded "
            "--filter='P build/' --filter='P .gradle/' "
            f'"$unpack/" {tree_q}/'
        ),
        *override_lines,
        f"timeout --signal=TERM --kill-after=30 {timeout_s} bash {tree_q}/quick-run/host.sh all",
        "",
    ]
    return "\n".join(lines)


def parse_live_run_summary(
    output: str,
    *,
    job_id: str,
    sha: str,
    exit_code: int,
    teardown_ok: bool,
) -> LiveRunSummary:
    """Parse trace id, objective outcome, timings, and teardown status from output.

    Args:
        output: Combined stdout/stderr captured from the live run.
        job_id: Queue job UUID.
        sha: 40-hex commit id that ran.
        exit_code: Process exit status (0 for pass, non-zero for failure/timeout).
        teardown_ok: Whether post-run teardown confirmed 0 Java processes.

    Returns:
        Structured :class:`LiveRunSummary` with a single-line ``detail`` string.
    """
    trace_match = _TRACE_RE.search(output)
    trace_id: str | None = f"{trace_match.group(1)}" if trace_match is not None else None
    obj_match = _OBJECTIVE_RE.search(output)
    objective_ended: str | None = (
        f"{obj_match.group(1)}".strip() if obj_match is not None else None
    )
    fail_match = _FAILURE_RE.search(output)
    failure_path: str | None = f"{fail_match.group(1)}" if fail_match is not None else None
    stages: dict[str, int] = {
        f"{match.group(1)}": int(match.group(2)) for match in _STAGE_RE.finditer(output)
    }
    gate_ms = stages.get("gate")
    run_ms = stages.get("run")

    parts = [
        f"LIVE-RUN {job_id[:8]} sha={sha[:12]} exit={exit_code}",
        f"trace={trace_id}" if trace_id is not None else "trace=none",
    ]
    if objective_ended is not None:
        parts.append(f"objective={objective_ended}")
    if failure_path is not None:
        parts.append(f"failure={failure_path}")
    if gate_ms is not None:
        parts.append(f"gate={gate_ms // 1000}s")
    if run_ms is not None:
        parts.append(f"run={run_ms // 1000}s")
    parts.append("teardown=verified" if teardown_ok else "teardown=FAILED")
    return LiveRunSummary(
        trace_id=trace_id,
        objective_ended=objective_ended,
        failure_path=failure_path,
        gate_ms=gate_ms,
        run_ms=run_ms,
        teardown_ok=teardown_ok,
        detail=" ".join(parts),
    )


__all__ = [
    "LIVE_RUN_BUILD_OVERHEAD_SECONDS",
    "TEARDOWN_OK_MARKER",
    "LiveRunSummary",
    "parse_live_run_summary",
    "render_live_run_script",
    "render_teardown_script",
]
