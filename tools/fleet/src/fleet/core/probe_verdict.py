"""Diagnostic quick-probe verdict rendering (board task fbda6232).

Always opens with ``FLEET-PROBE`` and ``diagnostic=yes`` (never ``FLEET-CHECK``)
so no reader, closure gate, or grep can mistake a targeted probe for a full
check verdict.
"""

from __future__ import annotations

from typing import Final

from fleet.core.verdict import Verdict

#: Diagnostic verdict prefix (never ``FLEET-CHECK``, never closure-citable).
PROBE_VERDICT_PREFIX: Final = "FLEET-PROBE"


def render_probe_verdict(verdict: Verdict, *, test_filter: str) -> str:
    """Render a diagnostic probe verdict line (never ``FLEET-CHECK``).

    Args:
        verdict: Parsed transcript readings from :func:`fleet.core.verdict.judge`.
        test_filter: The targeted test filter that ran.

    Returns:
        One-line ``FLEET-PROBE ... diagnostic=yes`` summary naming the filter,
        commit, node, exit status, test counts, duration phases, and log path.
    """
    return (
        f"{PROBE_VERDICT_PREFIX} {verdict['job_id'][:8]} {verdict['project']} "
        f"tests={test_filter} sha={verdict['sha']} node={verdict['node']} "
        f"exit={verdict['exit_code']} diagnostic=yes counts={verdict['tests']} "
        f"ended={verdict['ended']} log={verdict['node']}:{verdict['log_path']} "
        f"run={verdict['run_id']} workers={verdict['workers']} "
        f"phases={verdict['phases']} registry={verdict['registry']}"
    )


__all__ = ["PROBE_VERDICT_PREFIX", "render_probe_verdict"]
