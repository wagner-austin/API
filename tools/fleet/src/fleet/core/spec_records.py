"""The spec a claimed or running check runs under, kept beside the ledger.

WHY (MCPs board task 30ca8546). A check carrying its project's spec runs
under a plan no rolled registry holds (:mod:`fleet.core.spec_plans`), and
every record this runner keeps names a run's project by its name alone: a
host claim from the claim until its launch is handed off
(:mod:`fleet.core.host_claims`), a ledger row from the started row until
:func:`fleet.core.dispatch.finish` closes it. Each later reader -- the
gate charging what is launching, :func:`fleet.core.records.live_load`
charging what runs, a collect or a retire settling it -- needs that plan
again, on a later tick and maybe in the host's other runner. So the spec is
kept here for as long as a record names it: ``job-<job_id>.json`` beside a
host claim, ``run-<run_id>.json`` beside a live ledger row, each holding
the spec's text, and a reader asks here before it asks the registry.

Beside the ledger because every process of a host's runner reads one ledger
and one set of host claims, so each must read the same specs.
"""

from __future__ import annotations

import pathlib
from typing import Final

from platform_core.json_utils import load_json_str

from fleet.contracts.job_spec import JobSpec
from fleet.contracts.project import ProjectConfig, decode_project_config
from fleet.core import _test_hooks

#: The directory beside the ledger the specs are kept in.
RUN_SPECS_DIRECTORY: Final = "run-specs"


def beside(ledger: pathlib.Path) -> pathlib.Path:
    """The specs' directory for a ledger: the one place it is derived.

    Args:
        ledger: The ledger file.

    Returns:
        :data:`RUN_SPECS_DIRECTORY` in the ledger's directory.
    """
    return ledger.parent / RUN_SPECS_DIRECTORY


def job_holder(job_id: str) -> str:
    """The name a claimed job's spec is kept under, until its host claim goes.

    Args:
        job_id: The queue's job id.

    Returns:
        ``job-<job_id>``.
    """
    return f"job-{job_id}"


def run_holder(run_id: str) -> str:
    """The name a run's spec is kept under, until its ledger row closes.

    Args:
        run_id: The fleet ledger's run id.

    Returns:
        ``run-<run_id>``.
    """
    return f"run-{run_id}"


def _path(directory: pathlib.Path, holder: str) -> pathlib.Path:
    """Where one holder's spec is kept."""
    return directory / f"{holder}.json"


def keep(directory: pathlib.Path, holder: str, spec: JobSpec | None) -> None:
    """Keep a job's spec under a holder when it was claimed by one.

    Args:
        directory: :data:`RUN_SPECS_DIRECTORY` beside the ledger.
        holder: :func:`job_holder` or :func:`run_holder`.
        spec: The job's ``project_spec``, its text written whole; None keeps
            nothing, since a registered project's job is read from the
            registry.
    """
    if spec is not None:
        _test_hooks.write_text(_path(directory, holder), spec["text"])


def plan(directory: pathlib.Path, holder: str) -> ProjectConfig | None:
    """The plan a holder runs under, when it runs under a spec.

    Args:
        directory: :data:`RUN_SPECS_DIRECTORY` beside the ledger.
        holder: :func:`job_holder` or :func:`run_holder`.

    Returns:
        The kept spec's plan, or None when the holder's job takes its
        project from the registry.

    Raises:
        JSONTypeError: When a kept file is not a project; the runner wrote it
            from a spec its admission already decoded, so this is a damaged
            file, never a guess.
    """
    path = _path(directory, holder)
    if not _test_hooks.file_exists(path):
        return None
    return decode_project_config(load_json_str(_test_hooks.read_text(path)))


def drop(directory: pathlib.Path, holder: str) -> None:
    """Stop keeping a holder's spec once nothing names it.

    Args:
        directory: :data:`RUN_SPECS_DIRECTORY` beside the ledger.
        holder: :func:`job_holder` or :func:`run_holder`.
    """
    _path(directory, holder).unlink(missing_ok=True)


def drop_run(ledger: pathlib.Path, run_id: str) -> None:
    """Stop keeping a run's spec once its ledger row has closed.

    Called by :func:`fleet.core.dispatch.finish` after it writes the closing
    row, the one place every run's row closes, so no reader of a live row
    ever misses the plan it runs under.

    Args:
        ledger: The ledger file the row closed in.
        run_id: The run's id.
    """
    drop(beside(ledger), run_holder(run_id))


__all__ = [
    "RUN_SPECS_DIRECTORY",
    "beside",
    "drop",
    "drop_run",
    "job_holder",
    "keep",
    "plan",
    "run_holder",
]
