"""What produced a comparison, recorded beside the comparison itself.

A ``comparison.json`` carries pass rates and p-values and nothing that says
which models, which decoding parameters, or which machine produced them. Read
six months later it is a set of numbers with no way back to the run, and the
first question anyone asks of a result -- what was it measured on -- has no
answer on the page that states it.

This module emits the workspace's ONE record shape for that,
:class:`platform_core.run_record.RunRecord`, rather than a second one local to
this package. A private shape is what stops a number here being read beside a
number from another experiment.

The generated files and the per-arm generation manifests are covered by the
record's payload digest rather than copied into it. That is what carries the
generation configuration: the manifests record what each arm did, the digest
pins their bytes, and two comparisons whose digests agree were computed over
identical inputs including identical decoding settings.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

from platform_core.comparability import RunFingerprint
from platform_core.determinism_record import UNPINNED_STACK, determinism_record
from platform_core.environment_record import (
    capture_host_record,
    capture_package_versions,
    installed_version,
    stdlib_host_probe,
)
from platform_core.run_record import Observation, RunRecord, run_record

from code_style_eval.contracts.outcomes import ComparisonReport

#: The libraries whose behaviour decides a guard-pass number, and the ONE
#: place that set is written.
#:
#: These are the checkers themselves, because a guard-pass rate is their
#: verdict: a ruff release that adds a rule moves the number without anything
#: about the models changing. ``platform-core`` is included because it decodes
#: the outcome records the comparison is computed from.
#:
#: The set is deliberately narrow. Recording every installed distribution
#: would make two runs differ over a dev-dependency bump that cannot reach a
#: verdict, and every spurious difference makes a real one harder to see.
SCORING_DISTRIBUTIONS: tuple[str, ...] = ("ruff", "mypy", "platform-core")

#: The corpus's own third-party imports, installed so mypy can RESOLVE them,
#: and the ONE place that set is written. It mirrors the optional
#: ``[tool.poetry.group.corpus]`` group in this package's pyproject.
#:
#: These belong in the fingerprint for the same reason the checkers do: they
#: decide a verdict. A generated file importing numpy is a typing failure when
#: numpy is absent and a passing file when it is present, without one token of
#: the model's output changing. A record that omitted them would let two runs
#: scored against different resolvable sets claim the same provenance, which
#: is precisely the defect just closed in Model-Trainer and cleargbm -- a
#: fingerprint that forgets the thing that moved the number.
#:
#: This makes the group REQUIRED for scoring rather than optional in practice:
#: ``installed_version`` raises on a distribution that is absent, so scoring
#: without ``poetry install --with corpus`` fails loudly instead of quietly
#: recording a narrower instrument than the one that ran. That is the intent.
#: An absence that a reader must infer is the failure mode being designed out.
#:
#: tensorflow is NOT here and is not installed. Its Linux py3.11 wheel installs
#: and imports cleanly (2.22.0 on the fleet node loki, 2026-12-05, MCPs board
#: task 1df8217f), but at 20 more distributions and about 2.3 GB, and no file
#: of the recorded runs imports it, so it would move the instrument for
#: nothing. It stays an unresolved import, reported as one.
CORPUS_DISTRIBUTIONS: tuple[str, ...] = (
    "aiohttp",
    "discord.py",
    "fastapi",
    "flask",
    "google-api-python-client",
    "httpx",
    "kaggle",
    "loguru",
    "mujoco",
    "numpy",
    "pandas",
    "pillow",
    "python-dotenv",
    "toml",
    "torch",
    "types-toml",
)

#: Name under which these numbers are comparable with each other.
EXPERIMENT = "code-style-guard-pass"


def _path_name(path: Path) -> str:
    """Return a path's final component, as a sort key.

    A named function rather than a lambda because the strict typing here
    rejects the untyped expression a lambda produces. Mirrors
    ``platform_core.run_record._observation_name``.

    Args:
        path: The path to key.

    Returns:
        The final component.
    """
    return path.name


def payload_digest(paths: Sequence[Path]) -> str:
    """Digest the files a comparison was computed from.

    Files are read in sorted order and each contributes its path name and its
    bytes, so a digest cannot collide across a rename or a reordering of the
    inputs.

    Args:
        paths: The files to cover, normally the two arms' outcome files and
            their generation manifests.

    Returns:
        A hex digest.

    Raises:
        ValueError: If no paths are given. A digest over nothing is a
            constant, and recording a constant as a payload digest would make
            every comparison look bit-identical to every other.
    """
    if not paths:
        raise ValueError("payload_digest needs at least one file to cover")
    digest = hashlib.sha256()
    for path in sorted(paths, key=_path_name):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


#: What a real scoring run records: the checkers AND everything the corpus
#: imports, because both decide verdicts.
FINGERPRINT_DISTRIBUTIONS: tuple[str, ...] = SCORING_DISTRIBUTIONS + CORPUS_DISTRIBUTIONS


def scoring_fingerprint(
    distributions: tuple[str, ...] = FINGERPRINT_DISTRIBUTIONS,
) -> RunFingerprint:
    """Capture what this machine contributed to the numbers.

    Three of the six axes are recorded as unknown rather than invented.
    Scoring runs the checkers on the CPU in the caller's own environment: it
    is not in an image, it does not touch the GPU, and it pins no numerical
    determinism. Per the workspace convention an empty digest is a value that
    differs from every known digest, not a wildcard, and an explicitly
    unpinned determinism record says nobody pinned one rather than leaving a
    reader to guess.

    The generation step DID use a GPU, and that is not lost: it is recorded in
    the per-arm generation manifests, which the payload digest covers.

    Naming the distributions is the CALLER's job, as it is in
    ``model_trainer.core.run_fingerprint``. A scoring run passes the default
    and therefore requires ``poetry install --with corpus``; a test that only
    checks the wiring passes a set it actually has. The alternative -- reading
    the set from a module constant with no way to override it -- makes the
    package's own ``make check`` depend on a ~2 GB optional group that
    ``poetry sync --with dev`` removes on every run.

    Args:
        distributions: The distributions whose versions decide a verdict here.

    Returns:
        The fingerprint.

    Raises:
        importlib.metadata.PackageNotFoundError: Propagated from
            ``installed_version`` when a named distribution is absent. Scoring
            against a narrower instrument than the record claims is the defect
            this refuses to commit quietly.
    """
    return RunFingerprint(
        image_digest="",
        gpu_model="",
        driver_version="",
        determinism=determinism_record(UNPINNED_STACK, {}),
        host=capture_host_record(stdlib_host_probe(os.cpu_count)),
        packages=capture_package_versions(distributions, installed_version),
    )


def verify_scoring_environment(distributions: tuple[str, ...] = FINGERPRINT_DISTRIBUTIONS) -> None:
    """Refuse to score unless the instrument is the one the record will claim.

    Scoring writes NO fingerprint -- only the comparison does -- so a venv
    missing the corpus group does not fail, it silently produces outcome files
    full of missing-stub verdicts about the sandbox rather than about the
    generated code. The refusal used to arrive at compare time, after the
    expensive part, and the outcomes on disk by then looked exactly like good
    ones.

    ``make check`` creates this state on every run: it invokes ``poetry sync
    --with dev``, and ``sync`` REMOVES an optional group. So the normal
    developer loop leaves the package unable to score at full fidelity, with
    nothing saying so.

    Calling this first turns a silently-wrong seven-minute run into a
    one-second refusal naming the distribution to install.

    Args:
        distributions: The distributions a run of this instrument requires.

    Raises:
        importlib.metadata.PackageNotFoundError: Propagated from
            ``installed_version`` when any is absent.
    """
    _ = capture_package_versions(distributions, installed_version)


def comparison_observations(report: ComparisonReport) -> tuple[Observation, ...]:
    """Name every number the comparison concluded.

    Counts travel beside rates deliberately. Three passes out of three and
    thirty out of thirty are both a rate of one, and only one of them is
    evidence, so a record carrying only the rate cannot be read.

    Args:
        report: The computed comparison.

    Returns:
        The observations, in any order; the record sorts them.
    """
    counts = report["counts"]
    return (
        Observation(name="shared_items", value=float(report["shared_items"])),
        Observation(name="baseline_pass_rate", value=report["baseline_pass_rate"]),
        Observation(name="candidate_pass_rate", value=report["candidate_pass_rate"]),
        Observation(name="both_passed", value=float(counts["both_passed"])),
        Observation(name="baseline_only", value=float(counts["baseline_only"])),
        Observation(name="candidate_only", value=float(counts["candidate_only"])),
        Observation(name="neither", value=float(counts["neither"])),
        Observation(name="net_improvement", value=float(report["net_improvement"])),
        Observation(name="mid_p", value=report["mid_p"]),
        Observation(name="exact_p", value=report["exact_p"]),
    )


def comparison_run_record(
    report: ComparisonReport,
    label: str,
    distributions: tuple[str, ...] = FINGERPRINT_DISTRIBUTIONS,
) -> RunRecord:
    """Build the record that belongs beside a comparison.

    TAKES THE DIGEST FROM THE REPORT rather than recomputing it from the
    paths. Two computations of one identity are two things that can disagree,
    and the one in the record is the copy a reader is least likely to have in
    front of them. The report is now the origin of that value and this record
    quotes it.

    Args:
        report: The computed comparison, carrying the digest of the outcome
            files it was built from.
        label: Which sweep this was, e.g. ``"sweep-v3-cap1536-reppen1.1"``.
        distributions: Passed through to :func:`scoring_fingerprint`.

    Returns:
        The record.

    Raises:
        ValueError: Propagated from :func:`run_record` when the label is
            empty.
    """
    return run_record(
        experiment=EXPERIMENT,
        label=label,
        fingerprint=scoring_fingerprint(distributions),
        observations=comparison_observations(report),
        payload_digest=report["payload_digest"],
    )


__all__ = [
    "CORPUS_DISTRIBUTIONS",
    "EXPERIMENT",
    "FINGERPRINT_DISTRIBUTIONS",
    "SCORING_DISTRIBUTIONS",
    "comparison_observations",
    "comparison_run_record",
    "payload_digest",
    "scoring_fingerprint",
    "verify_scoring_environment",
]
