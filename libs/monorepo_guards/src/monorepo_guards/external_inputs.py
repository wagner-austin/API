"""Every path outside a checked package that the guard rules read.

WHY THIS EXISTS. Running the guards over one package is not a self-contained
act. :mod:`monorepo_guards.config_rules` scans every package manifest under
the category directories, because a package's own files cannot say whether
another package's manifest declares the same distribution, and every rule
reads the guard config from the monorepo root.

So a caller that assembles a PARTIAL tree and runs ``make check`` in it -- the
fleet dispatcher does exactly this, sending one project and its dependencies
to another machine -- has to know which outside paths to carry. Measured
2026-09-04: a dispatch that carried the project, its path dependencies and the
shared launcher directories failed on three ``*-declaration-unresolved``
violations because the modules declaring three literal sets had not travelled
with it. That rule and its sets left with the ML research archive on
2026-12-08 (tag ``archive/2026-12-08-ml-research``), since every set it
guarded belonged to the archived code; the manifests and the config remain.

That caller must not have to REDERIVE this list. A second copy of "what the
guards read" would drift towards carrying too little, and too little surfaces
as guard failures on a remote node that read as the project's fault. So the
rules' own package answers the question.

WHAT IS DELIBERATELY NOT HERE. Paths a rule reads from INSIDE the package
under check, which the caller has by definition.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

#: The directories package manifests are looked for under.
#:
#: The single home for this tuple, so a fourth category is added in one place
#: and both the scan and the fleet's staging pick it up.
CATEGORY_DIRECTORIES: Final[tuple[str, ...]] = ("services", "clients", "libs")

#: The document naming which rules run, read from the monorepo root.
GUARD_CONFIG_NAME: Final = "monorepo-guards.toml"


def external_inputs(monorepo_root: Path) -> tuple[Path, ...]:
    """Name every path outside a checked package that the rules read.

    Args:
        monorepo_root: Absolute path to the monorepo root.

    Returns:
        Absolute paths that exist, sorted and deduplicated: the guard config
        and every package manifest under :data:`CATEGORY_DIRECTORIES`. Only
        existing paths are returned, because the caller's use for this is
        deciding what to COPY and a name that resolves to nothing cannot be
        copied.
    """
    found: set[Path] = set()
    config = monorepo_root / GUARD_CONFIG_NAME
    if config.is_file():
        found.add(config)
    found.update(package_manifests(monorepo_root))
    return tuple(sorted(found))


def package_manifests(monorepo_root: Path) -> tuple[Path, ...]:
    """Find every package manifest the config rule scans.

    Args:
        monorepo_root: Absolute path to the monorepo root.

    Returns:
        Each existing ``<category>/<package>/pyproject.toml``, sorted.
    """
    found: list[Path] = []
    for category in CATEGORY_DIRECTORIES:
        directory = monorepo_root / category
        if not directory.is_dir():
            continue
        for package in sorted(directory.iterdir()):
            manifest = package / "pyproject.toml"
            if manifest.is_file():
                found.append(manifest)
    return tuple(found)


__all__ = [
    "CATEGORY_DIRECTORIES",
    "GUARD_CONFIG_NAME",
    "external_inputs",
    "package_manifests",
]
