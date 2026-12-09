"""One poetry virtualenv per project, lock and interpreter on a node, shared run to run.

WHY (MCPs board task 1410260c). Every build keeps poetry's virtualenv in its
project (:data:`fleet.core.names.POETRY_IN_PROJECT`, MCPs board task
346abc45), inside a run directory the retire removes, so every check
installs its lock from nothing. For most projects that is seconds. For a
project whose lock pulls CUDA wheels it is the whole torch build:
MCPs/embed-api's ``make check`` installs torch 2.10.0+cu128 and the
nvidia-* wheels on every run, and journalctl on pendragon read 6.6 to 7.2 GB
written by each of four of its runs on 2026-11-28. The wheels came from
poetry's artifact store in the node's cache generation (each unit's network
traffic was about 1 MB), so the cost was unpacking them again. Beside two
other checks on pendragon, those pages pushed MCPs/repo-contracts' cached
reads to disk until a 30 s case timed out (fleet job c9d0eb72, MCPs board
task ac1d3248).

So a project declaring ``shared_venv`` runs its recipe with ``VIRTUAL_ENV``
naming a virtualenv in the node's current cache generation, under
:data:`VENVS_DIRECTORY`, in a directory of the project's own, named by a
digest of its ``poetry.lock``, its ``pyproject.toml`` and the real path of
the ``python3`` that builds it. Poetry uses an active virtualenv when the
project holds no ``.venv``, so a warm run installs only the project itself
and its path dependencies, whose recorded source paths moved with the run
directory.

WHY NOT A ``.venv`` LINK. Measured with poetry 2.4.2 on ziggurat on
2026-11-28: poetry builds a virtualenv through an in-project link, but it
writes the link's path, inside the run directory, into every console
script, so once that run is retired the next run's ``pytest`` names an
interpreter that is gone (exit 127). Through ``VIRTUAL_ENV`` the scripts
name the virtualenv's real path. A ``VIRTUAL_ENV`` naming no directory reads
to poetry as a broken virtualenv, and it builds one in the project instead,
so the build makes the virtualenv itself, without pip, which poetry does not
need and Debian's ``python3`` cannot seed, and marks it made last
(:data:`MADE_MARKER`): one a killed run left half made is made again.

ONE RUN AT A TIME. Each run holds an exclusive ``flock`` on ``<key>.lock``
beside the virtualenv from before it reads it until its build script ends,
so a second check of the same lock on the node waits for the first instead
of rewriting the editable installs the first is importing. The recipe runs
with the lock's descriptor closed (:func:`closes_lock`), so a process the
recipe leaves behind cannot hold the lock past the run.

THE GENERATION BOUNDS IT. The virtualenvs are inside the generation the run
reads, which :mod:`fleet.core.cache_generations` removes whole once no run
reads it, and each run removes every other virtualenv of its project that no
run holds, so a node keeps one per lock in use. The lock files stay, since
removing one a waiting run has opened would let a third run lock a new file
of the same name beside it.

THE INSTALL STEPS RUN WITHOUT IT, BUT THE SYNC RUNS INSIDE IT. ``VIRTUAL_ENV``
is exported after the project's declared install steps, which run maketools
at the tree's root, so they never see it. Its ``deps`` steps alone
(:data:`DEPS_PHASE`) run after it, under the lock, so the sync they declare
fills the virtualenv the recipe then reads, timed as their own phase and
outside the check's clock (MCPs board task e486b11b). Before, a cold
virtualenv was filled by the recipe's own install inside the clock:
MCPs/voice-call's check on sedona ran 411 s of its 300 s budget, 400 s of it
setting up torch 2.10.0+cu128 and the nvidia-* wheels and 10 s the suite
(fleet job 84376b52). A ``deps`` step run before the virtualenv is exported
would sync an in-project ``.venv`` the recipe never reads.
"""

from __future__ import annotations

from typing import Final

from fleet.contracts.source import InstallStep

#: The install phase a ``shared_venv`` project syncs its lock in, run inside
#: the shared virtualenv rather than before it.
DEPS_PHASE: Final = "deps"

#: Where the shared virtualenvs live, inside the run's cache generation.
VENVS_DIRECTORY: Final = "venvs"

#: The directory a project at the export's root keeps its virtualenvs in.
ROOT_PROJECT_DIRECTORY: Final = ".root"

#: The file written into a virtualenv once it is made, its absence meaning cold.
MADE_MARKER: Final = "fleet-made"

#: How many hex characters of the digest name a virtualenv.
KEY_LENGTH: Final = 16

#: The program that selects the interpreter a shared virtualenv is built from.
#: Reads ``[tool.poetry.dependencies].python`` (or ``[project].requires-python``)
#: from ``pyproject.toml``; when the constraint sets Python 3.14 as its floor
#: (``>=3.14``, ``^3.14``, ``==3.14``, ``~=3.14`` or ``~3.14``), prints
#: ``python3.14`` resolved on ``PATH`` (exiting non-zero by name if absent),
#: otherwise prints ``python3`` resolved on ``PATH``.
PYTHON_PROGRAM: Final = (
    "import re, shutil, sys, tomllib; "
    'doc = tomllib.loads(open(sys.argv[1], "rb").read().decode("utf-8")); '
    'spec = str(doc.get("tool", {}).get("poetry", {}).get("dependencies", {}).get("python") '
    'or doc.get("project", {}).get("requires-python") or ""); '
    'name = "python3.14" if re.search(r"(?:>=|\\^|==|~=|~)\\s*3\\.14\\b", spec) else "python3"; '
    "path = shutil.which(name); "
    'sys.exit(f"shared-venv: {name} not on PATH") if not path else print(path)'
)

#: The program that digests the lock, the project file and the interpreter.
#: It reads each file it is given, so a project without a lock fails the
#: build by name rather than naming a virtualenv after nothing.
KEY_PROGRAM: Final = (
    "import hashlib, os, sys; digest = hashlib.sha256(); "
    "[digest.update(open(path, 'rb').read()) for path in sys.argv[1:]]; "
    "digest.update(os.path.realpath(sys.executable).encode()); "
    f"print(digest.hexdigest()[:{KEY_LENGTH}])"
)

#: The file descriptor the run's lock is held on for the rest of the script.
LOCK_FD: Final = 9


def project_directory(path: str) -> str:
    """The directory under :data:`VENVS_DIRECTORY` a project's virtualenvs live in.

    Args:
        path: The project's directory inside the export, ``""`` for the root.

    Returns:
        The path itself, or :data:`ROOT_PROJECT_DIRECTORY` for the root.
    """
    return path or ROOT_PROJECT_DIRECTORY


def shared_venv_lines(*, recipe: str, path: str, log: str) -> tuple[str, ...]:
    """The lines that lock, make when cold, and activate a run's shared virtualenv.

    Run under the build script's ``set -eu`` once the tool cache's lines
    have set ``tool_cache`` and the install steps have run, and before the
    recipe.

    Args:
        recipe: The project's directory in the export, holding its
            ``poetry.lock`` and ``pyproject.toml``.
        path: The project's directory inside the export, which names the
            directory its virtualenvs live in.
        log: The run's transcript, told which virtualenv the run uses,
            whether it was there, and each other one removed.

    Returns:
        The POSIX ``sh`` lines.
    """
    return (
        f"venv_python=$(python3 -c '{PYTHON_PROGRAM}' '{recipe}/pyproject.toml')",
        f'venv_key=$("$venv_python" -c "{KEY_PROGRAM}" \'{recipe}/poetry.lock\' '
        f"'{recipe}/pyproject.toml')",
        f'venvs="$tool_cache/{VENVS_DIRECTORY}/{project_directory(path)}"',
        'mkdir -p "$venvs"',
        'shared_venv="$venvs/$venv_key"',
        f'exec {LOCK_FD}>"$shared_venv.lock"',
        f"flock {LOCK_FD}",
        f'if [ -e "$shared_venv/{MADE_MARKER}" ]; then',
        "    venv_state=warm",
        "else",
        "    venv_state=cold",
        '    rm -rf "$shared_venv"',
        '    "$venv_python" -m venv --without-pip "$shared_venv"',
        f'    : > "$shared_venv/{MADE_MARKER}"',
        "fi",
        'for held in "$venvs/"*.lock; do',
        '    if [ "$held" = "$shared_venv.lock" ] || [ ! -d "${held%.lock}" ]; then continue; fi',
        '    if flock -n "$held" rm -rf "${held%.lock}"; then',
        "        printf 'shared-venv: removed %s, which no run holds\\n' "
        f"\"${{held%.lock}}\" >> '{log}'",
        "    fi",
        "done",
        'VIRTUAL_ENV="$shared_venv"',
        "export VIRTUAL_ENV",
        f"printf 'shared-venv: %s %s\\n' \"$venv_state\" \"$shared_venv\" >> '{log}'",
    )


def install_order(
    install: tuple[InstallStep, ...], *, shared_venv: bool
) -> tuple[tuple[InstallStep, ...], tuple[InstallStep, ...]]:
    """Split a project's install steps around its shared virtualenv.

    Args:
        install: The project's declared install steps, in order.
        shared_venv: Whether the project declares ``shared_venv``.

    Returns:
        The steps run before the virtualenv is locked and exported, then
        those run inside it: a ``shared_venv`` project's :data:`DEPS_PHASE`
        steps, each in its declared order. Every step of any other project
        runs before.
    """
    inside = tuple(step for step in install if shared_venv and step["phase"] == DEPS_PHASE)
    return tuple(step for step in install if step not in inside), inside


def closes_lock(command: str) -> str:
    """The recipe's command with the run's lock descriptor closed for it.

    Args:
        command: The recipe's command line, rendered for ``sh``.

    Returns:
        The command with ``9>&-`` after it.
    """
    return f"{command} {LOCK_FD}>&-"


__all__ = [
    "DEPS_PHASE",
    "KEY_LENGTH",
    "KEY_PROGRAM",
    "LOCK_FD",
    "MADE_MARKER",
    "PYTHON_PROGRAM",
    "ROOT_PROJECT_DIRECTORY",
    "VENVS_DIRECTORY",
    "closes_lock",
    "install_order",
    "project_directory",
    "shared_venv_lines",
]
