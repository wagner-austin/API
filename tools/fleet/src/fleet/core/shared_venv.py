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
need and Debian's ``python3`` cannot seed.

A VIRTUALENV IS WARM ONLY ONCE ITS LOCK IS IN IT (MCPs board task 1123a7e6).
The marker (:data:`FILLED_MARKER`) is written after the ``deps`` sync
succeeds (:data:`FILLED_LINE`), never when the virtualenv is made. Until
then it was written beside ``python -m venv``, so a run stopped mid-sync
left a virtualenv the next run read as warm: on loki, fleet job 63bf611a's
MCPs/doc-extract-api check read ``shared-venv: warm`` and spent 199 s of
its budget installing the cudnn, cublas, nccl and cusparselt wheels the
killed run before it had not reached. A virtualenv without the marker is
removed and made again, and the wheels the stopped sync fetched stay in the
generation's artifact store.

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
fills the virtualenv the recipe then reads, timed as their own phase
(MCPs board task e486b11b), inside the unit and so inside its budget. A
``deps`` step run before the virtualenv is exported would sync an
in-project ``.venv`` the recipe never reads.

A NEW LOCK IS FILLED BEFORE ITS CHECK EXISTS (MCPs board task 1123a7e6). A
cold virtualenv filled in the unit spends the budget on it:
MCPs/voice-call's check on sedona ran 411 s of its 300 s, 400 s of it
setting up torch 2.10.0+cu128 and the nvidia-* wheels (fleet job 84376b52),
and MCPs/doc-extract-api's first check of a cp314 lock on loki was stopped
in ``deps`` at 300 s still fetching them, at the 3.5 MB/s loki reads from
PyPI (log MCPs-doc-extract-api-loki-1796872287). So the node runner fills
the virtualenv for the job's lock before it takes the job's lease
(:mod:`fleet.core.venv_fill`), with the
same key and lock as the unit (:func:`fill_lines`), and the unit's ``deps``
steps find it warm and install only the project and its path dependencies.
"""

from __future__ import annotations

from typing import Final

from fleet.contracts.source import DEPS_PHASE, InstallStep

#: Where the shared virtualenvs live, inside the run's cache generation.
VENVS_DIRECTORY: Final = "venvs"

#: The directory a project at the export's root keeps its virtualenvs in.
ROOT_PROJECT_DIRECTORY: Final = ".root"

#: The file written into a virtualenv once its lock's sync succeeded, its
#: absence meaning cold. Not ``fleet-made``, the name of the marker written
#: when a virtualenv was only made, so every virtualenv that marker called
#: warm is filled again once.
FILLED_MARKER: Final = "fleet-filled"

#: The line that marks the run's virtualenv filled, run once its sync succeeded.
FILLED_LINE: Final = f': > "$shared_venv/{FILLED_MARKER}"'

#: What the fill adds to a ``deps`` step: install the lock alone, neither the
#: project, whose source the fill does not hold, nor its path dependencies,
#: which the unit's own ``deps`` step installs from the run's export.
#: Measured on lacrymal on 2026-12-10: MCPs/doc-extract-api's lock, from its
#: two files alone, filled 147 of the unit's 150 installs in 73 s, every
#: wheel already in the store.
FILL_FLAGS: Final = ("--no-root", "--no-directory")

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


def _key_lines(*, recipe: str, path: str) -> tuple[str, ...]:
    """The lines that name a lock's virtualenv, ``$shared_venv``, and its interpreter.

    The unit's lines and the fill's both open with these, so the virtualenv
    the fill makes is the one the unit reads.

    Args:
        recipe: The directory holding the project's ``poetry.lock`` and
            ``pyproject.toml``.
        path: The project's directory inside the export.

    Returns:
        The POSIX ``sh`` lines, which leave ``$venv_python``, ``$venvs`` and
        ``$shared_venv`` set.
    """
    return (
        f"venv_python=$(python3 -c '{PYTHON_PROGRAM}' '{recipe}/pyproject.toml')",
        f'venv_key=$("$venv_python" -c "{KEY_PROGRAM}" \'{recipe}/poetry.lock\' '
        f"'{recipe}/pyproject.toml')",
        f'venvs="$tool_cache/{VENVS_DIRECTORY}/{project_directory(path)}"',
        'mkdir -p "$venvs"',
        'shared_venv="$venvs/$venv_key"',
    )


#: The lines that take the virtualenv's lock for the rest of the script.
_LOCK_LINES: Final = (f'exec {LOCK_FD}>"$shared_venv.lock"', f"flock {LOCK_FD}")

#: The lines that make an empty virtualenv in place of whatever is there.
_MAKE_LINES: Final = (
    '    rm -rf "$shared_venv"',
    '    "$venv_python" -m venv --without-pip "$shared_venv"',
)


def shared_venv_lines(*, recipe: str, path: str, log: str) -> tuple[str, ...]:
    """The lines that lock, make when cold, and activate a run's shared virtualenv.

    Run under the build script's ``set -eu`` once the tool cache's lines
    have set ``tool_cache`` and the install steps have run, and before the
    recipe. A cold virtualenv is marked filled by :data:`FILLED_LINE` once
    the ``deps`` steps after these lines have succeeded.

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
        *_key_lines(recipe=recipe, path=path),
        *_LOCK_LINES,
        f'if [ -e "$shared_venv/{FILLED_MARKER}" ]; then',
        "    venv_state=warm",
        "else",
        "    venv_state=cold",
        *_MAKE_LINES,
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


def fill_lines(
    *, recipe: str, path: str, steps: tuple[InstallStep, ...], output: str
) -> tuple[str, ...]:
    """The lines that fill a lock's virtualenv before any check of it runs.

    Run at the root the steps name their project from, under ``set -eu``,
    once the tool cache's lines have set ``tool_cache`` and poetry's
    variables are exported. A filled virtualenv is left as it is, read
    without the lock first so a fill never waits on a check that holds it.
    Otherwise the lock is taken, as a run takes it, and the virtualenv is
    made and each step run inside it with :data:`FILL_FLAGS`, then marked
    filled. A step that fails prints its output's tail to standard error and
    exits 1, leaving the virtualenv unmarked.

    Args:
        recipe: The directory holding the project's ``poetry.lock`` and
            ``pyproject.toml``.
        path: The project's directory inside the export.
        steps: The project's ``deps`` steps, each a ``poetry ... install``.
        output: The file each step's output is written to.

    Returns:
        The POSIX ``sh`` lines, which leave ``$venv_state`` ``warm`` for a
        virtualenv filled before, ``filled`` for one these filled, and
        ``$shared_venv`` naming it.
    """
    synced: list[str] = []
    for step in steps:
        command = closes_lock(" ".join((*step["argv"], *FILL_FLAGS)))
        synced.extend(
            (
                f"        if ! {command} > '{output}' 2>&1; then",
                f"            printf 'shared-venv: %s failed:\\n' '{command}' >&2",
                f"            tail -n 40 '{output}' >&2",
                "            exit 1",
                "        fi",
            )
        )
    return (
        *_key_lines(recipe=recipe, path=path),
        f'if [ -e "$shared_venv/{FILLED_MARKER}" ]; then',
        "    venv_state=warm",
        "else",
        *(f"    {line}" for line in _LOCK_LINES),
        f'    if [ -e "$shared_venv/{FILLED_MARKER}" ]; then',
        "        venv_state=warm",
        "    else",
        "        venv_state=filled",
        *(f"    {line}" for line in _MAKE_LINES),
        '        VIRTUAL_ENV="$shared_venv"',
        "        export VIRTUAL_ENV",
        *synced,
        f"        {FILLED_LINE}",
        "    fi",
        "fi",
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
    "FILLED_LINE",
    "FILLED_MARKER",
    "FILL_FLAGS",
    "KEY_LENGTH",
    "KEY_PROGRAM",
    "LOCK_FD",
    "PYTHON_PROGRAM",
    "ROOT_PROJECT_DIRECTORY",
    "VENVS_DIRECTORY",
    "closes_lock",
    "fill_lines",
    "install_order",
    "project_directory",
    "shared_venv_lines",
]
