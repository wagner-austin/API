"""The workers a step's trials run on, each in its own copy of the package (board task 134dcc2c).

WHY. A trial is one cosmic-ray process and one pytest process for each of a
mutant's test files, a few seconds each and mostly spent starting them, and
the step ran them one at a time. coax-drone's fleet job 60c214cf, granted 4
workers on sedona at a load of 12.6, made 1078 such runs in 3430 s while 3
of its workers sat idle, and stopped ``MUTATION_OVER_BOUND`` at 3602 s with
118 of its 973 mutants unrun; colossus had run the same change's 979 in
2544 s (fleet job 1616d110). The step now runs its trials on as many workers
as its check was granted. The fleet states the grant in
:data:`WORKERS_VARIABLE`, which the package's own suite reads for ``-n
auto``; with none stated the step has one worker, as it always had.

ONE COPY A WORKER. cosmic-ray mutates a file in place and every test run
imports the whole package, so two mutants cannot share a tree. The first
worker is the package itself, where the step always ran; each other worker
is a detached git worktree of ``HEAD`` in the run's scratch directory
(:func:`open_workers`), which :func:`close_workers` removes at the step's
end and verifies gone, refusing ``MUTATION_WORKER_TREES_LEFT``.

A COPY HOLDS THE PACKAGE'S TRACKED BYTES. A check may rewrite a tracked
file before the step runs: coax-drone's suite writes its coverage report to
the tracked ``exports/verification/coverage.json`` on every run (fleet job
beb39c55). So the package's uncommitted changes to its tracked files, ``git
diff --binary HEAD`` over the package, are applied to each copy, and a copy
tests the bytes the package itself holds. The changed sources are never
among them: the step refuses any that differs from ``HEAD``.

A COPY IMPORTS ITS OWN SOURCES. The package's interpreter may import the
package through an editable install whose path names the checkout, and a
mutant in a copy the tests never import would survive every test. So each
changed file's import root is read from that interpreter
(:func:`import_modules`): the deepest entry of its ``sys.path``, run in the
package, that holds the file. That is ``src`` under an editable install, and
the package itself for one whose tests import it from there. A copy's
environment puts the copy's own roots first on ``PYTHONPATH``, ahead of every
installed path. The entries the package inherited follow, each resolved
against the package's directory: Python reads a relative entry against the
directory it runs in, and coax-drone's ``../MCPs/mcp-shared-py/src`` named
nothing from a copy, so its pytest could not load the step's plugin (fleet
job 16359497). Before the copy's first trial, the step asks the copy's
interpreter where it finds each changed module, and refuses
``MUTATION_WORKER_IMPORTS`` for one found anywhere else.

A COPY SHARES WHAT ITS CHECKOUT IGNORES BESIDE THE PACKAGE (board task
46c71003). A worktree holds no file git ignores, and a package's tests may
read such files outside the package: session-audit's real-board tests read
the ``.env`` the fleet writes at the checkout's root and start the board
services built into other packages' ``dist``, so on worker 2 of fleet job
90dc1d86 their baseline failed for a missing ``.env`` after passing in the
suite. So each copy links every file and directory git ignores in the
checkout outside the package (:func:`_ignored_outside`), as the suite's own
xdist processes already share them; nothing inside the package is linked,
so a copy's sources, bytecode and derived files stay its own. Git's
``worktree remove`` and :func:`shutil.rmtree` both unlink a link without
following it, so removing a copy leaves the checkout's files whole.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, TypeVar

from .context import JsonT, MutationErrorCode, MutationStepError, StepContext, run_or_refuse
from .trials import run_environment

#: The variable the fleet states a check's granted workers in, which xdist reads for ``-n auto``.
WORKERS_VARIABLE = "PYTEST_XDIST_AUTO_NUM_WORKERS"

#: A count of workers: a whole number from 1, written without a sign or leading zero.
_COUNT = re.compile(r"[1-9][0-9]*")

#: What the package's interpreter prints of where it imports from, one entry a line.
_SYS_PATH = "import sys; print('\\n'.join(sys.path))"

#: What a copy's interpreter prints of where it finds each module named after it.
_ORIGINS = (
    "import importlib.util, sys\n"
    "for name in sys.argv[1:]:\n"
    "    print(importlib.util.find_spec(name).origin)"
)

#: What lists every file and directory git ignores in a checkout, run at its root: a
#: directory holding nothing else is one entry ending ``/``, and each ends with a NUL.
_IGNORED = ["git", "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"]

#: What links a copy to the checkout's ignored paths named after the checkout and the copy.
_LINKS = (
    "import pathlib, sys\n"
    "checkout, copy = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
    "for name in sys.argv[3:]:\n"
    "    link = copy / name\n"
    "    link.parent.mkdir(parents=True, exist_ok=True)\n"
    "    link.symlink_to(checkout / name)\n"
)

#: The type of what a pool's workers are.
Worker = TypeVar("Worker")


class Module(NamedTuple):
    """How the package's interpreter imports one changed file.

    Attributes:
        file: The file, relative to the package.
        root: The ``sys.path`` entry it is imported from, relative to the package.
        name: Its dotted module name under that root.
    """

    file: str
    root: Path
    name: str


def granted_workers(environment: Mapping[str, str]) -> int:
    """How many workers the step's check was granted.

    Args:
        environment: The step's environment.

    Returns:
        The count :data:`WORKERS_VARIABLE` states, or 1 when it states none.

    Raises:
        MutationStepError: ``MUTATION_WORKERS_UNREADABLE`` when it states
            anything but a whole number from 1.
    """
    stated = environment.get(WORKERS_VARIABLE)
    if stated is None:
        return 1
    if not _COUNT.fullmatch(stated):
        raise MutationStepError(
            MutationErrorCode.WORKERS_UNREADABLE,
            f"{WORKERS_VARIABLE}={stated!r} is no count of workers; the fleet states a check's "
            "grant there as a whole number from 1",
        )
    return int(stated)


def _module(file: str, root: Path) -> Module:
    """Name a changed file as imported from one root.

    Args:
        file: The file, relative to the package.
        root: The root it lies under, relative to the package.

    Returns:
        The file with its root and dotted name, a package's ``__init__``
        named as the package.
    """
    parts = Path(file).relative_to(root).with_suffix("").parts
    named = parts[:-1] if parts[-1] == "__init__" else parts
    return Module(file=file, root=root, name=".".join(named))


def import_modules(context: StepContext[JsonT], files: list[str]) -> list[Module]:
    """Where the package's interpreter imports each changed file from.

    Args:
        context: The run, in the package itself.
        files: The changed files, relative to the package.

    Returns:
        Each file under the deepest entry of the interpreter's ``sys.path``,
        run in the package, that holds it.

    Raises:
        MutationStepError: ``MUTATION_WORKER_IMPORTS`` when the interpreter
            fails, or when no entry inside the package holds a file, since a
            copy could then not be made to import its own.
    """
    imports = MutationErrorCode.WORKER_IMPORTS
    argv = [context.python, "-c", _SYS_PATH]
    printed = run_or_refuse(context, argv, run_environment(context), imports)
    entries = [context.package_dir / entry for entry in printed.splitlines()]
    inside = [
        entry.relative_to(context.package_dir)
        for entry in entries
        if entry.is_relative_to(context.package_dir)
    ]
    modules: list[Module] = []
    for file in files:
        holding = [root for root in inside if Path(file).is_relative_to(root)]
        if not holding:
            raise MutationStepError(
                imports,
                f"no entry of {context.python}'s sys.path run in {context.package_dir} lies "
                f"inside the package and holds {file}, so a copy of the package cannot be made "
                "to import its own",
            )
        modules.append(_module(file, max(holding, key=_depth)))
    return modules


def _depth(root: Path) -> int:
    """How deep a root lies in the package: the deepest holding a file is where it imports from.

    Args:
        root: The root, relative to the package.

    Returns:
        How many directories it names.
    """
    return len(root.parts)


def _copy(context: StepContext[JsonT], package: Path, modules: list[Module]) -> StepContext[JsonT]:
    """A worker in one copy of the package, proven to import that copy's sources.

    Args:
        context: The run, in the package itself.
        package: The package in the copy.
        modules: Each changed file's import (:func:`import_modules`).

    Returns:
        The run in the copy, the copy's roots first on its ``PYTHONPATH`` and
        then each inherited entry as the package read it, resolved against
        the package's directory.

    Raises:
        MutationStepError: ``MUTATION_WORKER_IMPORTS`` when the copy's
            interpreter fails, or finds a changed module anywhere but in
            the copy.
    """
    roots: dict[str, None] = {str(package / module.root): None for module in modules}
    inherited = context.environment.get("PYTHONPATH")
    # Python reads a relative or empty entry against the directory it runs in, which for a
    # copy is not the package: coax-drone's ../MCPs/mcp-shared-py/src (fleet job 16359497).
    entries = inherited.split(os.pathsep) if inherited else []
    path = os.pathsep.join([*roots, *(str(context.package_dir / entry) for entry in entries)])
    worker = context._replace(
        package_dir=package, environment={**context.environment, "PYTHONPATH": path}
    )
    argv = [context.python, "-c", _ORIGINS, *(module.name for module in modules)]
    imports = MutationErrorCode.WORKER_IMPORTS
    found = run_or_refuse(worker, argv, run_environment(worker), imports).splitlines()
    wanted = [str(package / module.file) for module in modules]
    if found != wanted:
        raise MutationStepError(
            imports,
            f"the copy at {package} imports {', '.join(found)} where its own sources are "
            f"{', '.join(wanted)}, so its mutants would reach no test",
        )
    return worker


def further_workers(count: int) -> range:
    """The workers past the package itself, each numbered as its copy is.

    A count is never below 1, so whether any worker needs a copy is asked
    of this range and never of a comparison or an arithmetic on the count:
    ``count > 1``, ``count != 1`` and ``count - 1`` agree with ``count ^ 1``
    or ``count >> 1`` on every count there is, and so leave equivalent
    mutants (fleet jobs d842a175 and 7d30b078).

    Args:
        count: How many workers, from 1.

    Returns:
        1 up to ``count``, empty for one worker.
    """
    return range(1, count)


def open_workers(
    context: StepContext[JsonT], count: int, files: list[str]
) -> list[StepContext[JsonT]]:
    """The workers the step's trials run on.

    Args:
        context: The run, in the package itself.
        count: How many.
        files: The changed files, relative to the package.

    Returns:
        The package itself first, then one detached worktree of ``HEAD`` for
        each further worker, under the run's scratch directory, holding the
        package's uncommitted changes to its tracked files and a link to
        each path git ignores in the checkout outside the package.

    Raises:
        MutationStepError: ``MUTATION_GIT_FAILED`` when git cannot list the
            checkout or make a copy, ``MUTATION_CHECKOUT_UNLINKED`` when a
            copy cannot be linked, and the refusals of :func:`import_modules`
            and :func:`_copy`.
    """
    further = further_workers(count)
    if not further:
        return [context]
    modules = import_modules(context, files)
    git = MutationErrorCode.GIT_FAILED
    prefix = run_or_refuse(context, ["git", "rev-parse", "--show-prefix"], context.environment, git)
    argv = ["git", "diff", "--binary", "HEAD", "--", "."]
    uncommitted = run_or_refuse(context, argv, context.environment, git)
    patch = context.run_dir / "package.diff"
    if uncommitted:
        context.hooks.write_text(patch, uncommitted)
    checkout = context.package_dir.joinpath(*[".."] * len(Path(prefix.strip()).parts))
    shared = _ignored_outside(context._replace(package_dir=checkout), prefix.strip())
    workers = [context]
    for index in further:
        tree = context.run_dir / f"worker-{index}"
        argv = ["git", "worktree", "add", "--detach", "--quiet", str(tree), "HEAD"]
        run_or_refuse(context, argv, context.environment, git)
        if uncommitted:
            # The diff names paths from the repository's root, where the copy's tree is.
            root = context._replace(package_dir=tree)
            run_or_refuse(root, ["git", "apply", str(patch)], context.environment, git)
        if shared:
            argv = [context.python, "-c", _LINKS, str(checkout), str(tree), *shared]
            unlinked = MutationErrorCode.CHECKOUT_UNLINKED
            run_or_refuse(context, argv, run_environment(context), unlinked)
        workers.append(_copy(context, tree / prefix.strip(), modules))
    return workers


def _ignored_outside(checkout: StepContext[JsonT], prefix: str) -> list[str]:
    """What git ignores in the checkout outside the package, which each copy links.

    Args:
        checkout: The run, at the checkout's root.
        prefix: The package's path from that root, as git prints it, ending
            ``/``; empty when the package is the whole checkout.

    Returns:
        Each ignored file, and each directory holding only ignored files,
        relative to the root, git's order kept; none inside the package,
        and none inside another, since linking that directory shares it.
        Git lists a directory its own ``.gitignore`` ignores whole, as
        husky's ``.husky/_``, beside each file in it: fleet job 9fbd29d7
        linked ``.husky/_`` and then found its ``.gitignore`` already there.

    Raises:
        MutationStepError: ``MUTATION_GIT_FAILED`` when git cannot list them.
    """
    code = MutationErrorCode.GIT_FAILED
    listed = run_or_refuse(checkout, _IGNORED, checkout.environment, code)
    paths = [entry.removesuffix("/") for entry in listed.split("\0") if entry]
    outside = {path for path in paths if not path.startswith(prefix)}
    return [
        path
        for path in paths
        if path in outside and not any(str(above) in outside for above in Path(path).parents)
    ]


def _trees(context: StepContext[JsonT]) -> list[str]:
    """The git worktrees under the run's scratch directory.

    Args:
        context: The run, in the package itself.

    Returns:
        Each one's path, as ``git worktree list`` prints it.
    """
    argv = ["git", "worktree", "list", "--porcelain"]
    listed = run_or_refuse(context, argv, context.environment, MutationErrorCode.GIT_FAILED)
    paths = [
        line.removeprefix("worktree ")
        for line in listed.splitlines()
        if line.startswith("worktree ")
    ]
    return [path for path in paths if Path(path).is_relative_to(context.run_dir)]


def close_workers(context: StepContext[JsonT]) -> None:
    """Remove every worker's copy and verify git keeps none.

    Args:
        context: The run, in the package itself.

    Raises:
        MutationStepError: ``MUTATION_GIT_FAILED`` when git cannot list or
            remove a copy, and ``MUTATION_WORKER_TREES_LEFT`` naming each copy
            git still lists once each was removed.
    """
    for tree in _trees(context):
        argv = ["git", "worktree", "remove", "--force", tree]
        run_or_refuse(context, argv, context.environment, MutationErrorCode.GIT_FAILED)
    left = _trees(context)
    if left:
        raise MutationStepError(
            MutationErrorCode.WORKER_TREES_LEFT,
            f"git still lists {', '.join(left)} as worktrees after each was removed",
        )


def run_on[Worker](workers: list[Worker], work: Callable[[Worker], None]) -> None:
    """Run ``work`` once on each worker, each in its own thread, until all return.

    Args:
        workers: The workers.
        work: What each does.

    Raises:
        Exception: The first worker's error, in the workers' order, once
            every worker has returned.
    """
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        futures = [pool.submit(work, worker) for worker in workers]
    for future in futures:
        future.result()


__all__ = [
    "WORKERS_VARIABLE",
    "Module",
    "close_workers",
    "further_workers",
    "granted_workers",
    "import_modules",
    "open_workers",
    "run_on",
]
