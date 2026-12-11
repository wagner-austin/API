"""Tests for :mod:`maketools.mutation.workers`, lifted from MCPs (MCPs task 134dcc2c).

Through :mod:`tests._mutation_world`, whose package is ``/pkg`` and whose
scratch directory is ``/scratch/run``.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from maketools.mutation.context import MutationErrorCode, MutationStepError, Ran
from maketools.mutation.workers import (
    Module,
    close_workers,
    further_workers,
    granted_workers,
    import_modules,
    open_workers,
    run_on,
)

from ._mutation_world import (
    ENVIRONMENT,
    PACKAGE,
    PYTHON,
    RUN_DIR,
    RUN_ENVIRONMENT,
    World,
    failed,
    ok,
)

SYS_PATH = "import sys; print('\\n'.join(sys.path))"
ORIGINS = (
    "import importlib.util, sys\n"
    "for name in sys.argv[1:]:\n"
    "    print(importlib.util.find_spec(name).origin)"
)
#: What lists every file and directory git ignores in the checkout, run at its root.
IGNORED = ["git", "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"]
#: What makes a copy's links to them, given the checkout, the copy and each path.
LINKS = (
    "import pathlib, sys\n"
    "checkout, copy = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
    "for name in sys.argv[3:]:\n"
    "    link = copy / name\n"
    "    link.parent.mkdir(parents=True, exist_ok=True)\n"
    "    link.symlink_to(checkout / name)\n"
)
#: The checkout's root as the package in its ``pkg`` reaches it, as git's prefix counts.
CHECKOUT = Path("/pkg/..")
#: An interpreter that imports the package from ``src`` through an editable install,
#: with the empty entry ``-c`` puts first and the package itself listed twice.
EDITABLE = "\n/pkg/src\n/usr/lib/python3.11\n/pkg/src/p/vendored\n/pkgs/other\n"
FILES = ["src/p/m.py", "src/p/__init__.py"]


@pytest.mark.parametrize(
    ("environment", "count"),
    [
        ({}, 1),
        ({"PYTEST_XDIST_AUTO_NUM_WORKERS": "4"}, 4),
        ({"PYTEST_XDIST_AUTO_NUM_WORKERS": "12"}, 12),
    ],
)
def test_the_grant_is_the_count_the_fleet_states_or_one(
    environment: dict[str, str], count: int
) -> None:
    assert granted_workers(environment) == count


@pytest.mark.parametrize("stated", ["0", "04", "-1", "+2", "two", "", "2 ", "auto"])
def test_a_grant_that_is_no_count_of_workers_is_refused(stated: str) -> None:
    with pytest.raises(MutationStepError) as raised:
        granted_workers({"PYTEST_XDIST_AUTO_NUM_WORKERS": stated})
    assert str(raised.value) == (
        f"MUTATION_WORKERS_UNREADABLE: PYTEST_XDIST_AUTO_NUM_WORKERS={stated!r} is no count of "
        "workers; the fleet states a check's grant there as a whole number from 1"
    )


def test_each_file_is_imported_from_the_deepest_entry_inside_the_package_that_holds_it() -> None:
    world = World(lambda argv: ok(EDITABLE), [])
    # Base sorts before __init__, and q/__init__ is a package's below another's.
    files = [*FILES, "src/p/Base.py", "src/p/q/__init__.py", "tests/helper.py"]
    assert import_modules(world.context(), files) == [
        Module(file="src/p/m.py", root=Path("src"), name="p.m"),
        Module(file="src/p/__init__.py", root=Path("src"), name="p"),
        Module(file="src/p/Base.py", root=Path("src"), name="p.Base"),
        Module(file="src/p/q/__init__.py", root=Path("src"), name="p.q"),
        # The empty entry is the package itself, where -c runs.
        Module(file="tests/helper.py", root=Path(), name="tests.helper"),
    ]
    assert world.calls == [([PYTHON, "-c", SYS_PATH], RUN_ENVIRONMENT)]
    assert world.cwds == [PACKAGE]


def test_a_file_no_entry_inside_the_package_holds_is_refused() -> None:
    world = World(lambda argv: ok("/usr/lib/python3.11\n/pkgs/other\n/pkg/src\n"), [])
    with pytest.raises(MutationStepError) as raised:
        import_modules(world.context(), ["src/p/m.py", "lib/q.py"])
    assert str(raised.value) == (
        f"MUTATION_WORKER_IMPORTS: no entry of {PYTHON}'s sys.path run in /pkg lies inside the "
        "package and holds lib/q.py, so a copy of the package cannot be made to import its own"
    )


def test_an_interpreter_that_fails_to_print_its_path_is_refused() -> None:
    world = World(lambda argv: failed(1, "no such interpreter"), [])
    with pytest.raises(MutationStepError) as raised:
        import_modules(world.context(), FILES)
    assert raised.value.code is MutationErrorCode.WORKER_IMPORTS


class Copies:
    """Answers for a package in the repository's ``pkg``, each copy importing its own sources."""

    def __init__(self) -> None:
        self.origins = 0

    def __call__(self, argv: list[str]) -> Ran:
        if argv[:2] == [PYTHON, "-c"] and argv[2] == SYS_PATH:
            return ok(EDITABLE)
        if argv[:3] == ["git", "rev-parse", "--show-prefix"]:
            return ok("pkg/\n")
        if argv[:2] == [PYTHON, "-c"]:
            self.origins += 1
            copy = f"/scratch/run/worker-{self.origins}/pkg/src/p"
            return ok(f"{copy}/m.py\n{copy}/__init__.py\n")
        return ok()


@pytest.mark.parametrize(("count", "copies"), [(1, []), (2, [1]), (4, [1, 2, 3])])
def test_the_further_workers_are_those_past_the_package_numbered_from_one(
    count: int, copies: list[int]
) -> None:
    assert list(further_workers(count)) == copies


def test_one_worker_is_the_package_itself_and_runs_nothing() -> None:
    world = World(Copies(), [])
    context = world.context()
    assert open_workers(context, 1, FILES) == [context]
    assert world.calls == []


def test_each_further_worker_is_a_detached_worktree_importing_its_own_sources() -> None:
    world = World(Copies(), [])
    context = world.context()._replace(environment={**ENVIRONMENT, "PYTHONPATH": "/extra"})
    workers = open_workers(context, 3, FILES)
    first, second = Path("/scratch/run/worker-1/pkg"), Path("/scratch/run/worker-2/pkg")
    assert workers[0] is context
    assert [worker.package_dir for worker in workers[1:]] == [first, second]
    assert [worker.environment["PYTHONPATH"] for worker in workers[1:]] == [
        f"{first}/src:/extra",
        f"{second}/src:/extra",
    ]
    assert workers[1]._replace(package_dir=PACKAGE, environment=context.environment) == context
    tree = ["git", "worktree", "add", "--detach", "--quiet"]
    assert world.argvs() == [
        [PYTHON, "-c", SYS_PATH],
        ["git", "rev-parse", "--show-prefix"],
        # The package holds no uncommitted change here, so no copy is given one.
        ["git", "diff", "--binary", "HEAD", "--", "."],
        # And its checkout holds nothing git ignores, so no copy links any.
        IGNORED,
        [*tree, "/scratch/run/worker-1", "HEAD"],
        [PYTHON, "-c", ORIGINS, "p.m", "p"],
        [*tree, "/scratch/run/worker-2", "HEAD"],
        [PYTHON, "-c", ORIGINS, "p.m", "p"],
    ]
    assert world.cwds == [PACKAGE, PACKAGE, PACKAGE, CHECKOUT, PACKAGE, first, PACKAGE, second]
    assert RUN_DIR / "package.diff" not in world.files
    origins_environment = world.calls[5][1]
    assert origins_environment["PYTHONPATH"] == f"{first}/src:/extra"
    assert origins_environment["PYTHONDONTWRITEBYTECODE"] == "1"


def test_a_copy_reads_each_inherited_path_entry_as_the_package_read_it() -> None:
    # coax-drone exports PYTHONPATH=$(FREECAD_LIB):../MCPs/mcp-shared-py/src:. (fleet job
    # 16359497); Python reads a relative or empty entry against the directory it runs in.
    world = World(Copies(), [])
    inherited = "/opt/freecad/lib:../shared/src:.:"
    context = world.context()._replace(environment={**ENVIRONMENT, "PYTHONPATH": inherited})
    workers = open_workers(context, 2, FILES)
    copy = Path("/scratch/run/worker-1/pkg")
    assert workers[1].environment["PYTHONPATH"] == (
        f"{copy}/src:/opt/freecad/lib:/pkg/../shared/src:/pkg:/pkg"
    )
    assert workers[0].environment["PYTHONPATH"] == inherited


def test_each_copy_is_given_the_packages_uncommitted_tracked_changes_before_it_imports() -> None:
    # As coax-drone's suite rewrites its tracked coverage report (fleet job beb39c55).
    change = "diff --git a/pkg/exports/coverage.json b/pkg/exports/coverage.json\n"
    copies = Copies()

    def answer(argv: list[str]) -> Ran:
        if argv[:2] == ["git", "diff"]:
            return ok(change)
        return copies(argv)

    world = World(answer, [])
    open_workers(world.context(), 3, FILES)
    patch = RUN_DIR / "package.diff"
    assert world.files[patch] == change
    applies = [index for index, argv in enumerate(world.argvs()) if argv[:2] == ["git", "apply"]]
    assert [world.argvs()[index] for index in applies] == [["git", "apply", str(patch)]] * 2
    # Each at its tree's root, which the diff's paths start from, right after the tree is made.
    assert [world.cwds[index] for index in applies] == [
        Path("/scratch/run/worker-1"),
        Path("/scratch/run/worker-2"),
    ]
    assert [world.argvs()[index - 1][:3] for index in applies] == [["git", "worktree", "add"]] * 2


#: What git ignores in the checkout: entries outside the package, one under a sibling whose
#: name the package's starts, entries inside the package, and husky's ``.husky/_``, which its
#: own .gitignore ignores whole, listed beside each of its files and a sibling sorting between
#: them (fleet job 9fbd29d7), the trailing NUL as git ends it.
LISTED = (
    ".env\0.husky/_/\0.husky/_-old\0.husky/_/.gitignore\0.husky/_/h/x\0node_modules/\0"
    "pkg/.venv/\0pkg/src/p/__pycache__/\0pkg-built/dist/\0other/dist/\0"
)


def test_each_copy_links_what_git_ignores_in_the_checkout_outside_the_package() -> None:
    # Fleet job 90dc1d86 (MCPs task 46c71003): session-audit's real-board tests read the
    # .env the fleet writes at the checkout's root, and a copy held none of it.
    copies = Copies()

    def answer(argv: list[str]) -> Ran:
        if argv == IGNORED:
            return ok(LISTED)
        if argv[2:3] == [LINKS]:
            return ok()
        return copies(argv)

    world = World(answer, [])
    workers = open_workers(world.context(), 3, FILES)
    linked = [".env", ".husky/_", ".husky/_-old", "node_modules", "pkg-built/dist", "other/dist"]
    links = [index for index, argv in enumerate(world.argvs()) if argv[2:3] == [LINKS]]
    assert [world.argvs()[index] for index in links] == [
        [PYTHON, "-c", LINKS, str(CHECKOUT), "/scratch/run/worker-1", *linked],
        [PYTHON, "-c", LINKS, str(CHECKOUT), "/scratch/run/worker-2", *linked],
    ]
    # The checkout is listed once, at its root, and each copy linked as soon as it is made,
    # by the package's interpreter writing no bytecode, before its derivation and imports.
    assert [world.cwds[index] for index, argv in enumerate(world.argvs()) if argv == IGNORED] == [
        CHECKOUT
    ]
    assert [world.argvs()[index - 1][:3] for index in links] == [["git", "worktree", "add"]] * 2
    assert [world.argvs()[index + 1][2] for index in links] == [ORIGINS] * 2
    assert [world.calls[index][1]["PYTHONDONTWRITEBYTECODE"] for index in links] == ["1"] * 2
    assert [worker.package_dir for worker in workers[1:]] == [
        Path("/scratch/run/worker-1/pkg"),
        Path("/scratch/run/worker-2/pkg"),
    ]


def test_a_package_that_is_its_checkout_links_nothing_whatever_git_ignores() -> None:
    def answer(argv: list[str]) -> Ran:
        if argv[:3] == ["git", "rev-parse", "--show-prefix"]:
            return ok("\n")
        if argv == IGNORED:
            return ok(".env\0.venv/\0")
        if argv[:2] == [PYTHON, "-c"] and argv[2] == ORIGINS:
            return ok("/scratch/run/worker-1/src/p/m.py\n/scratch/run/worker-1/src/p/__init__.py\n")
        return Copies()(argv)

    world = World(answer, [])
    open_workers(world.context(), 2, FILES)
    assert [argv for argv in world.argvs() if argv[2:3] == [LINKS]] == []
    assert [world.cwds[index] for index, argv in enumerate(world.argvs()) if argv == IGNORED] == [
        PACKAGE
    ]


def test_a_checkout_git_cannot_list_is_refused() -> None:
    def answer(argv: list[str]) -> Ran:
        if argv == IGNORED:
            return failed(128, "fatal: not a git repository")
        return Copies()(argv)

    world = World(answer, [])
    with pytest.raises(MutationStepError) as raised:
        open_workers(world.context(), 2, FILES)
    assert str(raised.value).startswith(
        "MUTATION_GIT_FAILED: git ls-files -z --others --ignored --exclude-standard --directory "
    )


def test_a_copy_that_cannot_link_its_checkout_is_refused() -> None:
    def answer(argv: list[str]) -> Ran:
        if argv == IGNORED:
            return ok(".env\0")
        if argv[2:3] == [LINKS]:
            return failed(1, "FileExistsError: [Errno 17] File exists")
        return Copies()(argv)

    world = World(answer, [])
    with pytest.raises(MutationStepError) as raised:
        open_workers(world.context(), 2, FILES)
    assert str(raised.value).startswith(f"MUTATION_CHECKOUT_UNLINKED: {PYTHON} -c ")
    assert str(raised.value).endswith("FileExistsError: [Errno 17] File exists")


def test_a_change_git_cannot_apply_to_a_copy_is_refused() -> None:
    def answer(argv: list[str]) -> Ran:
        if argv[:2] == ["git", "diff"]:
            return ok("diff --git a/x b/x\n")
        if argv[:2] == ["git", "apply"]:
            return failed(1, "error: patch failed")
        return Copies()(argv)

    world = World(answer, [])
    with pytest.raises(MutationStepError) as raised:
        open_workers(world.context(), 2, FILES)
    assert str(raised.value).startswith("MUTATION_GIT_FAILED: git apply /scratch/run/package.diff")


def test_a_copy_with_nothing_inherited_has_only_its_own_roots_on_its_path() -> None:
    world = World(Copies(), [])
    workers = open_workers(world.context(), 2, FILES)
    assert workers[1].environment == {**ENVIRONMENT, "PYTHONPATH": "/scratch/run/worker-1/pkg/src"}


def test_a_copy_that_imports_the_package_itself_is_refused() -> None:
    def answer(argv: list[str]) -> Ran:
        if argv[:2] == [PYTHON, "-c"] and argv[2] == ORIGINS:
            return ok("/pkg/src/p/m.py\n/pkg/src/p/__init__.py\n")
        return Copies()(argv)

    world = World(answer, [])
    with pytest.raises(MutationStepError) as raised:
        open_workers(world.context(), 2, FILES)
    assert str(raised.value) == (
        "MUTATION_WORKER_IMPORTS: the copy at /scratch/run/worker-1/pkg imports "
        "/pkg/src/p/m.py, /pkg/src/p/__init__.py where its own sources are "
        "/scratch/run/worker-1/pkg/src/p/m.py, /scratch/run/worker-1/pkg/src/p/__init__.py, "
        "so its mutants would reach no test"
    )


def test_a_copy_that_imports_an_installed_copy_is_refused() -> None:
    # An installed path sorts after the copy's own, so only inequality tells them apart.
    installed = "/usr/lib/python3.11/site-packages/p"

    def answer(argv: list[str]) -> Ran:
        if argv[:2] == [PYTHON, "-c"] and argv[2] == ORIGINS:
            return ok(f"{installed}/m.py\n{installed}/__init__.py\n")
        return Copies()(argv)

    world = World(answer, [])
    with pytest.raises(MutationStepError) as raised:
        open_workers(world.context(), 2, FILES)
    assert str(raised.value).startswith(
        f"MUTATION_WORKER_IMPORTS: the copy at /scratch/run/worker-1/pkg imports {installed}/m.py"
    )


def test_a_worktree_git_cannot_add_is_refused() -> None:
    def answer(argv: list[str]) -> Ran:
        if argv[:3] == ["git", "worktree", "add"]:
            return failed(128, "fatal: not a git repository")
        return Copies()(argv)

    world = World(answer, [])
    with pytest.raises(MutationStepError) as raised:
        open_workers(world.context(), 2, FILES)
    assert raised.value.code is MutationErrorCode.GIT_FAILED


def _listing(*trees: str) -> str:
    return "".join(f"worktree {tree}\nHEAD abc123\ndetached\n\n" for tree in trees)


class Listings:
    """Answers to ``git worktree list``, one listing per call, every other command succeeding."""

    def __init__(self, listings: list[str]) -> None:
        self.listings = listings

    def __call__(self, argv: list[str]) -> Ran:
        if argv[:3] == ["git", "worktree", "list"]:
            return ok(self.listings.pop(0))
        return ok()


def test_closing_removes_every_worktree_under_the_scratch_directory_and_no_other() -> None:
    before = _listing(
        "/repo", "/scratch/run/worker-1", "/scratch/runner/x", "/scratch/run/worker-2"
    )
    world = World(Listings([before, _listing("/repo", "/scratch/runner/x")]), [])
    close_workers(world.context())
    listing = ["git", "worktree", "list", "--porcelain"]
    assert world.argvs() == [
        listing,
        ["git", "worktree", "remove", "--force", "/scratch/run/worker-1"],
        ["git", "worktree", "remove", "--force", "/scratch/run/worker-2"],
        listing,
    ]
    assert set(world.cwds) == {PACKAGE}


def test_a_worktree_git_still_lists_once_removed_is_refused() -> None:
    before = _listing("/repo", "/scratch/run/worker-1", "/scratch/run/worker-2")
    world = World(Listings([before, _listing("/repo", "/scratch/run/worker-2")]), [])
    with pytest.raises(MutationStepError) as raised:
        close_workers(world.context())
    assert str(raised.value) == (
        "MUTATION_WORKER_TREES_LEFT: git still lists /scratch/run/worker-2 as worktrees after "
        "each was removed"
    )


def test_every_worker_runs_at_once_and_the_first_error_in_order_is_raised_once_all_return() -> None:
    started = threading.Barrier(3, timeout=10)
    ran: list[int] = []

    def work(worker: int) -> None:
        # Each waits for the other two, so the pool must run all three at once.
        started.wait()
        ran.append(worker)
        if worker > 1:
            raise ValueError(f"worker {worker}")

    with pytest.raises(ValueError, match=r"^worker 2$"):
        run_on([1, 2, 3], work)
    assert sorted(ran) == [1, 2, 3]


def test_workers_that_all_return_return() -> None:
    ran: list[int] = []
    run_on([1, 2], ran.append)
    assert sorted(ran) == [1, 2]
