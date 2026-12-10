"""The command-line entry point ``scripts/run.py`` hands its arguments to.

One command per Makefile recipe shape that used to need a shell. Each is a
named function over the package's modules; this file owns only the argument
parsing and the exit code, and prints a refusal as ``CODE: message`` so a
recipe's failure names its cause.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

from platform_core.error_codes_tooling import MaketoolsErrorCode
from platform_core.errors import AppError

from maketools import _test_hooks, workspace
from maketools.align_command import command_align
from maketools.budget_run import run_check_budget
from maketools.child_reaper import run_reaped
from maketools.concurrent_run import command_concurrent
from maketools.env_run import run_env
from maketools.guard_run import run_guard
from maketools.lift import drifted_lifts, read_lift_lock, refresh_lifts, upstream_commit
from maketools.makefile_banner_rule import lint_banners
from maketools.makefile_budget_rule import lint_budgets
from maketools.makefile_grammar import lint_grammar, render_violation
from maketools.makefile_mutation_rule import lint_mutations
from maketools.makefile_poetry_cache_rule import lint_poetry_caches
from maketools.makefile_poetry_lock_rule import lint_poetry_locks
from maketools.makefile_results_rule import lint_results
from maketools.mypy_results import command_mypy_results
from maketools.poetry_lock import check_lock, write_lock
from maketools.probe_run import run_probe
from maketools.reap import DEFAULT_OLDER_THAN_MINUTES, sweep_stale
from maketools.test_command import command_test
from maketools.venv_check import check_venv
from maketools.venvs import native_wheel, uv_venv_check, venv_embed, venv_exec

#: The flag that sets the sweep's minimum age.
OLDER_THAN_FLAG: Final[str] = "--older-than-minutes"

#: ``compose-up``'s flags.
GIT_COMMIT_FLAG: Final[str] = "--git-commit"
PROGRESS_FLAG: Final[str] = "--build-progress"

#: ``native-wheel``'s flags.
CRATE_FLAG: Final[str] = "--crate"
PACKAGE_FLAG: Final[str] = "--package"


def command_reaped(arguments: Sequence[str]) -> int:
    """Run the command under the shared orphan reaper with API's CLI error policy.

    Args:
        arguments: The executable and its arguments.

    Returns:
        The command's exit status.
    """
    return run_reaped(
        arguments,
        working_directory=Path.cwd(),
        environment=_test_hooks.environ(),
        usage_error=lambda message: AppError(MaketoolsErrorCode.USAGE, message),
    )


def command_venv_check(arguments: Sequence[str]) -> int:
    """``venv-check``: remove a stale ``.venv``.

    Args:
        arguments: None expected.

    Returns:
        0; the removal is a side effect, not a verdict.
    """
    require_no_arguments("venv-check", arguments)
    check_venv(Path.cwd())
    return 0


def command_probe(arguments: Sequence[str]) -> int:
    """``probe``: run targeted pytest node ids from ``TESTS`` without coverage.

    Args:
        arguments: None expected.

    Returns:
        The exit code of the sync or targeted pytest step.
    """
    return run_probe(arguments, working_directory=Path.cwd(), environment=_test_hooks.environ())


def command_lock_check(arguments: Sequence[str]) -> int:
    """``lock-check``: verify the package's committed lock, resolving nothing.

    Args:
        arguments: None expected.

    Returns:
        0 when the lock is current; a stale one is refused
        ``MAKETOOLS_LOCK_STALE`` (:func:`maketools.poetry_lock.check_lock`).
    """
    require_no_arguments("lock-check", arguments)
    check_lock(Path.cwd())
    return 0


def command_lock(arguments: Sequence[str]) -> int:
    """``lock``: resolve the package's lock and record its path dependencies.

    Args:
        arguments: None expected.

    Returns:
        ``poetry lock``'s status when it failed, else 0 once the written
        lock verifies (:func:`maketools.poetry_lock.write_lock`).
    """
    require_no_arguments("lock", arguments)
    return write_lock(Path.cwd())


def command_guard(arguments: Sequence[str]) -> int:
    """``guard``: run the package's guard shim when it has one.

    Args:
        arguments: None expected.

    Returns:
        The shim's exit status.
    """
    require_no_arguments("guard", arguments)
    return run_guard(Path.cwd())


def command_reap_stale(arguments: Sequence[str]) -> int:
    """``reap-stale [--older-than-minutes N]``: the standalone sweep.

    Args:
        arguments: The optional age flag and its value.

    Returns:
        1 when a target could not be killed, else 0.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` on any other argument.
    """
    older_than = DEFAULT_OLDER_THAN_MINUTES
    if list(arguments[:1]) == [OLDER_THAN_FLAG] and len(arguments) == 2:
        older_than = require_integer(OLDER_THAN_FLAG, arguments[1])
    elif arguments:
        raise AppError(
            MaketoolsErrorCode.USAGE,
            f"reap-stale takes only {OLDER_THAN_FLAG} N, got {list(arguments)}",
        )
    report = sweep_stale(Path.cwd(), older_than_minutes=older_than)
    return 1 if report["failed"] > 0 else 0


def command_lint_makefiles(arguments: Sequence[str]) -> int:
    """``lint-makefiles``: the grammar, banner, budget and poetry rules over every Makefile.

    Args:
        arguments: None expected.

    Returns:
        1 when any Makefile is outside the grammar, a ``check:`` target
        does not print the pass banner last or does not run under the
        five-minute budget, a recipe runs ``poetry install`` or ``sync``
        without ``--no-cache``, or a recipe runs ``poetry lock``, else 0.
    """
    require_no_arguments("lint-makefiles", arguments)
    repo_root = repository_root()
    examined, grammar_violations = lint_grammar(repo_root)
    violations = [
        *grammar_violations,
        *lint_banners(repo_root),
        *lint_budgets(repo_root),
        *lint_poetry_caches(repo_root),
        *lint_poetry_locks(repo_root),
        *lint_mutations(repo_root),
        *lint_results(repo_root),
    ]
    for violation in violations:
        _test_hooks.write_error(render_violation(violation, repo_root))
    if violations:
        _test_hooks.write_error(
            f"lint-makefiles: {len(violations)} violation(s) in {examined} tracked Makefile(s)"
        )
        return 1
    _test_hooks.write_line(
        f"lint-makefiles: {examined} tracked Makefile(s) in the portable grammar, "
        "every one beginning with the shell prologue and every check printing the pass banner "
        "under the five-minute budget, every poetry install and sync passing --no-cache, "
        "no recipe running poetry lock, and no verification target rewriting the tree"
    )
    return 0


def command_check_budget(arguments: Sequence[str]) -> int:
    """``check-budget``: run and time this package's ``_check-unbudgeted``.

    Args:
        arguments: None expected.

    Returns:
        The child make's exit code, or 3 when it passed past the five-minute
        budget (:mod:`maketools.budget_run`).
    """
    require_no_arguments("check-budget", arguments)
    package_directory = Path.cwd()
    package = package_directory.resolve().relative_to(repository_root()).as_posix()
    return run_check_budget(package_directory, package)


def command_lift_check(arguments: Sequence[str]) -> int:
    """``lift-check``: every lifted file against its pin in ``lift-lock.json``.

    Args:
        arguments: None expected.

    Returns:
        1 when any lifted file is missing or differs from its pin, else 0.
    """
    require_no_arguments("lift-check", arguments)
    package_root = Path.cwd()
    lock = read_lift_lock(package_root)
    drifted = drifted_lifts(package_root, lock)
    count = len(lock["entries"])
    for line in drifted:
        _test_hooks.write_error(line)
    if drifted:
        _test_hooks.write_error(
            f"lift-check: {len(drifted)} of {count} lifted file(s) differ from their pins"
        )
        return 1
    _test_hooks.write_line(
        f"lift-check: {count} of {count} lifted file(s) hold their pinned bytes from MCPs "
        f"({len({entry['revision'] for entry in lock['entries']})} source revisions)"
    )
    return 0


def command_lift_refresh(arguments: Sequence[str]) -> int:
    """``lift-refresh MCPS REVISION [PATH...]``: refresh the selected upstream files.

    Args:
        arguments: The checkout, revision and optional local lift paths.

    Returns:
        0 once every file is written and the lock re-pinned.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` unless checkout and revision are given.
    """
    if len(arguments) < 2:
        raise AppError(
            MaketoolsErrorCode.USAGE, f"lift-refresh takes MCPS REVISION, got {list(arguments)}"
        )
    mcps = Path(arguments[0])
    revision = upstream_commit(mcps, arguments[1])
    paths = arguments[2:]
    refreshed = refresh_lifts(Path.cwd(), mcps, revision, paths)
    count = len(set(paths)) if paths else len(refreshed["entries"])
    _test_hooks.write_line(
        f"lift-refresh: {count} lifted file(s) written from MCPs {revision} and pinned"
    )
    return 0


def command_env(arguments: Sequence[str]) -> int:
    """``env NAME=VALUE... [--draw NAME=LOW-HIGH] [--then "cmd"] -- argv...``.

    See :mod:`maketools.env_run`.

    Args:
        arguments: The assignments, the draws, the separator and the command.

    Returns:
        The command's status.
    """
    return run_env(arguments, Path.cwd())


def command_fan_out(arguments: Sequence[str]) -> int:
    """``fan-out TARGET PARENT...``: ``make TARGET`` in every package under the parents.

    Args:
        arguments: The target, then the parent directories.

    Returns:
        1 when any package failed, else 0.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` without a target and a parent.
    """
    if len(arguments) < 2:
        raise AppError(MaketoolsErrorCode.USAGE, "fan-out needs a target and at least one parent")
    return workspace.fan_out(arguments[0], [Path(p) for p in arguments[1:]], cwd=Path.cwd())


def command_compose_up(arguments: Sequence[str]) -> int:
    """``compose-up DIR [--git-commit] [--build-progress plain]``.

    Args:
        arguments: The service directory and its flags.

    Returns:
        compose's status.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` on a missing directory or a stray flag.
    """
    if not arguments:
        raise AppError(MaketoolsErrorCode.USAGE, "compose-up needs a service directory")
    git_commit = False
    progress = ""
    rest = list(arguments[1:])
    while rest:
        flag = rest.pop(0)
        if flag == GIT_COMMIT_FLAG:
            git_commit = True
        elif flag == PROGRESS_FLAG and rest:
            progress = rest.pop(0)
        else:
            raise AppError(MaketoolsErrorCode.USAGE, f"compose-up does not take {flag!r}")
    return workspace.compose_up(
        Path.cwd() / arguments[0], build_progress=progress, git_commit=git_commit
    )


def command_compose_down(arguments: Sequence[str]) -> int:
    """``compose-down DIR...``: ``docker compose down`` in each directory.

    Args:
        arguments: The service directories.

    Returns:
        The first non-zero status, or 0.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` without a directory.
    """
    if not arguments:
        raise AppError(MaketoolsErrorCode.USAGE, "compose-down needs at least one directory")
    return workspace.compose_down([Path.cwd() / d for d in arguments])


def command_hooks(arguments: Sequence[str]) -> int:
    """``hooks install|check``: this clone's ``core.hooksPath``.

    Args:
        arguments: The one word.

    Returns:
        The verdict.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` on anything else.
    """
    if list(arguments) == ["install"]:
        return workspace.hooks_install(Path.cwd())
    if list(arguments) == ["check"]:
        return workspace.hooks_check(Path.cwd())
    raise AppError(MaketoolsErrorCode.USAGE, f"hooks takes install or check, got {list(arguments)}")


def command_require_tool(arguments: Sequence[str]) -> int:
    """``require-tool NAME HINT``: refuse when NAME is not on the PATH.

    Args:
        arguments: The tool and the install hint.

    Returns:
        0 when found.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` without both words.
    """
    if len(arguments) != 2:
        raise AppError(MaketoolsErrorCode.USAGE, "require-tool needs NAME and HINT")
    workspace.require_tool(arguments[0], arguments[1])
    return 0


def command_uv_venv_check(arguments: Sequence[str]) -> int:
    """``uv-venv-check``: create or recreate a ``uv`` venv.

    Args:
        arguments: None expected.

    Returns:
        ``uv``'s status when it ran, else 0.
    """
    require_no_arguments("uv-venv-check", arguments)
    return uv_venv_check(Path.cwd())


def command_venv_exec(arguments: Sequence[str]) -> int:
    """``venv-exec NAME ARGS...``: run an executable from ``.venv``.

    Args:
        arguments: The executable and its arguments.

    Returns:
        Its status.
    """
    return venv_exec(Path.cwd(), arguments)


def command_venv_embed(arguments: Sequence[str]) -> int:
    """``venv-embed CMD ARGS...``: run a Python-embedding command against ``.venv``.

    Args:
        arguments: The command and its arguments.

    Returns:
        Its status.
    """
    return venv_embed(Path.cwd(), arguments)


def command_native_wheel(arguments: Sequence[str]) -> int:
    """``native-wheel --crate DIR --package NAME``: see :func:`maketools.venvs.native_wheel`.

    Args:
        arguments: The two flags and their values.

    Returns:
        pip's status when it ran, else 0.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` unless exactly both flags are given.
    """
    if len(arguments) != 4 or arguments[0] != CRATE_FLAG or arguments[2] != PACKAGE_FLAG:
        raise AppError(
            MaketoolsErrorCode.USAGE, f"native-wheel takes {CRATE_FLAG} DIR {PACKAGE_FLAG} NAME"
        )
    return native_wheel(Path.cwd(), crate=Path(arguments[1]), package=arguments[3])


def repository_root() -> Path:
    """The monorepo root, from this package's own location.

    Returns:
        ``tools/maketools/src/maketools/cli.py`` is four levels below it.
    """
    return Path(__file__).resolve().parents[4]


def require_no_arguments(command: str, arguments: Sequence[str]) -> None:
    """Refuse arguments a command does not take.

    Args:
        command: The command, for the message.
        arguments: What was passed.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` when any were.
    """
    if arguments:
        raise AppError(
            MaketoolsErrorCode.USAGE, f"{command} takes no arguments, got {list(arguments)}"
        )


def require_integer(flag: str, value: str) -> int:
    """Parse a flag's integer value.

    Args:
        flag: The flag, for the message.
        value: Its text.

    Returns:
        The integer.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` when it is not one.
    """
    if not value.isdigit():
        raise AppError(MaketoolsErrorCode.USAGE, f"{flag} needs an integer, got {value!r}")
    return int(value)


COMMANDS: Final[Mapping[str, Callable[[Sequence[str]], int]]] = {
    "reaped": command_reaped,
    "align": command_align,
    "venv-check": command_venv_check,
    "lock-check": command_lock_check,
    "lock": command_lock,
    "mypy-results": command_mypy_results,
    "guard": command_guard,
    "probe": command_probe,
    "test": command_test,
    "reap-stale": command_reap_stale,
    "lint-makefiles": command_lint_makefiles,
    "check-budget": command_check_budget,
    "concurrent": command_concurrent,
    "lift-check": command_lift_check,
    "lift-refresh": command_lift_refresh,
    "env": command_env,
    "fan-out": command_fan_out,
    "compose-up": command_compose_up,
    "compose-down": command_compose_down,
    "hooks": command_hooks,
    "require-tool": command_require_tool,
    "uv-venv-check": command_uv_venv_check,
    "venv-exec": command_venv_exec,
    "venv-embed": command_venv_embed,
    "native-wheel": command_native_wheel,
}


def dispatch(argv: Sequence[str]) -> int:
    """Route to a command.

    Args:
        argv: The command and its arguments.

    Returns:
        The command's exit status.

    Raises:
        AppError: ``MAKETOOLS_USAGE`` when no command or an unknown one was
            named.
    """
    if not argv:
        raise AppError(MaketoolsErrorCode.USAGE, f"a command is required: {sorted(COMMANDS)}")
    handler = COMMANDS.get(argv[0])
    if handler is None:
        raise AppError(
            MaketoolsErrorCode.USAGE, f"unknown command {argv[0]!r}; one of {sorted(COMMANDS)}"
        )
    return handler(argv[1:])


def main(argv: Sequence[str]) -> int:
    """Run a command and turn a refusal into an exit code.

    The one boundary: an :class:`AppError` becomes ``CODE: message`` on
    stderr and exit 1. Anything else propagates with its traceback, because
    an unexpected failure inside a build tool is a defect to read, not a
    message to tidy.

    Args:
        argv: The command and its arguments.

    Returns:
        The exit status.
    """
    try:
        return dispatch(argv)
    except AppError as refusal:
        _test_hooks.write_error(f"{refusal.code}: {refusal.message}")
        return 1


__all__ = [
    "COMMANDS",
    "CRATE_FLAG",
    "GIT_COMMIT_FLAG",
    "OLDER_THAN_FLAG",
    "PACKAGE_FLAG",
    "PROGRESS_FLAG",
    "command_check_budget",
    "command_compose_down",
    "command_compose_up",
    "command_env",
    "command_fan_out",
    "command_guard",
    "command_hooks",
    "command_lift_check",
    "command_lift_refresh",
    "command_lint_makefiles",
    "command_lock",
    "command_lock_check",
    "command_native_wheel",
    "command_probe",
    "command_reap_stale",
    "command_require_tool",
    "command_uv_venv_check",
    "command_venv_check",
    "command_venv_embed",
    "command_venv_exec",
    "dispatch",
    "main",
    "repository_root",
    "require_integer",
    "require_no_arguments",
]
