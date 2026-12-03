"""Shared fakes and the hook reset that keeps tests independent.

Every fake implements the same Protocol the production binding does and
RECORDS what it was asked, so an assertion is about the commands this
package builds and the processes it kills rather than about a patching
library. Nothing here patches anything: the hooks in
:mod:`maketools._test_hooks` are module-level names, and the ``world``
fixture rebinds them for one test and restores the defaults afterwards.

HOOKS ARE RESET AFTER EVERY TEST. A rebinding that leaked would produce a
test that fails only when it runs after a specific other one, and
``-n auto`` reorders freely, so the symptom would be an intermittent
failure whose cause is invisible in the failing test.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import TypedDict

import pytest

from maketools import _test_hooks, process_tree_stop
from maketools.check_deadline import TimerHandle
from maketools.commands import CommandResult
from maketools.processes import ProcessRow

#: The deploy cases bound to a rootless execution daemon (board task 465689f5).
pytest_plugins = ("tests._host", "tests._deadline_subreaper")


class RecordedTimer:
    """A timer whose action a test fires explicitly, with cancellation recorded."""

    def __init__(self, seconds: float, action: Callable[[], None]) -> None:
        self.seconds = seconds
        self.action = action
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class InheritingCall(TypedDict):
    """One recorded :func:`maketools._test_hooks.run_inheriting` call.

    Attributes:
        argv: The command.
        cwd: Its directory.
        env: Its environment.
        new_session: Whether a new session was asked for.
        timeout_seconds: The wall the caller bounded the child with,
            recorded so a case can assert which bound a command got rather
            than only that some bound exists.
    """

    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    new_session: bool
    timeout_seconds: int


class AnsweringCall(TypedDict):
    """One recorded :func:`maketools._test_hooks.run_answering` call.

    Attributes:
        argv: The command.
        cwd: Its directory.
        env: Its environment.
        timeout_seconds: The wall the caller bounded it with.
    """

    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    timeout_seconds: int


def ok(stdout: str) -> CommandResult:
    """A successful captured result.

    Args:
        stdout: What it printed.

    Returns:
        The result.
    """
    return CommandResult(returncode=0, stdout=stdout, stderr="")


def failed(returncode: int, stderr: str) -> CommandResult:
    """A failed captured result.

    Args:
        returncode: The status.
        stderr: What it complained.

    Returns:
        The result.
    """
    return CommandResult(returncode=returncode, stdout="", stderr=stderr)


#: An API package's coverage declaration (``libs/platform_core``'s), which the
#: mutation step reads its sources from (MCPs board task 9c456c33).
PACKAGE_PYPROJECT = '[tool.coverage.run]\nsource = ["src", "scripts"]\nomit = []\nbranch = true\n'

#: The step's one line over that package for a commit adding no source line
#: against the merge base ``abc123``.
NOT_APPLICABLE = (
    "mutation: not applicable: 0 lines added to the sources pyproject.toml [tool.coverage.run] "
    "names (src, scripts) against origin/main (merge base abc123), so 0 mutants were made"
)


def write_package_pyproject(package: Path) -> None:
    """Give a test's package directory the coverage declaration every API package has.

    Args:
        package: The directory standing in for the package.
    """
    (package / "pyproject.toml").write_text(PACKAGE_PYPROJECT, encoding="utf-8")


def row(
    pid: int,
    parent_pid: int,
    name: str = "python3",
    command_line: str = "python -m pytest",
    *,
    executable: str = "",
    created_unix: float = 0.0,
    cpu_seconds: float = 0.0,
    commit_mb: float = 100.0,
) -> ProcessRow:
    """A process row with defaults that read as a pytest process.

    Args:
        pid: The pid.
        parent_pid: The parent.
        name: The executable name.
        command_line: The command line.
        executable: The executable path.
        created_unix: Start time.
        cpu_seconds: CPU so far.
        commit_mb: Commit.

    Returns:
        The row.
    """
    return ProcessRow(
        pid=pid,
        parent_pid=parent_pid,
        name=name,
        command_line=command_line,
        executable=executable,
        created_unix=created_unix,
        cpu_seconds=cpu_seconds,
        commit_mb=commit_mb,
    )


class World:
    """Every hook, faked and recording.

    Attributes:
        inheriting_calls: Every ``run_inheriting`` call.
        inheriting_code: What ``run_inheriting`` returns.
        capturing_answers: ``run_capturing`` answers, by argv.
        captured: Every ``run_capturing`` argv, in order.
        now_value: What the clock answers.
        slept: Every ``sleep`` duration.
        lines: Every stdout line.
        errors: Every stderr line.
        environment: What ``environ`` answers.
        tables: Process snapshots, consumed one per ``process_table`` call;
            the last one repeats.
        killed: Every pid ``kill`` received.
        refuse_kill: Pids ``kill`` raises ``OSError`` for.
        alive: Pids ``process_alive`` answers True for.
        removed_trees: Every ``remove_tree`` path.
        removed_files: Every ``remove_file`` path.
        pid: What ``process_id`` answers.
        token_value: What ``token`` answers.
        tracked: What ``tracked_files`` answers.
    """

    def __init__(self) -> None:
        """Start with a quiet world."""
        self.inheriting_calls: list[InheritingCall] = []
        self.inheriting_code = 0
        self.inheriting_codes: list[int] = []
        self.capturing_answers: dict[tuple[str, ...], CommandResult] = {}
        self.captured: list[tuple[str, ...]] = []
        self.now_value = 1_000_000.0
        self.timers: list[RecordedTimer] = []
        self.subreapers = 0
        self.stops = 0
        self.tree_stop = process_tree_stop.TreeStop(stopped=0, survivors=())
        self.slept: list[float] = []
        self.lines: list[str] = []
        self.errors: list[str] = []
        self.environment: dict[str, str] = {"PATH": "/bin"}
        self.tables: list[list[ProcessRow]] = [[]]
        self.killed: list[int] = []
        self.refuse_kill: set[int] = set()
        self.alive: set[int] = set()
        self.removed_trees: list[Path] = []
        self.removed_files: list[Path] = []
        self.pid = 4242
        self.token_value = "deadbeef"
        self.drawn = 27777
        self.draws: list[tuple[int, int]] = []
        self.tracked: list[Path] = []
        self.answering_calls: list[AnsweringCall] = []
        self.answer: Callable[[tuple[str, ...]], CommandResult] = self.unscripted

    def unscripted(self, argv: tuple[str, ...]) -> CommandResult:
        """Refuse a ``run_answering`` command no test scripted.

        Args:
            argv: The command.

        Raises:
            AssertionError: Always, naming it.
        """
        raise AssertionError(f"no scripted answer for {argv}")

    def run_answering(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_seconds: int,
    ) -> CommandResult:
        self.answering_calls.append(
            AnsweringCall(argv=tuple(argv), cwd=cwd, env=dict(env), timeout_seconds=timeout_seconds)
        )
        return self.answer(tuple(argv))

    def run_inheriting(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        new_session: bool,
        timeout_seconds: int,
    ) -> int:
        self.inheriting_calls.append(
            InheritingCall(
                argv=tuple(argv),
                cwd=cwd,
                env=dict(env),
                new_session=new_session,
                timeout_seconds=timeout_seconds,
            )
        )
        if self.inheriting_codes:
            return self.inheriting_codes.pop(0)
        return self.inheriting_code

    def run_capturing(self, argv: Sequence[str], *, cwd: Path) -> CommandResult:
        key = tuple(argv)
        self.captured.append(key)
        if key not in self.capturing_answers:
            raise AssertionError(f"no scripted answer for {key} in {cwd}")
        return self.capturing_answers[key]

    def now(self) -> float:
        return self.now_value

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)

    def write_line(self, line: str) -> None:
        self.lines.append(line)

    def write_error(self, line: str) -> None:
        self.errors.append(line)

    def environ(self) -> dict[str, str]:
        return dict(self.environment)

    def process_table(self) -> Sequence[ProcessRow]:
        if len(self.tables) > 1:
            return self.tables.pop(0)
        return self.tables[0]

    def kill(self, pid: int) -> None:
        self.killed.append(pid)
        if pid in self.refuse_kill:
            raise OSError(f"refused to kill {pid}")

    def process_alive(self, pid: int) -> bool:
        return pid in self.alive

    def remove_tree(self, path: Path) -> None:
        self.removed_trees.append(path)

    def remove_file(self, path: Path) -> None:
        self.removed_files.append(path)
        path.unlink()

    def process_id(self) -> int:
        return self.pid

    def token(self) -> str:
        return self.token_value

    def draw(self, low: int, high: int) -> int:
        self.draws.append((low, high))
        return self.drawn

    def tracked_files(self, repo_root: Path, pathspec: str) -> Sequence[Path]:
        return [repo_root / path for path in self.tracked]

    def arm_timer(self, seconds: float, action: Callable[[], None]) -> TimerHandle:
        timer = RecordedTimer(seconds, action)
        self.timers.append(timer)
        return timer

    def become_subreaper(self) -> None:
        self.subreapers += 1

    def stop_descendants(self) -> process_tree_stop.TreeStop:
        self.stops += 1
        return self.tree_stop

    def bind(self) -> None:
        """Point every hook at this world."""
        _test_hooks.run_inheriting = self.run_inheriting
        _test_hooks.run_capturing = self.run_capturing
        _test_hooks.run_answering = self.run_answering
        _test_hooks.now = self.now
        _test_hooks.arm_timer = self.arm_timer
        _test_hooks.become_subreaper = self.become_subreaper
        _test_hooks.stop_descendants = self.stop_descendants
        _test_hooks.sleep = self.sleep
        _test_hooks.write_line = self.write_line
        _test_hooks.write_error = self.write_error
        _test_hooks.environ = self.environ
        _test_hooks.process_table = self.process_table
        _test_hooks.kill = self.kill
        _test_hooks.process_alive = self.process_alive
        _test_hooks.remove_tree = self.remove_tree
        _test_hooks.remove_file = self.remove_file
        _test_hooks.process_id = self.process_id
        _test_hooks.token = self.token
        _test_hooks.draw = self.draw
        _test_hooks.tracked_files = self.tracked_files


def restore_defaults() -> None:
    """Point every hook back at its real implementation."""
    _test_hooks.run_inheriting = _test_hooks._default_run_inheriting
    _test_hooks.run_capturing = _test_hooks._default_run_capturing
    _test_hooks.run_answering = _test_hooks._default_run_answering
    _test_hooks.run_concurrently = _test_hooks._default_run_concurrently
    _test_hooks.now = _test_hooks._default_now
    _test_hooks.arm_timer = _test_hooks._default_arm_timer
    _test_hooks.become_subreaper = process_tree_stop.become_subreaper
    _test_hooks.stop_descendants = process_tree_stop.stop_descendants
    _test_hooks.sleep = _test_hooks._default_sleep
    _test_hooks.write_line = _test_hooks._default_write_line
    _test_hooks.write_error = _test_hooks._default_write_error
    _test_hooks.environ = _test_hooks._default_environ
    _test_hooks.process_table = _test_hooks._default_process_table
    _test_hooks.kill = _test_hooks._default_kill
    _test_hooks.process_alive = _test_hooks._default_process_alive
    _test_hooks.remove_tree = _test_hooks._default_remove_tree
    _test_hooks.remove_file = _test_hooks._default_remove_file
    _test_hooks.process_id = _test_hooks._default_process_id
    _test_hooks.token = _test_hooks._default_token
    _test_hooks.draw = _test_hooks._default_draw
    _test_hooks.tracked_files = _test_hooks._default_tracked_files


@pytest.fixture()
def world() -> Generator[World, None, None]:
    """A recording world bound for the test's duration."""
    fake = World()
    fake.bind()
    yield fake
    restore_defaults()
