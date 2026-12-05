"""Every commit this repository pushes names the board task it serves.

MCPs board task 691b0067, b6eb30c8's R8 and R7. The question is MCPs'
maketools commit-tasks and commit-message-tasks, tested there against the
board's answers. What only this repository can pin is that its hooks and
its deploy still ASK it, with nothing around the call that lets a commit, a
push or a deploy through: a hook that lost the line, or gained an
``if [ -z "$SKIP" ]`` around it, would pass every other check and stop
enforcing the rule. The files read are this repository's own root hooks
and Makefile, which ``hooks install`` points git at.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

#: The repository root: tools/maketools/tests/ is three levels below it.
ROOT: Final[Path] = Path(__file__).resolve().parents[3]

_VARIABLE: Final[re.Pattern[str]] = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)")


def _executable(path: str) -> list[str]:
    """A file's lines that are not comments.

    Args:
        path: Repository-relative path.

    Returns:
        Its executable lines, line endings removed.
    """
    text = (ROOT / path).read_text(encoding="utf-8")
    return [line for line in text.splitlines() if not line.lstrip().startswith("#")]


def _variables_read(lines: list[str]) -> list[str]:
    """Every shell variable the lines read.

    Args:
        lines: Executable lines.

    Returns:
        The distinct names, sorted.
    """
    return sorted({match.group(1) for line in lines for match in _VARIABLE.finditer(line)})


def test_the_deploy_asks_about_the_commit_it_ships_before_infra() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert (
        "\ncommit-tasks:\n\t$(PYTHON) .githooks/published_maketools.py "
        "commit-tasks ../MCPs . HEAD^!\n" in makefile
    )
    assert "\ninfra: commit-tasks executed services-executed\n" in makefile


def test_commit_msg_asks_before_the_commit_exists_reading_the_repository_and_its_python() -> None:
    lines = _executable(".githooks/commit-msg")
    assert (
        '"$HOOK_PYTHON" "$REPO/.githooks/published_maketools.py" commit-message-tasks '
        '"$REPO/../MCPs" "$1"'
    ) in lines
    assert "set -eu" in lines
    assert _variables_read(lines) == ["HOOK_PYTHON", "REPO"]


def test_commit_msg_runs_commit_message_tasks_without_retired_weakening_gate() -> None:
    # Operator streamlining ruling 2026-12-04 (MCPs f5827a80, API bca1e178):
    # test-claims and py-guard weakening were retired; commit-msg enforces
    # commit-message-tasks alone.
    launch = '"$HOOK_PYTHON" "$REPO/.githooks/published_maketools.py"'
    assert [line for line in _executable(".githooks/commit-msg") if line.strip()] == [
        "set -eu",
        'REPO="$(git rev-parse --show-toplevel)"',
        '. "$REPO/.githooks/python.sh"',
        f'{launch} commit-message-tasks "$REPO/../MCPs" "$1"',
    ]


def test_every_hook_launches_python_by_the_one_choice_python_sh_makes_before_it() -> None:
    # MCPs board task 6c0664bf: the hooks named `python`, which a Linux
    # session host does not have, so none could run there. The choice is
    # MCPs' .husky/run-at-head.sh's.
    assert [line for line in _executable(".githooks/python.sh") if line.strip()] == [
        "HOOK_PYTHON=python3",
    ]
    for hook in (".githooks/commit-msg", ".githooks/post-commit", ".githooks/pre-push"):
        lines = _executable(hook)
        sourced = lines.index('. "$REPO/.githooks/python.sh"')
        launch = '"$HOOK_PYTHON" "$REPO/.githooks/published_maketools.py"'
        launches = [index for index, line in enumerate(lines) if "published_maketools.py" in line]
        assert launches, hook
        assert all(index > sourced and launch in lines[index] for index in launches), hook


def test_published_maketools_runs_origin_main_reading_no_environment() -> None:
    text = (ROOT / ".githooks" / "published_maketools.py").read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines()]
    assert (
        lines.count(
            '("git", f"--git-dir={git_dir}", "rev-parse", "--verify", "origin/main^{commit}"),'
        )
        == 1
    )
    bootstrap_arguments = [
        '"git",',
        'f"--git-dir={git_dir}",',
        '"show",',
        'f"{revision}:packages/maketools/scripts/{name}",',
    ]
    start = lines.index('f"{revision}:packages/maketools/scripts/{name}",') - 3
    assert lines[start : start + len(bootstrap_arguments)] == bootstrap_arguments
    assert lines.count('for name in ("published.py", "export.py"):') == 1
    # Extraction belongs to the pinned shared bootstrap; this consumer
    # cannot introduce its own extraction or environment-dependent path.
    assert "tarfile" not in text
    assert "extractall" not in text
    launch = [
        "sys.executable,",
        '"-I",',
        '"-B",',
        '"-S",',
        'str(seed / "published.py"),',
        "git_dir,",
        "revision,",
        "*arguments,",
    ]
    start = lines.index("sys.executable,")
    assert lines[start : start + len(launch)] == launch
    # Nothing a caller sets can change which command runs or skip it.
    assert [word for word in ("environ", "getenv", "argv[0]") if word in text] == []


def test_pre_push_asks_first_over_each_range_and_reads_only_what_git_hands_it() -> None:
    text = (ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")
    start = text.index("# EVERY COMMIT NAMES ITS TASK")
    end = text.index("\ndone\n", start)
    stanza = [line for line in text[start:end].split("\n") if not line.lstrip().startswith("#")]
    assert (
        '        "$HOOK_PYTHON" "$REPO/.githooks/published_maketools.py" commit-tasks "$MCPS" '
        '"$REPO" "$ct_remote_sha..$ct_local_sha" < /dev/null'
    ) in stanza
    assert (
        '        "$HOOK_PYTHON" "$REPO/.githooks/published_maketools.py" commit-tasks "$MCPS" '
        '"$REPO" "$ct_local_sha" "^origin/main" < /dev/null'
    ) in stanza
    assert _variables_read(stanza) == [
        "HOOK_PYTHON",
        "MCPS",
        "PUSH_INPUT",
        "REPO",
        "ZERO",
        "ct_local_sha",
        "ct_remote_sha",
    ]
    # Before the GitHub check that ends a push to any other remote, so no
    # remote escapes it; only the mirror's own push ends earlier.
    assert start < text.index('case "$NWO" in')
    assert text.index("exit 0\nfi\n\n# Read git") < start


def test_pre_push_asks_push_wiki_pins_advisory_before_any_remote_check() -> None:
    """Operator streamlining ruling 2026-12-04 (MCPs f5827a80, API bca1e178):
    push-wiki-pins runs over every pushed ref as an advisory warning without
    blocking the push."""
    text = (ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")
    start = text.index("# NO PUSH LEAVES A WIKI PIN STALE")
    end = text.index("# PUBLISHED TIPS", start)
    stanza = [line for line in text[start:end].split("\n") if not line.lstrip().startswith("#")]
    call = (
        'if ! "$HOOK_PYTHON" "$REPO/.githooks/published_maketools.py" push-wiki-pins "$REPO" '
        "$PIN_UPDATES < /dev/null; then"
    )
    assert call in stanza
    assert '    PIN_UPDATES="$PIN_UPDATES $pin_local_sha:$pin_remote_sha:$pin_remote_ref"' in stanza
    assert _variables_read(stanza) == [
        "HOOK_PYTHON",
        "PIN_UPDATES",
        "PUSH_INPUT",
        "REPO",
        "pin_local_sha",
        "pin_remote_ref",
        "pin_remote_sha",
    ]
    assert "set -eu" in _executable(".githooks/pre-push")
    assert text.index("# EVERY COMMIT NAMES ITS TASK") < start < text.index('case "$NWO" in')
