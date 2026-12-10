"""The rule that verification targets never rewrite the tree they verify.

MCPs board task 9bfcb432: API Makefiles ran ``ruff check . --fix`` and
``ruff format .`` inside ``lint:``, so fleet ``make check`` silently rewrote
unformatted files in the staged tree and passed while GitHub CI's
``git diff --exit-code`` step failed on the exact same commit.

WHAT THE RULE HOLDS. Every recipe line reachable from a verification root
(``check``, ``_check-unbudgeted``, ``lint``, ``test``) runs ruff in read-only
check mode: never ``ruff check --fix`` and never ``ruff format`` without
``--check``. A standalone ``format`` target outside the verification graph is
permitted.
"""

from __future__ import annotations

import re
from collections import deque
from pathlib import Path
from typing import Final, TypedDict

from maketools.makefile_grammar import ECHO_LINE, Violation, recipe_body, tracked_makefiles

#: Targets that run verification and must never rewrite tracked source files.
VERIFICATION_ROOTS: Final[tuple[str, ...]] = ("check", "_check-unbudgeted", "lint", "test")

#: A target rule header (excluding dot-directives such as ``.PHONY`` and ``:=`` assignments).
RULE_HEADER: Final[re.Pattern[str]] = re.compile(r"^([^.#\s:=][^:=]*):(?!=)(.*)$")


class MutatingCommand(TypedDict):
    """One mutating command shape banned on verification paths.

    Attributes:
        pattern: Compiled regex matched against a recipe body with make prefixes stripped.
        name: Human-readable command name for the violation message.
        alternative: Read-only verifying command to use instead.
    """

    pattern: re.Pattern[str]
    name: str
    alternative: str


#: Commands that mutate source files instead of verifying them.
MUTATING_COMMANDS: Final[tuple[MutatingCommand, ...]] = (
    MutatingCommand(
        pattern=re.compile(r"\bruff\s+check\b.*--fix(?:-only)?(?![\w-])"),
        name="ruff check --fix",
        alternative="ruff check .",
    ),
    MutatingCommand(
        pattern=re.compile(r"\bruff\s+format\b(?!.*--check(?![\w-]))"),
        name="ruff format",
        alternative="ruff format --check --diff .",
    ),
)


class TargetGraph(TypedDict):
    """Parsed targets, prerequisites, and command lines of one Makefile.

    Attributes:
        prerequisites: Ordered prerequisite names for each declared target.
        recipes: Ordered ``(line_number, command_body)`` pairs for each declared target.
    """

    prerequisites: dict[str, list[str]]
    recipes: dict[str, list[tuple[int, str]]]


def parse_targets(text: str) -> TargetGraph:
    """Parse target prerequisites and executable recipe lines from a Makefile.

    Args:
        text: The Makefile contents.

    Returns:
        Target prerequisites and non-comment, non-echo recipe commands per target.
    """
    prerequisites: dict[str, list[str]] = {}
    recipes: dict[str, list[tuple[int, str]]] = {}
    current: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if line.startswith("\t"):
            body = recipe_body(line)
            if current and body and not body.startswith("#") and ECHO_LINE.match(body) is None:
                for target in current:
                    recipes[target].append((number, body))
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = RULE_HEADER.match(line)
        if match is None:
            current = []
            continue
        targets_part: str = line[match.start(1) : match.end(1)]
        prereqs_part: str = line[match.start(2) : match.end(2)]
        targets = targets_part.split()
        prereqs = [token for token in prereqs_part.split() if token != "|"]
        for target in targets:
            prerequisites.setdefault(target, []).extend(prereqs)
            recipes.setdefault(target, [])
        current = targets
    return TargetGraph(prerequisites=prerequisites, recipes=recipes)


def reachable_verification_targets(graph: TargetGraph) -> list[str]:
    """Return every declared target reachable from :data:`VERIFICATION_ROOTS`.

    Args:
        graph: Parsed target graph of one Makefile.

    Returns:
        Reachable target names in breadth-first discovery order.
    """
    known = graph["prerequisites"]
    queue: deque[str] = deque(root for root in VERIFICATION_ROOTS if root in known)
    seen: set[str] = set(queue)
    ordered: list[str] = []
    while queue:
        target = queue.popleft()
        ordered.append(target)
        for prereq in known[target]:
            if prereq in known and prereq not in seen:
                seen.add(prereq)
                queue.append(prereq)
    return ordered


def check_mutation_rule(path: Path, text: str) -> list[Violation]:
    """Apply the read-only verification rule to one Makefile.

    Args:
        path: The Makefile path.
        text: Its contents.

    Returns:
        One violation per mutating command line reachable from a verification root.
    """
    graph = parse_targets(text)
    found: list[Violation] = []
    reported: set[tuple[int, str]] = set()
    for target in reachable_verification_targets(graph):
        for number, body in graph["recipes"][target]:
            for command in MUTATING_COMMANDS:
                if command["pattern"].search(body) is None:
                    continue
                key = (number, command["name"])
                if key in reported:
                    continue
                reported.add(key)
                rule = (
                    f"{target}: verification target must not run {command['name']} "
                    f"(use {command['alternative']})"
                )
                found.append(Violation(path=path, line_number=number, rule=rule, text=body))
    return found


def lint_mutations(repo_root: Path) -> list[Violation]:
    """Apply the read-only verification rule to every tracked Makefile.

    Args:
        repo_root: The repository root.

    Returns:
        Every violation across the tree, in git's order.
    """
    found: list[Violation] = []
    for makefile in tracked_makefiles(repo_root):
        found.extend(check_mutation_rule(makefile, makefile.read_text(encoding="utf-8")))
    return found


__all__ = [
    "MUTATING_COMMANDS",
    "RULE_HEADER",
    "VERIFICATION_ROOTS",
    "MutatingCommand",
    "TargetGraph",
    "check_mutation_rule",
    "lint_mutations",
    "parse_targets",
    "reachable_verification_targets",
]
