"""Guard rule: a test reading the shipped fleet registry never types its members.

A test that reads ``tools/fleet/registry`` and then asserts
``bounds == {"diphtheria": 1, "serendipity": 1}`` or parametrizes over
``["lavender", "sedona"]`` holds a second copy of the registry's members, so
every roster edit fails it. Retiring two CI runner hosts on 2026-12-10 (MCPs
board task 6bc075ac) touched six API tools/fleet test files for that reason,
and the operator called a runner change that is not a one-line config edit
systemic. The expectation is derived from the registry the test reads, or
the case runs on synthetic fixtures whose names are no machine's (MCPs board
task ba436ec6, the twin of mcp-shared's ``no-typed-live-roster-members``).

THE NAMES ARE READ, NOT TYPED: every ``*.json`` under
``tools/fleet/registry/machines`` at the monorepo root is a machine, named
by its file, so a machine joining the fleet is covered the moment its file
lands. A monorepo with no such directory declares no machine and the rule
judges nothing.

WHAT IS JUDGED. A file under a ``tests`` directory that reads the shipped
registry: it names one of :data:`_READERS` (the helpers in
``tools/fleet/tests/_registry.py`` that return the shipped document) or
holds a string naming a registry file. A fixture test naming real machines
is not judged, since a roster edit cannot move it.

WHAT IS REFUSED. An ``assert`` comparing to a literal list, tuple, set or
dict whose items or keys name two or more machines, and a
``pytest.mark.parametrize`` whose values do. One machine's name is that
machine's fact, not a member list, and a table of per-machine measurements
bound to a module constant is a record, not an assertion, so neither is
refused.

Violations:
- typed-live-roster-members: a test reading the shipped registry compares it
  to hand-typed machine names
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final

from monorepo_guards import Violation
from monorepo_guards.config import GuardConfig
from monorepo_guards.util import parse_source

#: Where the registry declares each machine, one file per machine, relative
#: to the monorepo root.
MACHINES_RELATIVE_PATH: Final[tuple[str, ...]] = ("tools", "fleet", "registry", "machines")

#: Names that return the shipped registry when a test calls or reads them.
_READERS: Final[frozenset[str]] = frozenset(
    {"shipped_document", "shipped_workspace", "SHIPPED_REGISTRY"}
)

#: Text in a string literal that names a live registry file.
_REGISTRY_TEXTS: Final[tuple[str, ...]] = ("registry/machines", "runners.json", "rendered/")

_KIND: Final[str] = "typed-live-roster-members"


def live_machine_names(monorepo_root: Path) -> frozenset[str]:
    """The machine names the shipped registry declares.

    Args:
        monorepo_root: The repository root.

    Returns:
        Each machine file's stem, or none when the registry has no machines
        directory.
    """
    directory = monorepo_root.joinpath(*MACHINES_RELATIVE_PATH)
    if not directory.is_dir():
        return frozenset()
    return frozenset(path.stem for path in directory.glob("*.json"))


def _reads_registry(tree: ast.Module) -> bool:
    """Decide whether a module reads the shipped registry.

    Args:
        tree: The module.

    Returns:
        True when it names a reader, imports one, or holds a string naming a
        registry file.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _READERS:
            return True
        if isinstance(node, ast.alias) and node.name in _READERS:
            return True
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and any(text in node.value for text in _REGISTRY_TEXTS)
        ):
            return True
    return False


def _named(node: ast.expr, names: frozenset[str]) -> set[str]:
    """The machine names a literal collection holds as items, nested items or keys.

    Args:
        node: The expression.
        names: The machine names.

    Returns:
        Each machine named by a string constant among the items of a literal
        list, tuple or set (nested ones included) or the keys of a literal
        dict; none for any other expression.
    """
    found: set[str] = set()
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for item in node.elts:
            if isinstance(item, ast.Constant) and item.value in names:
                found.add(str(item.value))
            found |= _named(item, names)
    elif isinstance(node, ast.Dict):
        for key in node.keys:
            if isinstance(key, ast.Constant) and key.value in names:
                found.add(str(key.value))
    return found


def _typed_members(tree: ast.Module, names: frozenset[str]) -> list[int]:
    """The lines of every assertion or parametrization typing two or more machines.

    Args:
        tree: The module.
        names: The machine names.

    Returns:
        Each offending node's line, in walk order.
    """
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
            operands = [node.test.left, *node.test.comparators]
            if any(len(_named(operand, names)) >= 2 for operand in operands):
                lines.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "parametrize"
            and len(node.args) >= 2
            and len(_named(node.args[1], names)) >= 2
        ):
            lines.append(node.lineno)
    return sorted(lines)


class LiveRosterMembersRule:
    """Guard rule refusing hand-typed registry members in tests that read the registry."""

    name = "live-roster-members"

    def __init__(self, config: GuardConfig) -> None:
        """Bind the rule to the tree whose registry declares the machines.

        Args:
            config: The guard run's configuration; the registry lives at the
                monorepo root, outside the package being checked.
        """
        self._monorepo_root = config.monorepo_root

    def run(self, files: list[Path]) -> list[Violation]:
        """Check every test file that reads the shipped registry.

        Args:
            files: Python source files to check.

        Returns:
            One violation per assertion or parametrization naming two or more
            of the registry's machines.
        """
        names = live_machine_names(self._monorepo_root)
        if len(names) < 2:
            return []
        out: list[Violation] = []
        for path in files:
            if "tests" not in path.parts:
                continue
            tree = parse_source(path)
            if not _reads_registry(tree):
                continue
            source = path.read_text(encoding="utf-8").splitlines()
            out.extend(
                Violation(
                    file=path,
                    line_no=line,
                    kind=_KIND,
                    line=(
                        f"{source[line - 1].strip()} -- this test reads the shipped fleet "
                        "registry and compares it to hand-typed machine names, so every "
                        "roster edit fails it: derive the expected set from the registry, "
                        "or use synthetic fixtures named after no machine"
                    ),
                )
                for line in _typed_members(tree, names)
            )
        return out


__all__ = ["MACHINES_RELATIVE_PATH", "LiveRosterMembersRule", "live_machine_names"]
