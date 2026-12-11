from __future__ import annotations

import ast
from pathlib import Path
from typing import ClassVar

from monorepo_guards import Violation
from monorepo_guards.util import module_nodes, parse_source


class EnvRule:
    """Ban direct env/TOML access everywhere except minimal core files."""

    name = "env"

    # The canonical readers, not exemptions from the rule. Each name here is a
    # module whose PURPOSE is to be the one place a thing is read, and the list
    # is how the rule knows which those are.
    #
    # `toml_utils.py` joined it on 2026-09-04 when the tomllib narrowing moved
    # out of `config/_test_hooks.py` into a public module. The number of files
    # importing tomllib did not change; only which one does.
    #
    # `run_cycle.py` joined it on 2026-09-09: it is the hpc-wake bridge's
    # scheduled entry point, and a Windows scheduled task carries no shell
    # profile, so this one file's PURPOSE is to assemble the child process's
    # environment (inherited parent env plus the untracked credentials file)
    # before handing over. Reading credentials stays in
    # `board_watch.config.load_credentials`; this file only builds the
    # context that loader runs in.
    #
    # `tools/maketools/src/maketools/_test_hooks.py` joined it on 2026-09-20
    # for the same purpose one layer down: it is the seam through which the
    # shared pytest launcher (the port of `scripts/run-tests.ps1`) assembles
    # the suite's environment -- the parent's, plus the per-run
    # `COVERAGE_FILE` and the BLAS thread caps -- before `subprocess.run`
    # hands it over. The package runs under the system interpreter before any
    # venv exists, so it reads the environment there and nowhere else.
    #
    # `tools/maketools/scripts/reaped.py` joined it on 2026-12-11 (MCPs board
    # task 47f957cd) when the standalone child-reaper launcher was lifted from
    # MCPs `packages/process-stop`: it runs under any system interpreter with
    # nothing installed, puts `src` on `sys.path`, and hands `os.environ`
    # straight through to `process_stop.child_reaper.run_reaped`.
    _ALLOW_SUFFIXES: ClassVar[set[str]] = {
        "src/platform_core/toml_utils.py",
        "src/platform_core/config/_utils.py",
        "src/platform_core/config/_test_hooks.py",
        "tests/test_config.py",
        "tests/test_toml_utils.py",
        "src/monorepo_guards/config_loader.py",
        "tests/test_config_loader.py",
        "tests/test_env_rules.py",
        "tools/hpc-wake/scripts/run_cycle.py",
        "tools/maketools/scripts/reaped.py",
        "tools/maketools/src/maketools/_test_hooks.py",
    }

    def _is_allowed(self, path: Path) -> bool:
        posix = path.as_posix()
        resolved = path.resolve().as_posix()
        for suffix in self._ALLOW_SUFFIXES:
            if posix.endswith(suffix) or resolved.endswith(suffix):
                return True
        return False

    def _attr_violations(self, path: Path, node: ast.Attribute) -> list[Violation]:
        target = node.value
        if not isinstance(target, ast.Name):
            return []
        if target.id != "os" or node.attr not in {"getenv", "environ"}:
            return []
        return [Violation(file=path, line_no=node.lineno, kind="env-access-banned", line="")]

    def _importfrom_violations(self, path: Path, node: ast.ImportFrom) -> list[Violation]:
        if node.module == "os":
            hits = [alias for alias in node.names if alias.name in {"getenv", "environ"}]
            if hits:
                return [
                    Violation(file=path, line_no=node.lineno, kind="env-access-banned", line="")
                ]
        if node.module == "tomllib":
            return [Violation(file=path, line_no=node.lineno, kind="tomllib-banned", line="")]
        return []

    def _import_violations(self, path: Path, node: ast.Import) -> list[Violation]:
        if any(alias.name == "tomllib" for alias in node.names):
            return [Violation(file=path, line_no=node.lineno, kind="tomllib-banned", line="")]
        return []

    def _call_violations(self, path: Path, node: ast.Call) -> list[Violation]:
        if not (isinstance(node.func, ast.Name) and node.func.id == "__import__" and node.args):
            return []
        arg = node.args[0]
        if isinstance(arg, ast.Constant) and arg.value == "tomllib":
            return [Violation(file=path, line_no=node.lineno, kind="tomllib-banned", line="")]
        return []

    def _scan_node(self, path: Path, node: ast.AST) -> list[Violation]:
        if isinstance(node, ast.Attribute):
            return self._attr_violations(path, node)
        if isinstance(node, ast.ImportFrom):
            return self._importfrom_violations(path, node)
        if isinstance(node, ast.Import):
            return self._import_violations(path, node)
        if isinstance(node, ast.Call):
            return self._call_violations(path, node)
        return []

    def run(self, files: list[Path]) -> list[Violation]:
        out: list[Violation] = []
        for path in files:
            if self._is_allowed(path):
                continue
            tree = parse_source(path)
            for node in module_nodes(tree):
                out.extend(self._scan_node(path, node))
        return out


__all__ = ["EnvRule"]
