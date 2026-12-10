"""A test reading the shipped fleet registry never types its members.

The machines are a fabricated registry's, written under a temporary monorepo
root as ``tools/fleet/registry/machines/<name>.json``, so no case here names
a machine of the fleet. The refusing cases are the shapes that made retiring
two runner hosts touch six test files (MCPs board task 6bc075ac): an
assertion over the shipped registry listing its members, and a
parametrization over them. The admitting cases are the same reads with the
expectation derived, and the reads the rule leaves alone.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from monorepo_guards.live_roster_rules import (
    MACHINES_RELATIVE_PATH,
    LiveRosterMembersRule,
    live_machine_names,
)
from monorepo_guards.orchestrator import _run_with_config
from tests._effect_support import config_for, files_of, write

#: The fabricated registry's machines.
_MACHINES = ("hub-a", "worker-a", "worker-b")

#: The opening of a test reading the shipped registry through its helper.
_READS = "from tests._registry import shipped_workspace\n\nworkspace = shipped_workspace()\n"


def _registry(root: Path, machines: tuple[str, ...] = _MACHINES) -> None:
    """Write one machine file per name under the monorepo root.

    Args:
        root: The temporary monorepo root.
        machines: The names.
    """
    directory = root.joinpath(*MACHINES_RELATIVE_PATH)
    directory.mkdir(parents=True)
    for name in machines:
        (directory / f"{name}.json").write_text("{}", encoding="utf-8")


def _lines(root: Path) -> list[tuple[str, int, str]]:
    """Run the rule over the package and name each violation.

    Args:
        root: The package root, which is also the monorepo root.

    Returns:
        Each violation's file name, line and kind.
    """
    rule = LiveRosterMembersRule(config_for(root))
    return [(v.file.name, v.line_no, v.kind) for v in rule.run(files_of(root))]


def _test(root: Path, body: str) -> None:
    """Write ``tests/test_case.py`` with the given body.

    Args:
        root: The package root.
        body: Its source.
    """
    write(root, "tests/test_case.py", body)


def test_the_names_are_the_registry_s_machine_files(tmp_path: Path) -> None:
    _registry(tmp_path)
    assert live_machine_names(tmp_path) == frozenset(_MACHINES)
    assert live_machine_names(tmp_path / "elsewhere") == frozenset()


def test_an_assertion_typing_two_registry_machines_is_refused(tmp_path: Path) -> None:
    _registry(tmp_path)
    _test(
        tmp_path,
        _READS
        + "def test_hubs() -> None:\n"
        + "    hubs = {n for n in workspace['machines']}\n"
        + "    assert hubs == {'hub-a', 'worker-a'}\n",
    )
    assert _lines(tmp_path) == [("test_case.py", 6, "typed-live-roster-members")]
    message = LiveRosterMembersRule(config_for(tmp_path)).run(files_of(tmp_path))[0].line
    assert message.split(" -- ")[0] == "assert hubs == {'hub-a', 'worker-a'}"


def test_every_typed_shape_is_refused_whichever_way_the_registry_is_read(tmp_path: Path) -> None:
    _registry(tmp_path)
    _test(
        tmp_path,
        "import pytest\n"
        "from tests._registry import SHIPPED_REGISTRY as ROOT\n"
        "\n"
        "@pytest.mark.parametrize('node', ['worker-a', 'worker-b'])\n"
        "def test_nodes(node: str) -> None:\n"
        "    assert {'hub-a': 1, 'worker-b': 1} == bounds(node)\n"
        "    assert pairs(node) == [('hub-a', 1), ('worker-a', 2)]\n",
    )
    assert [line for _, line, _ in _lines(tmp_path)] == [4, 6, 7]


def test_a_string_naming_a_registry_file_counts_as_reading_it(tmp_path: Path) -> None:
    _registry(tmp_path)
    _test(
        tmp_path,
        "machines = read('tools/fleet/registry/machines')\n"
        "def test_names() -> None:\n"
        "    assert sorted(machines) == ['worker-a', 'worker-b']\n",
    )
    assert [line for _, line, _ in _lines(tmp_path)] == [3]


def test_a_derived_expectation_is_admitted(tmp_path: Path) -> None:
    _registry(tmp_path)
    _test(
        tmp_path,
        _READS
        + "def test_hubs() -> None:\n"
        + "    hubs = {n for n, m in workspace['machines'].items() if m['role'] == 'hub'}\n"
        + "    assert declared(workspace) == hubs\n"
        + "    assert hubs\n",
    )
    assert _lines(tmp_path) == []


def test_one_machine_a_measured_table_and_values_are_admitted(tmp_path: Path) -> None:
    _registry(tmp_path)
    _test(
        tmp_path,
        _READS
        + "MEASURED = {'hub-a': 'aa:bb', 'worker-a': 'cc:dd'}\n"
        + "def test_one() -> None:\n"
        + "    assert storage(workspace) == 'worker-a'\n"
        + "    assert {n: macs(workspace)[n] for n in MEASURED} == MEASURED\n"
        + "    assert row(workspace) == {'host': 'hub-a', 'peer': 'worker-a'}\n"
        + "    assert {**MEASURED} == MEASURED\n"
        + "    assert isolated(workspace)\n",
    )
    assert _lines(tmp_path) == []


def test_parametrize_without_values_is_admitted(tmp_path: Path) -> None:
    _registry(tmp_path)
    _test(
        tmp_path,
        "import pytest\n"
        + "workspace = shipped_workspace()\n"
        + "@pytest.mark.parametrize('node')\n"
        + "def test_node(node: str) -> None:\n"
        + "    assert node == expected(workspace)\n",
    )
    assert _lines(tmp_path) == []


def test_a_fixture_test_reading_no_registry_is_not_judged(tmp_path: Path) -> None:
    _registry(tmp_path)
    _test(
        tmp_path,
        "def test_fixture() -> None:\n    assert names(fixture()) == ['hub-a', 'worker-a']\n",
    )
    assert _lines(tmp_path) == []


#: A test reading the registry that types two of the fabricated machines.
_TYPES_TWO = (
    _READS + "def test_two() -> None:\n    assert names(workspace) == ['hub-a', 'worker-a']\n"
)


def test_a_file_outside_tests_is_not_judged(tmp_path: Path) -> None:
    _registry(tmp_path)
    write(tmp_path, "src/pkg/check.py", _TYPES_TWO)
    assert _lines(tmp_path) == []


def test_a_registry_of_fewer_than_two_machines_judges_nothing(tmp_path: Path) -> None:
    _registry(tmp_path, ("hub-a",))
    _test(tmp_path, _TYPES_TWO)
    assert _lines(tmp_path) == []


def test_the_orchestrator_runs_the_rule(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _registry(tmp_path)
    _test(tmp_path, _TYPES_TWO)
    assert _run_with_config(config_for(tmp_path)) == 2
    assert "  live-roster-members: 1 violations" in capsys.readouterr().out.splitlines()
