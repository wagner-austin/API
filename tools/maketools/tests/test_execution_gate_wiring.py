"""A fleet roll ships only a commit its host code ran at, on a Linux node.

MCPs board task 465689f5, b6eb30c8's R3. MCPs' maketools publish-executed
is tested there against the fleet queue's answers. What only this
repository can pin is the chain that makes its answer mean something here:
the roll asks it for the execution project, and that project's check runs
tools/fleet's host cases rather than something that passes without them.
Until board task e705f08c it asked for a Windows node's project as well,
which left with the fleet's last Windows node. That the fleet declares the
project on Linux is pinned beside the registry's decoder, in tools/fleet's
test_execution_projects. A link lost from that chain passes every other
check and stops the gate. The service deploy gate, tools/maketools-execution,
left with API's last service (MCPs board task 9d382464).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

#: The repository root: tools/maketools/tests/ is three levels below it.
ROOT: Final[Path] = Path(__file__).resolve().parents[3]


def _recipe(path: str, target: str) -> list[str]:
    """The recipe lines of one target, in order.

    Args:
        path: Repository-relative Makefile path.
        target: The target whose rule line opens the recipe.

    Returns:
        Each tab-indented line after the rule, tab removed, up to the first
        line that is not one.
    """
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    opening = [index for index, line in enumerate(lines) if line.startswith(f"{target}:")]
    assert len(opening) == 1, f"{path} has {len(opening)} rules for {target}"
    recipe: list[str] = []
    for line in lines[opening[0] + 1 :]:
        if not line.startswith("\t"):
            break
        recipe.append(line[1:])
    return recipe


def test_the_gate_asks_for_the_linux_execution_project() -> None:
    assert _recipe("Makefile", "executed") == [
        "$(PYTHON) .githooks/published_maketools.py publish-executed ../MCPs "
        "tools/fleet-execution-linux .",
    ]


def test_a_fleet_roll_moves_the_ref_only_after_the_suite_passed_at_head() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "\nfleet-roll: commit-tasks executed\n" in makefile
    # MCPs' published fleet-roll-push pushes the ref into the API checkout of
    # the machine holding control, its home, and copies it to origin, so no
    # tick reads GitHub's copy (MCPs board task 18ca6bab, after GitHub refused
    # the fleet's key on 2026-11-04 and every tick on the hub refused).
    assert _recipe("Makefile", "fleet-roll") == [
        "$(PYTHON) .githooks/published_maketools.py fleet-roll-push .",
    ]


def test_every_scheduled_tick_runs_the_rolled_commit() -> None:
    # Every fleet tick is poetry running fleet.cli.tick (MCPs board task
    # 94ac1c4f; the MCPs hub runner's fleet rows run that, held by its table
    # suite since MCPs board task b27bd34a), and the tick runs its agent only
    # through the rolled launcher: the duty plan chooses fleet-research for
    # research and fleet-agent for hub, sessions and netboot. A node plan
    # names fleet-node-agent, through the rolled launcher's own NODE_AGENT
    # since db1799df2. A host-target plan names fleet-host-target, through
    # the rolled launcher's own HOST_TARGET_AGENT (MCPs board task
    # 7cd6036a, whose hourly hub row runs one project's host target). Fleet's
    # test_cli_tick checks the actual argv for each lane; this cross-package
    # check pins their rolled-launcher wiring.
    cli = ROOT / "tools" / "fleet" / "src" / "fleet" / "cli"
    tick = (cli / "tick.py").read_text(encoding="utf-8")
    assert '(sys.executable, "-m", "fleet.cli.rolled", *plan["arguments"])' in tick
    assert (
        'module = "fleet-research" if agent_lane is DispatchLane.RESEARCH else "fleet-agent"'
        in tick
    )
    rolled = (cli / "rolled.py").read_text(encoding="utf-8")
    assert '\nNODE_AGENT: Final = "fleet-node-agent"\n' in rolled
    assert '\nHOST_TARGET_AGENT: Final = "fleet-host-target"\n' in rolled
    plans = ("module", "rolled_cli.NODE_AGENT", "rolled_cli.HOST_TARGET_AGENT")
    for agent in plans:
        assert len(list(re.finditer(rf"rolled_cli\.AGENT_FLAG,\s+{re.escape(agent)},", tick))) == 1
    assert len(list(re.finditer(r"rolled_cli\.AGENT_FLAG,", tick))) == len(plans)
    # The registry is the roll's own; a tick naming one would run pinned code
    # against an unpinned configuration.
    assert "--config" not in tick


def test_the_execution_project_runs_tools_fleet_host_cases() -> None:
    makefile = (ROOT / "tools" / "fleet-execution" / "Makefile").read_text(encoding="utf-8")
    assert "\n_check-unbudgeted: lint test\n" in makefile
    assert _recipe("tools/fleet-execution/Makefile", "test") == ["make -C ../fleet execution"]
    assert _recipe("tools/fleet/Makefile", "execution") == [
        "poetry sync --no-cache --with dev",
        "$(PYTHON) ../../tools/maketools/scripts/run.py test --host-execution --no-cov",
    ]
