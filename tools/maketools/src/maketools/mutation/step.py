"""The optional mutation diagnostic a Python package requests after coverage.

Board task fec5851c, the Python half of mcp-shared's TypeScript step
(``mcp-shared/src/mutation/step.ts``, board task a48b5236): the same scope,
the same refusals and the same lines. MCPs runs it as ``python -m
mcp_shared_py.mutation`` (:mod:`.cli`); API lifts this module and the rest
of the core byte for byte and explicitly requests it from its test launcher (board task
e52e5148), so it imports only the standard library and the core.

WHAT IT MUTATES. The lines the checked commit adds to the package's sources,
the files its ``pyproject.toml`` declares for coverage (board task 9c456c33),
against the merge base of ``HEAD`` and ``origin/main`` (:mod:`.changes`), less the places
that are not code (:mod:`.sites`). cosmic-ray (:mod:`.cosmic`) enumerates the
mutants of the changed files and applies each in place.

WHICH TESTS RUN A MUTANT. Those the suite's coverage contexts name for its
line: the suite runs with ``--cov-context=test``, so its coverage data
records which test ran every line, and a mutant runs only those, the
cheapest file's first (0.63 s a mutant measured on sedona, where the whole
suite takes 50 s). A decorator's line runs only at import, but what it
makes is used by the tests coverage records on the definition it decorates,
so its mutant runs those (:func:`line_tests`, board task b9bf5690): coax-drone's
15 decorator mutants each ran its 1320 s suite before (fleet job afb54e6a).
Any other line run only at import (a module constant, a default), or a
definition no test ran, was run by no test in particular, so its mutant runs
the whole suite, as StrykerJS runs every test for a static mutant. A line no
test runs is a surviving mutant without a run. Before the first trial each
file's distinct share of the mutants' tests is run once unmutated, which
must pass, and what each share cost orders a mutant's files and sets its
timeout (:mod:`.baseline`, board task 3b386c0d).

IN PLACE, NEVER OVER UNCOMMITTED WORK. The step refuses a changed file whose
bytes differ from ``HEAD``, and after the run verifies each holds ``HEAD``'s
bytes, restoring them and failing when cosmic-ray did not. A package whose
setup derives a file from its sources (mcp-shared-py's contract hash) names
that command with ``--prepare``: it runs before each set of tests, as setup
runs before the suite, and once more over the restored sources at the end.

WHEN IT IS STOPPED (board task 3b386c0d). The check holds the step's time to
its own bound, but read that only once the step ended, so a change too large
to mutate inside it ran until the fleet's lease ended its check and printed
nothing: fleet job 24f79dd5's 384 session-audit mutants ran 33 minutes past
a 900 s bound. As the TypeScript step does since board task 10eef5d4, the
step now starts no trial once the seconds
:attr:`~.context.StepContext.read_bound` reads have passed since it began,
once it has mutants to run, puts ``HEAD``'s bytes back, records its span,
names each mutant it did not run beside those already uncaught, and refuses
``MUTATION_OVER_BOUND``. A trial already started runs to its own timeout,
so the step can pass its bound by one trial.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple

from .baseline import Baselines, ordered, run_baselines
from .changes import (
    BASE_REF,
    COVERAGE_TABLE,
    PYPROJECT,
    Sources,
    added_lines,
    declared_sources,
    diff_arguments,
)
from .context import (
    JsonCodec,
    JsonT,
    MutationErrorCode,
    MutationHooks,
    MutationStepError,
    StepContext,
    run_or_refuse,
)
from .cosmic import Site, command, decode_sites, session_config
from .report import Tally, Uncaught, UncaughtMutant, render_over_bound, render_verdict
from .sites import SourceFacts, coverage_line, is_declaration, read_source_facts
from .timing import Phase, Scope, TrialTimings
from .trials import mutant_timeout, run_mutant


def package_sources(context: StepContext[JsonT]) -> Sources:
    """The sources the package's ``pyproject.toml`` declares for coverage.

    Args:
        context: The run.

    Returns:
        Its ``[tool.coverage.run]`` source and omit.

    Raises:
        MutationStepError: ``MUTATION_SOURCES_UNDECLARED``, and the codec's
            own errors, as :func:`~.changes.declared_sources` raises them.
    """
    text = context.hooks.read_text(context.package_dir / PYPROJECT)
    return declared_sources(text, context.codec)


def changed_sources(
    context: StepContext[JsonT], sources: Sources
) -> tuple[str, dict[str, frozenset[int]]]:
    """The lines the checked commit adds to source files against ``origin/main``.

    Args:
        context: The run.
        sources: The package's sources (:func:`package_sources`).

    Returns:
        The merge base, and each changed ``.py`` source's added lines.

    Raises:
        MutationStepError: ``MUTATION_BASE_UNAVAILABLE`` when
            :data:`~.changes.BASE_REF` names no commit, and
            ``MUTATION_GIT_FAILED`` when git fails after.
    """
    env = context.environment
    tip = context.hooks.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{BASE_REF}^{{commit}}"], env
    )
    if tip.exit_code:
        raise MutationStepError(
            MutationErrorCode.BASE_UNAVAILABLE,
            f"{BASE_REF} names no commit here (git rev-parse exited {tip.exit_code}), so nothing "
            "says what this commit changes against main. A fleet check has it when the "
            "package's entry in API tools/fleet/registry/projects declares base_branch main; a "
            "checkout has it after git fetch.",
        )
    git = MutationErrorCode.GIT_FAILED
    base = run_or_refuse(context, ["git", "merge-base", "HEAD", BASE_REF], env, git).strip()
    diff = run_or_refuse(context, ["git", *diff_arguments(base, sources)], env, git)
    return base, added_lines(diff, sources)


def differing_from_head(context: StepContext[JsonT], files: list[str]) -> list[str]:
    """The files among ``files`` whose working-tree bytes differ from ``HEAD``.

    Args:
        context: The run.
        files: Tracked files, relative to the package.

    Returns:
        Each differing file, as git names it.
    """
    argv = ["git", "status", "--porcelain", "--untracked-files=no", "--", *files]
    status = run_or_refuse(context, argv, context.environment, MutationErrorCode.GIT_FAILED)
    return [line[3:] for line in status.splitlines()]


def verify_restored(context: StepContext[JsonT], files: list[str]) -> None:
    """Verify every mutated file holds ``HEAD``'s bytes again, restoring any that does not.

    The restore names ``files``, relative to the package where it runs, and
    not the names ``git status --porcelain`` printed: those are relative to
    the repository's root, which a package in a subdirectory is not (board
    task e52e5148 measured `` M pkg/src/a.py`` printed from inside ``pkg``).

    Args:
        context: The run.
        files: The files the run mutated in place.

    Raises:
        MutationStepError: ``MUTATION_TREE_NOT_RESTORED`` naming each file
            cosmic-ray left differing, once ``HEAD``'s bytes are back in it.
    """
    left = differing_from_head(context, files)
    if left:
        argv = ["git", "restore", "--source=HEAD", "--worktree", "--", *files]
        run_or_refuse(context, argv, context.environment, MutationErrorCode.GIT_FAILED)
        raise MutationStepError(
            MutationErrorCode.TREE_NOT_RESTORED,
            f"cosmic-ray left {', '.join(left)} differing from HEAD after mutating in place; "
            "HEAD's bytes were put back",
        )


def enumerate_sites(context: StepContext[JsonT], files: list[str]) -> list[Site]:
    """Every mutant cosmic-ray can make in the changed files.

    Args:
        context: The run.
        files: The changed files.

    Returns:
        The mutants, in cosmic-ray's order.

    Raises:
        MutationStepError: ``MUTATION_COSMIC_RAY_FAILED`` when ``init`` or
            ``dump`` fails.
    """
    config = context.run_dir / "cosmic-ray.toml"
    session = str(context.run_dir / "session.sqlite")
    context.hooks.write_text(config, session_config(files, context.codec))
    program = command(context.python)
    failed = MutationErrorCode.COSMIC_RAY_FAILED
    run_or_refuse(context, [program, "init", str(config), session], context.environment, failed)
    dump = run_or_refuse(context, [program, "dump", session], context.environment, failed)
    return decode_sites(dump, context.codec)


def read_contexts(
    context: StepContext[JsonT], files: list[str]
) -> dict[str, dict[int, frozenset[str]]]:
    """Which tests the suite ran each line of the changed files in.

    Args:
        context: The run.
        files: The changed files.

    Returns:
        Each file coverage measured, to each line it recorded, to the
        contexts it ran in: ``<test node id>|<phase>``, or empty for a line
        run outside any test.

    Raises:
        MutationStepError: ``MUTATION_COVERAGE_UNAVAILABLE`` when coverage
            has no data to report: the suite did not run with coverage here.
    """
    report = context.run_dir / "coverage.json"
    argv = [context.python, "-m", "coverage", "json", "--show-contexts"]
    argv += [f"--include={','.join(files)}", "-o", str(report)]
    run_or_refuse(context, argv, context.environment, MutationErrorCode.COVERAGE_UNAVAILABLE)
    codec = context.codec
    document = codec.mapping(codec.loads(context.hooks.read_text(report)), "coverage report")
    measured = codec.mapping(document["files"], "files")
    contexts: dict[str, dict[int, frozenset[str]]] = {}
    for path, entry in measured.items():
        lines = codec.mapping(codec.mapping(entry, path)["contexts"], f"{path} contexts")
        contexts[path] = {
            int(line): frozenset(
                codec.text(name, f"{path}:{line} context")
                for name in codec.sequence(names, f"{path}:{line}")
            )
            for line, names in lines.items()
        }
    return contexts


def node_id(context: str) -> str:
    """The pytest node id a coverage context names.

    A context is ``<test id>|<phase>``. Under pytest-xdist's ``loadgroup``
    distribution a test marked ``xdist_group(name=...)`` carries
    ``@<name>`` after its id, which pytest cannot select by: fleet job
    0ab3cfd3 (board task 52017b1e) refused its baseline with ``not found``
    for ``tests/test_fleet_proof_routing.py::...@fleet-lock``. The suffix
    is dropped only after the id's last parameter bracket and test name, so
    an ``@`` inside a parametrize id is kept.

    Args:
        context: One context name.

    Returns:
        The node id pytest selects the test by.
    """
    test = context.rsplit("|", 1)[0]
    head, at, group = test.rpartition("@")
    return head if at and not any(mark in group for mark in ("]", ":", "/")) else test


def selection(contexts: frozenset[str] | None) -> tuple[str, ...] | None:
    """The tests a mutant runs, from its line's coverage contexts.

    Args:
        contexts: The contexts coverage recorded for the line, or None when
            it recorded none.

    Returns:
        None when no test runs the line; the empty tuple for a line run
        only outside a test, which the whole suite runs; else the node ids
        of the tests that ran it (:func:`node_id`), sorted.
    """
    if contexts is None:
        return None
    return tuple(sorted({node_id(name) for name in contexts if name}))


def line_tests(
    facts: SourceFacts, line: int, recorded: Mapping[int, frozenset[str]]
) -> tuple[str, ...] | None:
    """The tests a mutant on one line runs, from the coverage of the lines standing for it.

    A decorator's line stands for every line of the definition it decorates
    (:attr:`~.sites.SourceFacts.definitions`, board task b9bf5690): the
    tests that ran any of them are those that use what the decorator made.
    Any other line stands for the line :func:`~.sites.coverage_line` names.

    Args:
        facts: The mutant's file's facts.
        line: The mutant's line.
        recorded: Each line coverage recorded in that file, to its contexts.

    Returns:
        As :func:`selection` gives for the contexts of those lines: None when
        coverage recorded none of them, the empty tuple when they ran only
        outside a test, else the tests that ran them.
    """
    span = facts.definitions.get(line)
    if span is None:
        return selection(recorded.get(coverage_line(facts, line, frozenset(recorded))))
    first, last = span
    ran = [names for number, names in recorded.items() if first <= number <= last]
    return selection(frozenset[str]().union(*ran)) if ran else None


class Judged(NamedTuple):
    """What judging the chosen mutants found.

    Attributes:
        uncaught: The surviving mutants and those no test runs.
        not_run: Those the bound left unrun.
        ran: How many mutants' tests were run, counted as each ran.
    """

    uncaught: list[UncaughtMutant]
    not_run: list[UncaughtMutant]
    ran: int


def _judge(
    context: StepContext[JsonT],
    chosen: list[tuple[Site, tuple[str, ...] | None]],
    sources: dict[str, list[str]],
    deadline: float,
) -> Judged:
    """Run every chosen mutant the bound leaves time for and keep those that fail the step.

    Args:
        context: The run.
        chosen: Each mutant with its tests (:func:`selection`).
        sources: Each changed file's lines, for a mutant no test or no trial ran.
        deadline: When, on the hooks' clock, the step's bound comes: no trial
            starts at or after it, and the clock is read before each trial
            until it has come.

    Returns:
        The uncaught mutants, those the bound left unrun, and how many ran.
    """
    selections = [tests for _, tests in chosen]
    baselines: Baselines | None = None
    uncaught: list[UncaughtMutant] = []
    not_run: list[UncaughtMutant] = []
    ran = 0
    timings = TrialTimings(context.hooks.now)
    try:
        for site, tests in chosen:
            original = sources[site.path][site.line - 1].strip()
            if tests is None:
                uncaught.append(_uncaught(site, original, Uncaught.NO_TEST))
                continue
            if not_run or context.hooks.now() >= deadline:
                not_run.append(_uncaught(site, original, Uncaught.NOT_RUN))
                continue
            if baselines is None:
                baselines = run_baselines(context, selections, timings)
            nodes, cost = ordered(tests, baselines)
            identity = (
                f"{site.path}:{site.line}:{site.column + 1} {site.operator} "
                f"occurrence={site.occurrence} tests={len(tests)}"
            )
            scope = Scope.SELECTED if tests else Scope.WHOLE_SUITE
            with timings.measure(Phase.MUTANT, scope, identity):
                mutated = run_mutant(context, site, nodes, mutant_timeout(cost))
            ran += 1
            if mutated is not None:
                uncaught.append(_uncaught(site, mutated, Uncaught.SURVIVED))
    finally:
        for line in timings.lines():
            context.hooks.write(line)
    return Judged(uncaught=uncaught, not_run=not_run, ran=ran)


def _uncaught(site: Site, shown: str, why: Uncaught) -> UncaughtMutant:
    """Name a mutant that fails the step.

    Args:
        site: The mutant.
        shown: The line its report shows.
        why: Why it fails the step.

    Returns:
        The report's record of it.
    """
    return UncaughtMutant(
        path=site.path,
        line=site.line,
        column=site.column,
        operator=site.operator,
        mutated=shown,
        why=why,
    )


def _choose(
    context: StepContext[JsonT],
    sites: list[Site],
    added: dict[str, frozenset[int]],
    files: list[str],
) -> tuple[list[tuple[Site, tuple[str, ...] | None]], int, dict[str, list[str]]]:
    """The mutants on added lines that are code, each with its tests.

    Args:
        context: The run.
        sites: Every mutant of the changed files.
        added: Each changed file's added lines.
        files: The changed files.

    Returns:
        The chosen mutants with their tests, how many places were
        declarations, and each file's lines.
    """
    texts = {path: context.hooks.read_text(context.package_dir / path) for path in files}
    facts: dict[str, SourceFacts] = {path: read_source_facts(text) for path, text in texts.items()}
    contexts = read_contexts(context, files)
    on_added = [site for site in sites if site.line in added[site.path]]
    declared = [
        site for site in on_added if is_declaration(facts[site.path], (site.line, site.column))
    ]
    chosen: list[tuple[Site, tuple[str, ...] | None]] = []
    for site in on_added:
        if site not in declared:
            recorded = contexts.get(site.path, {})
            chosen.append((site, line_tests(facts[site.path], site.line, recorded)))
    sources = {path: text.splitlines() for path, text in texts.items()}
    return chosen, len(declared), sources


def run_mutation_step(context: StepContext[JsonT]) -> int:
    """Run the step in one package.

    Args:
        context: The run, its scratch directory made.

    Returns:
        The exit code: 1 when any mutant survived, else 0.

    Raises:
        MutationStepError: Every refusal :class:`~.context.MutationErrorCode` names,
            ``MUTATION_OVER_BOUND`` among them once the bound came before
            every mutant was run.
    """
    started = context.hooks.now()
    declared = package_sources(context)
    base, added = changed_sources(context, declared)
    files = sorted(added)
    if not files:
        context.hooks.write(
            f"mutation: not applicable: 0 lines added to the sources {PYPROJECT} "
            f"{COVERAGE_TABLE} names ({', '.join(declared.roots)}) against origin/main (merge "
            f"base {base}), so 0 mutants were made"
        )
        return 0
    dirty = differing_from_head(context, files)
    if dirty:
        raise MutationStepError(
            MutationErrorCode.TREE_DIRTY,
            f"{', '.join(dirty)} differ from HEAD; the step mutates files in place and puts "
            "HEAD's bytes back, so it runs only over committed work",
        )
    chosen, declarations, sources = _choose(context, enumerate_sites(context, files), added, files)
    bound = context.read_bound()
    uncaught, not_run, ran = _judge(context, chosen, sources, started + bound)
    _close(context, files, started)
    tally = Tally(
        files=len(files),
        base=base,
        by_tests=sum(1 for _, tests in chosen if tests),
        by_suite=sum(1 for _, tests in chosen if tests == ()),
        by_none=sum(1 for _, tests in chosen if tests is None),
        declarations=declarations,
    )
    if not_run:
        for line in render_over_bound(tally, uncaught, not_run, context.codec.dumps):
            context.hooks.write(line)
        trials = tally.by_tests + tally.by_suite
        raise MutationStepError(
            MutationErrorCode.OVER_BOUND,
            f"{ran} of the {trials} mutant(s) the tests run in {len(files)} "
            f"source file(s) had been run when the step's {bound} s bound came, so "
            f"{len(not_run)} were not run, beside {len(uncaught)} already uncaught, each named "
            "above; HEAD's bytes are back in each file it mutates and its span is recorded. A "
            "change too large to mutate inside the bound is one to split",
        )
    for line in render_verdict(tally, uncaught, context.codec.dumps):
        context.hooks.write(line)
    return 1 if uncaught else 0


def _close(context: StepContext[JsonT], files: list[str], started: float) -> None:
    """Put the package back as the run found it, and record the run's time.

    Args:
        context: The run.
        files: The files the run mutated in place.
        started: When the run began, on the hooks' clock.

    Raises:
        MutationStepError: The refusals of :func:`verify_restored`, and
            ``MUTATION_PREPARE_FAILED`` when the prepare command fails over
            the restored sources; the boundary's own refusal when it cannot
            record the span.
    """
    verify_restored(context, files)
    if context.prepare:
        argv = ["sh", "-c", context.prepare]
        run_or_refuse(context, argv, context.environment, MutationErrorCode.PREPARE_FAILED)
    context.record_span(round(context.hooks.now() - started))


def run_in_scratch(
    hooks: MutationHooks,
    codec: JsonCodec[JsonT],
    package_dir: Path,
    python: str,
    prepare: str,
    environment: Mapping[str, str],
    record_span: Callable[[int], None],
    read_bound: Callable[[], int],
) -> int:
    """Run the step in a package, in a scratch directory made for it and removed after.

    The one entry both repositories' boundaries call: MCPs' :mod:`.cli` and
    API's test launcher, each with its own hooks, codec, span sink and bound.

    Args:
        hooks: The world the step reaches, bound to the package.
        codec: How the package reads and writes JSON.
        package_dir: The package, where every command runs.
        python: The interpreter of the package's environment.
        prepare: The command that derives files from the sources, or empty.
        environment: The environment the step runs its commands with.
        record_span: Where the step's time goes once it has made mutants.
        read_bound: Read the bound the step holds itself to
            (:attr:`~.context.StepContext.read_bound`).

    Returns:
        The exit code :func:`run_mutation_step` decides.

    Raises:
        MutationStepError: The refusals of :func:`run_mutation_step`.
    """
    run_dir = hooks.make_run_directory()
    context = StepContext(
        hooks=hooks,
        codec=codec,
        package_dir=package_dir,
        python=python,
        prepare=prepare,
        environment=environment,
        run_dir=run_dir,
        record_span=record_span,
        read_bound=read_bound,
    )
    try:
        return run_mutation_step(context)
    finally:
        hooks.remove_tree(run_dir)


__all__ = [
    "Judged",
    "changed_sources",
    "differing_from_head",
    "enumerate_sites",
    "line_tests",
    "node_id",
    "package_sources",
    "read_contexts",
    "run_in_scratch",
    "run_mutation_step",
    "selection",
    "verify_restored",
]
