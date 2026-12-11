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

WHICH TESTS RUN A MUTANT. Those the suite's coverage contexts name for the
lines standing for its own (:mod:`.routing`). A mutant runs them file by
file, the cheapest file in the suite's own report first, until one fails;
each file's share is run once unmutated, which must pass, when a trial first
reaches it, and what that took sets the share's timeout (:mod:`.baseline`,
board tasks 3b386c0d and 37ab1578).

IN PLACE, NEVER OVER UNCOMMITTED WORK. The step refuses a changed file whose
bytes differ from ``HEAD``, and after the run verifies each holds ``HEAD``'s
bytes, restoring them and failing when cosmic-ray did not.

ON THE WORKERS ITS CHECK WAS GRANTED (board task 134dcc2c). The trials run
on as many workers as :data:`~.workers.WORKERS_VARIABLE` grants, no more
than there are mutants to run, each in its own copy of the package
(:mod:`.workers`): the package itself, and detached worktrees of ``HEAD``
the step removes at its end, verifying each copy's sources hold ``HEAD``'s
bytes first. Each worker takes the next mutant in order and proves its own
shares; the verdicts are gathered in the mutants' order. Each copy is given
the package's uncommitted changes to its tracked files, so it tests the
bytes the package holds.

COMPLETION (board task 8ac6826d). Total duration is diagnostic. Every
selected mutant runs; individual trials retain baseline-derived timeouts
for mutations that do not terminate. Worker errors never become passes.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from pathlib import Path

from .baseline import Proofs, ordered, read_costs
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
    not_cancelled,
    run_or_refuse,
)
from .cosmic import Site, command, decode_sites, require_version, session_config, version_argv
from .report import Tally, Uncaught, UncaughtMutant, render_verdict
from .routing import line_tests, read_contexts
from .sites import SourceFacts, is_declaration, read_source_facts
from .timing import Phase, Scope, TrialTimings
from .trials import mutant_timeout, run_mutant
from .workers import (
    WORKERS_VARIABLE,
    close_workers,
    further_workers,
    granted_workers,
    open_workers,
    run_on,
)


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
        ["git", "rev-parse", "--verify", "--quiet", f"{BASE_REF}^{{commit}}"],
        env,
        context.package_dir,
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
        MutationStepError: ``MUTATION_COSMIC_RAY_TOO_OLD`` when the package's
            cosmic-ray is before :data:`~.cosmic.EARLIEST_VERSION`;
            ``MUTATION_COSMIC_RAY_FAILED`` when its version is unreadable or
            ``init`` or ``dump`` fails.
    """
    failed = MutationErrorCode.COSMIC_RAY_FAILED
    require_version(
        run_or_refuse(context, version_argv(context.python), context.environment, failed)
    )
    config = context.run_dir / "cosmic-ray.toml"
    session = str(context.run_dir / "session.sqlite")
    context.hooks.write_text(config, session_config(files, context.codec))
    program = command(context.python)
    run_or_refuse(context, [program, "init", str(config), session], context.environment, failed)
    dump = run_or_refuse(context, [program, "dump", session], context.environment, failed)
    return decode_sites(dump, context.codec)


def _trial(
    context: StepContext[JsonT],
    site: Site,
    runs: list[tuple[str, ...]],
    proofs: Proofs[JsonT],
) -> str | None:
    """Run one mutant's tests file by file until one kills it, proving each share first reached.

    Args:
        context: The run.
        site: The mutant.
        runs: Its runs in order (:func:`~.baseline.ordered`).
        proofs: The unmutated runs made so far, which this one adds to.

    Returns:
        What the mutant put in place when none killed it, else None.
    """
    survived: str | None = None
    for nodes in runs:
        if not proofs.proved(nodes):
            proofs.prove(nodes)
        identity = (
            f"{site.path}:{site.line}:{site.column + 1} {site.operator} "
            f"occurrence={site.occurrence} tests={len(nodes)}"
        )
        scope = Scope.SELECTED if nodes else Scope.WHOLE_SUITE
        with proofs.timings.measure(Phase.MUTANT, scope, identity):
            survived = run_mutant(context, site, nodes, mutant_timeout(proofs.seconds(nodes)))
        if survived is None:
            return None
    return survived


def _judge(
    context: StepContext[JsonT],
    workers: list[StepContext[JsonT]],
    chosen: list[tuple[Site, tuple[str, ...] | None]],
    sources: dict[str, list[str]],
    endings: dict[int, str | None],
) -> list[UncaughtMutant]:
    """Run every chosen mutant and keep those that fail the step.

    Each worker takes the next mutant in ``chosen``'s order that no worker
    has taken, runs its trial in its own copy of the package and proves its
    own shares (:class:`~.baseline.Proofs`), until none is left. Once one
    worker fails, no worker takes another and the error propagates; the verdicts are
    gathered in ``chosen``'s order whatever order the trials ended in.

    Args:
        context: The run, in the package itself.
        workers: Where the trials run (:func:`~.workers.open_workers`).
        chosen: Each mutant with its tests (:func:`~.routing.line_tests`).
        sources: Each changed file's lines, for a mutant no test or no trial ran.
        endings: Populated with each completed trial's outcome, keyed by index.

    Returns:
        Every surviving or uncovered mutant, after all selected work finishes.

    Raises:
        MutationStepError: The first worker's refusal, once every worker has
            ended its trial.
    """
    suite = read_costs(context.hooks.read_text(context.suite_report))
    timings = TrialTimings(context.hooks.now)
    pending = iter(
        [(index, site, tests) for index, (site, tests) in enumerate(chosen) if tests is not None]
    )
    taking = threading.Lock()
    stopped = threading.Event()

    def work(worker: StepContext[JsonT]) -> None:
        """Run trials in one worker's copy until none is left or the step stops.

        Args:
            worker: The worker.
        """
        proofs = Proofs(worker, timings)
        try:
            while True:
                if context.cancelled():
                    raise MutationStepError(
                        MutationErrorCode.INTERRUPTED,
                        "interrupted before taking the next mutant",
                    )
                with taking:
                    taken = None if stopped.is_set() else next(pending, None)
                if taken is None:
                    return
                index, site, tests = taken
                endings[index] = _trial(worker, site, ordered(tests, suite), proofs)
        finally:
            stopped.set()

    try:
        run_on(workers, work)
    finally:
        for line in timings.lines():
            context.hooks.write(line)
    uncaught: list[UncaughtMutant] = []
    for index, (site, tests) in enumerate(chosen):
        original = sources[site.path][site.line - 1].strip()
        if tests is None:
            uncaught.append(_uncaught(site, original, Uncaught.NO_TEST))
        else:
            survived = endings[index]
            if survived is not None:
                uncaught.append(_uncaught(site, survived, Uncaught.SURVIVED))
    return uncaught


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
        MutationStepError: Every refusal :class:`~.context.MutationErrorCode` names.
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
    granted = granted_workers(context.environment)
    dirty = differing_from_head(context, files)
    if dirty:
        raise MutationStepError(
            MutationErrorCode.TREE_DIRTY,
            f"{', '.join(dirty)} differ from HEAD; the step mutates files in place and puts "
            "HEAD's bytes back, so it runs only over committed work",
        )
    chosen, declarations, sources = _choose(context, enumerate_sites(context, files), added, files)
    trials = sum(1 for _, tests in chosen if tests is not None)
    count = max(1, min(granted, trials))
    endings: dict[int, str | None] = {}
    try:
        workers = open_workers(context, count, files)
        uncaught = _judge(context, workers, chosen, sources, endings)
        for worker in workers[1:]:
            verify_restored(worker, files)
    finally:
        cleanup = context._replace(cancelled=not_cancelled)
        if further_workers(count):
            close_workers(cleanup)
        if context.cancelled():
            _abort_interrupted(cleanup, files, started, len(endings), trials)
    context.hooks.write(
        f"mutation: trials ran on {count} worker(s) of the {granted} {WORKERS_VARIABLE} granted, "
        f"{count - 1} in a detached worktree of HEAD beside the package itself"
    )
    _close(context, files, started)
    tally = Tally(
        files=len(files),
        base=base,
        by_tests=sum(1 for _, tests in chosen if tests),
        by_suite=sum(1 for _, tests in chosen if tests == ()),
        by_none=sum(1 for _, tests in chosen if tests is None),
        declarations=declarations,
    )
    for line in render_verdict(tally, uncaught, context.codec.dumps):
        context.hooks.write(line)
    return 1 if uncaught else 0


def _abort_interrupted(
    context: StepContext[JsonT],
    files: list[str],
    started: float,
    ran: int,
    trials: int,
) -> None:
    """Restore mutated files, record diagnostic elapsed time and report an interrupted run.

    Args:
        context: The run, with cancellation cleared so cleanup commands execute normally.
        files: The files the run mutated in place.
        started: When the run began, on the hooks' clock.
        ran: How many mutant trials finished before cancellation.
        trials: How many mutant trials were selected.
    """
    if differing_from_head(context, files):
        argv = ["git", "restore", "--source=HEAD", "--worktree", "--", *files]
        run_or_refuse(context, argv, context.environment, MutationErrorCode.GIT_FAILED)
    context.record_span(round(context.hooks.now() - started))
    context.hooks.write(
        f"mutation: INTERRUPTED: {ran} of {trials} mutant(s) finished before external "
        "cancellation; HEAD's bytes restored; no passing verdict"
    )


def _close(context: StepContext[JsonT], files: list[str], started: float) -> None:
    """Put the package back as the run found it, and record the run's time.

    Args:
        context: The run.
        files: The files the run mutated in place.
        started: When the run began, on the hooks' clock.

    Raises:
        MutationStepError: The refusals of :func:`verify_restored`; the
            boundary's own refusal when it cannot record the span.
    """
    verify_restored(context, files)
    context.record_span(round(context.hooks.now() - started))


def run_in_scratch(
    hooks: MutationHooks,
    codec: JsonCodec[JsonT],
    package_dir: Path,
    python: str,
    suite_report: Path,
    environment: Mapping[str, str],
    record_span: Callable[[int], None],
    cancelled: Callable[[], bool] = not_cancelled,
) -> int:
    """Run the step in a package, in a scratch directory made for it and removed after.

    The one entry both repositories' boundaries call: MCPs' :mod:`.cli` and
    API's test launcher, each with its own hooks, codec and diagnostic span sink.

    Args:
        hooks: The world the step reaches, bound to the package.
        codec: How the package reads and writes JSON.
        package_dir: The package, where every command runs.
        python: The interpreter of the package's environment.
        suite_report: The JUnit report the package's passing suite wrote
            (:attr:`~.context.StepContext.suite_report`).
        environment: The environment the step runs its commands with.
        record_span: Where the step's time goes once it has made mutants.
        cancelled: Returns True once an external cancellation signal has arrived.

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
        suite_report=suite_report,
        environment=environment,
        run_dir=run_dir,
        record_span=record_span,
        cancelled=cancelled,
    )
    try:
        return run_mutation_step(context)
    finally:
        hooks.remove_tree(run_dir)


__all__ = [
    "changed_sources",
    "differing_from_head",
    "enumerate_sites",
    "package_sources",
    "run_in_scratch",
    "run_mutation_step",
    "verify_restored",
]
