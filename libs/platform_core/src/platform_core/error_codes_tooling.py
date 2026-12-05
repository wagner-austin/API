"""What the operator's TOOLS refuse, as opposed to what the services return.

SPLIT OUT OF :mod:`platform_core.error_codes` ON 2026-09-06, when that module
hit the same 600-line ceiling that had produced it two days earlier. The first
split separated VOCABULARY from MACHINERY; this one separates two vocabularies
that were never the same thing and had simply never been told apart.

THE BOUNDARY IS OBSERVABLE, NOT A JUDGEMENT CALL, and it holds in two
independent ways:

1. Every enum here belongs to a ``tools/*`` package -- the cluster submitter,
   the board reader, the two announce bridges, and the MCP transport all of
   them speak; the fleet dispatcher's, the largest, moved to
   :mod:`platform_core.error_codes_fleet` on 2026-09-29 under the same rule.
   Every enum left next door belongs to a service or to the platform itself.

2. NONE of these is ever rendered as an HTTP status. Look at
   :mod:`platform_core.errors`: it carries ``_ERROR_CODE_STATUS``,
   ``_HANDWRITING_STATUS`` and ``_MODEL_TRAINER_STATUS``, and no status map
   for ``Hpc3ErrorCode`` or ``FleetErrorCode`` -- because those are a
   command line's refusal to a person, not a response to a request. That
   asymmetry existed before this file did; the split only wrote it down.

So the rule for the next code, and it needs no taste: does a ``tools/*``
package raise it, and does it reach a human through a terminal rather than a
response body? Then it belongs here.

NOTHING WAS LEFT BEHIND TO REDIRECT OLD IMPORTS. ``platform_core.errors``
already re-exports ``Hpc3ErrorCode`` and ``FleetErrorCode`` and is the
package's public surface, so the ~100 files importing through it did not move.
The nineteen lines that imported these enums from ``error_codes`` directly now
name this module. A re-export that exists only so stale imports keep resolving
is not an interface, and this workspace does not keep one.
"""

from __future__ import annotations

from platform_core.error_codes import ErrorCodeBase


class Hpc3ErrorCode(ErrorCodeBase):
    """Slurm cluster submission and staging error codes.

    Each names one invariant of submitting work to HPC3. There is
    deliberately no generic member: a code that covers everything identifies
    nothing, and the first thing a caller does with one is re-parse the
    message string it was supposed to replace.

    These carry no meaningful HTTP status. They surface through a CLI, and
    ``_default_status_for`` returning 500 for them is correct in the sense
    that nothing consults it.
    """

    # Submission rules -- each maps to one refusal in decode_job_spec.
    PROJECT_UNIMAGED = "PROJECT_UNIMAGED"
    WHEEL_TAG_UNKNOWN = "WHEEL_TAG_UNKNOWN"
    GPU_TYPE_UNPINNED = "GPU_TYPE_UNPINNED"
    IMAGED_COMMAND_NEEDS_A_SHELL = "IMAGED_COMMAND_NEEDS_A_SHELL"
    RUN_REMOVES_IMAGE = "RUN_REMOVES_IMAGE"
    RUN_INPUT_MISSING = "RUN_INPUT_MISSING"
    RUN_INPUT_UNCERTIFIED = "RUN_INPUT_UNCERTIFIED"
    PARTITION_BILLS = "PARTITION_BILLS"
    PARTITION_GPU_MISMATCH = "PARTITION_GPU_MISMATCH"
    GPU_MODEL_EXHAUSTED = "GPU_MODEL_EXHAUSTED"
    PREEMPTIBLE_RUN_UNPROTECTED = "PREEMPTIBLE_RUN_UNPROTECTED"
    REPLAY_EXCEEDS_AFFORDABLE_LOSS = "REPLAY_EXCEEDS_AFFORDABLE_LOSS"
    TIME_LIMIT_EXCEEDS_PARTITION = "TIME_LIMIT_EXCEEDS_PARTITION"

    # Sweeps -- many jobs from one template.
    SWEEP_EXCEEDS_GPU_CEILING = "SWEEP_EXCEEDS_GPU_CEILING"
    SWEEP_EXCEEDS_CPU_CEILING = "SWEEP_EXCEEDS_CPU_CEILING"
    SWEEP_EXCEEDS_JOB_CEILING = "SWEEP_EXCEEDS_JOB_CEILING"

    # Job arrays -- one sbatch call carrying a whole sweep. There is no
    # members-diverge code, deliberately: the array renderer takes the sweep
    # document itself, whose members share the template by construction, so
    # divergence is unrepresentable rather than checked.
    ARRAY_ID_UNPARSABLE = "ARRAY_ID_UNPARSABLE"
    ARRAY_INDICES_EMPTY = "ARRAY_INDICES_EMPTY"

    # Concurrency -- two jobs that would write one file.
    ARTIFACT_ALREADY_IN_FLIGHT = "ARTIFACT_ALREADY_IN_FLIGHT"
    # A live job carries the name being submitted and this ledger has no row
    # for it, so what it writes cannot be read from here (board task
    # 747c391e: a worktree's ledger missed a live array and duplicated it).
    LIVE_JOB_UNRECORDED = "LIVE_JOB_UNRECORDED"
    # The checkout a ledger is shared through cannot be found from a
    # worktree's .git pointer.
    LEDGER_CHECKOUT_UNREADABLE = "LEDGER_CHECKOUT_UNREADABLE"

    # Campaigns -- a set of runs converging on a declared end state.
    CAMPAIGN_MEMBER_HAS_NO_ARTIFACT = "CAMPAIGN_MEMBER_HAS_NO_ARTIFACT"

    # Image builds -- the one job that is submitted from an already-rendered
    # script rather than from a run document.
    IMAGE_BUILD_SCRIPT_UNREADABLE = "IMAGE_BUILD_SCRIPT_UNREADABLE"
    IMAGE_BUILD_NAME_MISMATCH = "IMAGE_BUILD_NAME_MISMATCH"

    # Staging -- the bytes a run is entitled to read.
    DIGEST_MISMATCH = "DIGEST_MISMATCH"
    MANIFEST_FILE_MISSING = "MANIFEST_FILE_MISSING"
    STAGED_DIGEST_UNEXPECTED = "STAGED_DIGEST_UNEXPECTED"
    # A manifest records the digest of the bytes ON DISK. When those differ
    # from the repository's copy of the same tracked path, the record is
    # accurate about what was staged and cannot be reproduced by anyone on
    # another checkout. Measured 2026-09-09 across every staging manifest in
    # tools/hpc3/runs: three files, all with CRLF digests against LF blobs.
    # --expect-from cannot see it, because the manifest and the
    # expected-digest record are both written from the same working tree and
    # agree with each other by construction.
    STAGE_SOURCE_NOT_REPRODUCIBLE = "STAGE_SOURCE_NOT_REPRODUCIBLE"

    # Budget -- our own share of a shared machine, capped before and during.
    BUDGET_PROJECTION_EXCEEDED = "BUDGET_PROJECTION_EXCEEDED"
    BUDGET_CONSUMPTION_EXCEEDED = "BUDGET_CONSUMPTION_EXCEEDED"

    # Bootstrap -- creating the FIRST environment, which capture then probes.
    #
    # These refuse on the creating path, about what the command itself just
    # built, rather than gating a project that already runs. That distinction
    # is the point: every other code here can only ever fire at somebody who
    # has finished, which is how a system accumulates refusals and no
    # on-ramps.
    BOOTSTRAP_ENV_EXISTS = "BOOTSTRAP_ENV_EXISTS"
    BOOTSTRAP_PYTHON_MISMATCH = "BOOTSTRAP_PYTHON_MISMATCH"

    # Registration -- writing a project into the registry, the last on-ramp
    # step. One code for every unmet precondition because the refusal names
    # ALL of them in one message: a registration discovered one red check at a
    # time is the defect the command exists to remove.
    REGISTRATION_INCOMPLETE = "REGISTRATION_INCOMPLETE"

    # Preflight -- validating a job against the live scheduler before running it.
    PREFLIGHT_REJECTED = "PREFLIGHT_REJECTED"
    PREFLIGHT_UNPARSABLE = "PREFLIGHT_UNPARSABLE"
    ENV_PATH_MISSING = "ENV_PATH_MISSING"
    ENV_PACKAGE_MISMATCH = "ENV_PACKAGE_MISMATCH"
    ENV_PROBE_UNREADABLE = "ENV_PROBE_UNREADABLE"
    # An environment whose interpreter belongs to another installation: a host
    # environment not built on its own interpreter, or an image environment
    # whose interpreter lives on a mounted filesystem rather than in the image.
    # Raised by bootstrap, preflight and image capture alike, because the
    # borrowed interpreter breaks all three the day its owner is deleted.
    ENV_INTERPRETER_BORROWED = "ENV_INTERPRETER_BORROWED"
    # A run that names the commit its payload runs, where the cluster checkout
    # it runs from is at another commit. Measured on cleargbm P6 rung 5: its
    # document declared the submitter's HEAD 20d9159, a commit the cluster
    # clone had never fetched, while the sweep ran 80221ea. The second code is
    # the checkout's answer arriving in a shape the check cannot read, which
    # must never be mistaken for either verdict.
    REPO_COMMIT_NOT_HEAD = "REPO_COMMIT_NOT_HEAD"
    REPO_COMMIT_PROBE_UNREADABLE = "REPO_COMMIT_PROBE_UNREADABLE"
    # A run whose command starts a Python module (``python -m``) that its
    # environment cannot start: measured on the registered mi image v23,
    # built from fab1d991, which predates cartridge_composition_sweep (board
    # task 2c8161a3). The second code is the environment's answer arriving in
    # a shape the check cannot read, never mistaken for either verdict.
    ENTRYPOINT_NOT_INSTALLED = "ENTRYPOINT_NOT_INSTALLED"
    ENTRYPOINT_PROBE_UNREADABLE = "ENTRYPOINT_PROBE_UNREADABLE"
    # An image whose environment cannot say which commit built it, or names
    # one the project's repository does not hold: either way the code a run
    # would execute cannot be compared with the submitter's, so whether its
    # numbers come from older code than the submitter believes is unknown
    # (board task 7aab32ef). The third is git failing to answer the
    # comparison once the commit is known.
    ENTRYPOINT_IMAGE_UNSTAMPED = "ENTRYPOINT_IMAGE_UNSTAMPED"
    ENTRYPOINT_IMAGE_COMMIT_UNKNOWN = "ENTRYPOINT_IMAGE_COMMIT_UNKNOWN"
    ENTRYPOINT_DRIFT_UNREADABLE = "ENTRYPOINT_DRIFT_UNREADABLE"

    # Workspace configuration -- the one document every command reads.
    WORKSPACE_PROJECT_UNKNOWN = "WORKSPACE_PROJECT_UNKNOWN"
    RUN_FIELD_UNKNOWN = "RUN_FIELD_UNKNOWN"

    # Cluster selection -- which measured machine the rules come from.
    CLUSTER_UNKNOWN = "CLUSTER_UNKNOWN"
    PARTITION_UNKNOWN = "PARTITION_UNKNOWN"

    # Cluster interaction.
    REMOTE_COMMAND_FAILED = "REMOTE_COMMAND_FAILED"
    SACCT_FIELD_UNPARSABLE = "SACCT_FIELD_UNPARSABLE"


class McpClientErrorCode(ErrorCodeBase):
    """Calling one MCP tool over HTTP -- the transport, and nothing above it.

    Split out of :class:`BoardWatchErrorCode` on 2026-09-05, when a second
    package started calling MCP tools and the transport half of that enum
    turned out never to have been board-specific. The first three describe
    the EXCHANGE: the endpoint refusing, the endpoint accepting and the tool
    failing, and the endpoint answering in a shape no MCP client can read;
    the fourth is a URL whose exchange the client's deadline cannot bound.
    What a particular tool's ANSWER should look like stays with whoever parses
    it -- the board's rendered-prose grammar codes are still next door,
    because a fleet-dispatch caller reading JSON cannot hit them.

    Same discipline as its siblings: no generic member.
    """

    # HTTP_STATUS is the endpoint refusing (401 on a rotated key is the case
    # that actually happens); RPC_ERROR is the endpoint accepting and the tool
    # itself failing. Merging them would send a reader to the wrong layer.
    HTTP_STATUS = "HTTP_STATUS"
    RPC_ERROR = "RPC_ERROR"
    RESPONSE_NOT_EVENT_STREAM = "RESPONSE_NOT_EVENT_STREAM"
    # URL_NOT_HTTP is the one scheme the exchange deadline cannot bound being
    # asked for: every declared endpoint is http on loopback or the tailnet.
    URL_NOT_HTTP = "URL_NOT_HTTP"


class BoardWatchErrorCode(ErrorCodeBase):
    """Subscribing a shell to the corvis agent board's change feed.

    A sibling of :class:`FleetErrorCode` rather than a section of it, because
    the two fail at different layers. Fleet's codes are about a machine having
    or not having a resource. These are about a RENDERED TEXT CONTRACT holding
    or not holding: ``task_events`` answers in prose built for a model to
    read, so every field this package needs is recovered by parsing rather
    than by reading a JSON key. When that parse fails the useful question is
    which part of the grammar moved, and a code per part is what answers it.

    Same discipline as its siblings: no generic member. A code that covers
    everything identifies nothing.
    """

    # Configuration -- what the shell must be given before it can call at all.
    # Separate members rather than one CONFIG_ERROR because the operator fixes
    # them in different places: one is a container's environment, the other is
    # a row in the tenants table.
    API_KEY_MISSING = "API_KEY_MISSING"
    TENANT_ID_MISSING = "TENANT_ID_MISSING"

    # Transport codes used to live here. They moved to
    # :class:`McpClientErrorCode` on 2026-09-05 with the client itself: an
    # endpoint refusing and a tool erroring are properties of MCP-over-HTTP,
    # not of this board, and a second caller needed the same three.

    # The rendered contract -- one code per element of the grammar, because
    # each is produced by a different function on the server and so can move
    # independently. Recorded 2026-09-05: a watcher scraping the cursor with a
    # regex for ``nextCursor`` never matched the real footer, which spells it
    # ``next cursor:``. It advanced no cursor and silently replayed the same
    # events forever, and a single MALFORMED_RESPONSE code would not have said
    # which half was wrong.
    EVENT_LINE_MALFORMED = "EVENT_LINE_MALFORMED"
    FOOTER_MISSING = "FOOTER_MISSING"
    FOOTER_MALFORMED = "FOOTER_MALFORMED"

    # Added 2026-09-07, when the server contract this package reads CHANGED.
    # Until ``edfa06ec`` a cursor came only on a FULL page, so a short page's
    # events were re-served on every poll forever; the fix makes every
    # NON-EMPTY page carry its last row's cursor. This package now walks on
    # that guarantee, which means a non-empty page arriving WITHOUT a cursor
    # is the server contradicting itself. Raising is deliberate: returning
    # early there would silently reinstate the original replay bug, and a
    # watcher that hides a regression reports silence -- indistinguishable
    # from a quiet board, which is the failure this package exists to remove.
    PAGE_WITHOUT_CURSOR = "PAGE_WITHOUT_CURSOR"


class CommitScopeErrorCode(ErrorCodeBase):
    """Checking that a commit carries only the paths its author declared.

    The git index is shared mutable state with no lock, and ``git commit``
    takes ALL of it -- so anything another session stages between your ``git
    add`` and your ``git commit`` ships under your message and your
    authorship. Measured twice in three hours on 2026-09-04/05: ``9d945451``
    swept another session's staged deletions, and ``09d2a04b`` did the same
    through ``--amend``.

    These codes cover only what can FAIL, which is a smaller set than what
    can be REFUSED. A commit carrying undeclared paths is a decision this
    package returns, not an exception it raises -- the caller is a git hook
    and its answer is an exit code. What raises is the environment being
    unable to answer the question at all.

    Same discipline as its siblings: no generic member. A code that covers
    everything identifies nothing.
    """

    # The two ways git itself cannot answer. Separate members because the
    # operator fixes them in different places: one is a broken or absent git,
    # the other is running the hook somewhere that is not a work tree.
    GIT_INDEX_UNREADABLE = "GIT_INDEX_UNREADABLE"
    GIT_REPO_ROOT_UNRESOLVED = "GIT_REPO_ROOT_UNRESOLVED"

    # The two ways a DECLARATION cannot mean anything, both of which would
    # otherwise fail open. git reports staged paths repo-relative with forward
    # slashes, so an absolute entry and an entry climbing out of the tree can
    # never match one -- and an entry that matches nothing silently widens
    # nothing while looking like protection. Refusing at decode is the only
    # point where the author is still present to fix it.
    SCOPE_ENTRY_NOT_RELATIVE = "SCOPE_ENTRY_NOT_RELATIVE"
    SCOPE_ENTRY_ESCAPES_REPO = "SCOPE_ENTRY_ESCAPES_REPO"


class BoardBridgeErrorCode(ErrorCodeBase):
    """What ANY bridge announcing terminal work on the board can get wrong.

    Shared by every bridge that reads its identity and standing task through
    :mod:`platform_core.board` (``tools/ci-wake``, ``tools/lock-wake``,
    ``tools/fleet-health-wake``), so no two describe the same condition
    differently. A bridge's own domain failures stay in its own enum below --
    this holds only what the shared code raises.
    """

    # Configuration: the standing task announcements land in. Required, not
    # discovered -- an announcement posted to a guessed task is one nobody
    # subscribed to, which reads exactly like the bridge working.
    TASK_ID_MISSING = "TASK_ID_MISSING"


class CiWakeErrorCode(ErrorCodeBase):
    """Announcing GitHub Actions verdicts on the agent board.

    The third bridge, and the first whose upstream is neither a cluster nor
    this machine. It shares the board layer with the other two -- transport
    is :class:`McpClientErrorCode`'s, credentials
    :class:`BoardWatchErrorCode`'s, the standing task
    :class:`BoardBridgeErrorCode`'s -- so what is left here is the two things
    only a CI bridge touches: the ``gh`` boundary, and the enrolment record a
    ``pre-push`` hook writes.
    """

    # ``gh`` exited non-zero, or is not installed, or is not logged in. NOT
    # narrowed into three codes: the CLI reports all three on stderr and the
    # operator's fix is the same first step (`gh auth status`), so splitting
    # them would be a taxonomy the message already carries better.
    GH_COMMAND_FAILED = "GH_COMMAND_FAILED"

    # A push was enrolled under a value that cannot address anything --
    # a repository that is not ``owner/name``, or a sha that is not 40 hex
    # characters. Refused at ENROLMENT rather than at announcement time, so
    # the push that typed it hears about it instead of a bridge three
    # minutes later that cannot say whose push it was.
    ENROLMENT_FIELD_MALFORMED = "ENROLMENT_FIELD_MALFORMED"

    # git could not peel the pushed object to a commit, or could not list or
    # read the workflows in it (MCPs board task 24547f50). Whether a run can
    # exist for a push is read from that commit's own workflows, so a push
    # whose commit cannot be read cannot be judged, and is refused rather
    # than enrolled blind or skipped.
    PUSHED_COMMIT_UNREADABLE = "PUSHED_COMMIT_UNREADABLE"

    # A workflow's ``on:`` block is written in a shape the trigger reader
    # does not read: a flow mapping, a key GitHub's push filter does not
    # define, a pattern operator beyond ``*`` and ``**``. Named with the file
    # and line, because a reader that skipped what it could not read would
    # decide "no workflow runs" for exactly the workflow it never read.
    WORKFLOW_TRIGGER_UNREAD = "WORKFLOW_TRIGGER_UNREAD"


class LockWakeErrorCode(ErrorCodeBase):
    """Reading a fleet-lock journal that lives on another host.

    ``tools/lock-wake`` follows the hub's journal as a local file and, since
    MCPs board task 03590bf9, diphtheria's over ssh, because every deploy now
    takes its fleet lock there. A local read's failures are the filesystem's
    own; what is here is what only the remote read can get wrong.
    """

    # ssh exited non-zero: the host was unreachable, the key was refused, or
    # the journal is absent or unreadable there. One code, because ssh and
    # ``stat`` report each on stderr, which the message carries, and the
    # first step is the same: run the same ssh by hand.
    REMOTE_JOURNAL_UNREADABLE = "LOCK_WAKE_REMOTE_JOURNAL_UNREADABLE"

    # ssh exited 0 but the output did not open with the journal's size in
    # bytes, so no position can be checked against it. Never read as an
    # empty journal: that would hold the cursor still and report quiet.
    REMOTE_JOURNAL_MALFORMED = "LOCK_WAKE_REMOTE_JOURNAL_MALFORMED"


class SessionLabelErrorCode(ErrorCodeBase):
    """Resolving the acting session's board label against the ledger.

    Shared by every enrolling tool that records who asked for work --
    ``hpc3`` at submit, ``ci-wake`` at ``pre-push`` -- through
    :mod:`platform_core.session_label`, so the two cannot describe the same
    refusal differently. Transport is :class:`McpClientErrorCode`'s; what is
    here is what the resolution itself can find wrong.
    """

    # ``BOARD_AGENT_LABEL`` names a label other than the one the board bound
    # to the acting session. The twin of the board's own
    # ``TASK_IDENTITY_MISMATCH``, raised at enrolment so the wrong name is
    # refused before a bridge posts under it (MCPs board task 3843d29f).
    LABEL_MISMATCH = "SESSION_LABEL_MISMATCH"

    # ``CLAUDE_CODE_SESSION_ID`` is set to something the harness could not
    # have written, so the board cannot be asked about it.
    SESSION_ID_MALFORMED = "SESSION_ID_MALFORMED"

    # The stack's ``.env`` carries no taskboard key or no operator tenant, so
    # the board cannot be asked at all. Named separately from
    # :class:`BoardWatchErrorCode`'s pair because the fix is in a different
    # place: that file, not the shell that runs a poller.
    CREDENTIALS_MISSING = "SESSION_LABEL_CREDENTIALS_MISSING"


class StackEndpointErrorCode(ErrorCodeBase):
    """Reading where the MCPs stack's services are reached from this machine.

    Shared by every tool here that calls the stack -- the session-label
    resolution and the board pollers -- through
    :mod:`platform_core.stack_endpoints`, the one reader of the MCPs
    repository's ``scripts/fleet/stack-endpoints.json``.
    """

    # The declaration carries no non-empty url for the service asked about,
    # so there is nowhere to call. The declaration is the one place the
    # stack's addresses are written since the hub stopped forwarding loopback
    # ports (MCPs board task c6fc4882), so no address is assumed instead.
    UNDECLARED = "STACK_ENDPOINT_UNDECLARED"

    # The MCPs placement does not put the service on exactly one host, so
    # there is no one machine whose address the url carries (MCPs board task
    # 50381dd9).
    UNPLACED = "STACK_ENDPOINT_UNPLACED"

    # The roster's file for the host the service is placed on names no
    # tailnetIp, the one place a machine's address is written.
    UNADDRESSED = "STACK_ENDPOINT_UNADDRESSED"


class MaketoolsErrorCode(ErrorCodeBase):
    """What the Makefile recipes' launcher (``tools/maketools``) refuses.

    The package runs under the SYSTEM interpreter before any venv exists,
    which is why its codes live here beside the other tooling enums rather
    than in a module of its own: ``platform_core.errors`` is the one error
    module the monorepo permits, and it is stdlib-importable by path.
    """

    # The command line a recipe passed is not one the launcher recognises,
    # or carries arguments the command does not take. Named separately from
    # a command's own refusals because the fix is in the Makefile, not in
    # the machine.
    USAGE = "MAKETOOLS_USAGE"

    # The process snapshot could not be taken or did not have the shape the
    # reaper reads (``/proc/stat`` carried no ``btime``). The sweep that
    # needed it does not run rather than running over an empty table and reporting nothing stale.
    PROCESS_TABLE = "MAKETOOLS_PROCESS_TABLE"

    # A recipe's prerequisite executable (``poetry``, ``uv``) is not on the
    # PATH. Refused before the recipe runs a dozen lines that would each
    # fail with "not recognized", and the message carries the install hint
    # the Makefile used to print.
    TOOL_MISSING = "MAKETOOLS_TOOL_MISSING"

    # A first-party wheel or a virtual environment the recipe was told to
    # use is not where it was told it would be: no wheel under the crate's
    # ``target/wheels``, no ``.venv`` executable of the requested name.
    ARTIFACT_MISSING = "MAKETOOLS_ARTIFACT_MISSING"

    # A lift refresh was asked for an MCPs commit the named checkout does not
    # hold, or for a source path that commit does not carry (MCPs board task
    # 1b152218). Nothing is written until every lifted file has been read, so
    # the refusal leaves the lock and the lifted files as they were.
    LIFT = "MAKETOOLS_LIFT"

    # ``make align-commit`` could not move this main checkout to the named
    # commit: the tree is dirty, the commit is not on origin/main, or a
    # local commit the move would drop is not carried by the target and was
    # not named in DROP (MCPs board task f2f89c69). Nothing moved.
    ALIGN = "MAKETOOLS_ALIGN"

    # A package's ``poetry.lock`` is not the one its declarations resolve
    # to: ``poetry check --lock`` refuses it against the package's own
    # ``pyproject.toml``, or a path dependency's declared dependencies are
    # not the ones ``paths-lock.json`` records the lock was resolved against
    # (MCPs board task 972ea464). A check verifies the committed lock and
    # never re-resolves it, so the fix is ``run.py lock`` in that package and
    # a commit of both files.
    LOCK_STALE = "MAKETOOLS_LOCK_STALE"

    # ``CHECK_RESULTS_DIRECTORY`` was set to an empty or blank string, so the
    # runner has no valid directory to write its structured report into
    # (MCPs board task dc4da9cc).
    CHECK_RESULTS_UNSET = "MAKETOOLS_CHECK_RESULTS_UNSET"

    # A report inside ``.check-results`` broke its own contract (an absolute
    # path in JUnit XML, or a non-record line in a mypy JSON report), so the
    # summary writer refused rather than reporting a false clean run
    # (MCPs board task dc4da9cc).
    CHECK_REPORT = "MAKETOOLS_CHECK_REPORT"

    # ``mypy --output json`` wrote a non-JSON prose line (a usage error or
    # crash), so ``mypy-results`` printed it and wrote no report
    # (MCPs board task dc4da9cc).
    MYPY_OUTPUT = "MAKETOOLS_MYPY_OUTPUT"


class MutationErrorCode(ErrorCodeBase):
    """What the mutation step of ``tools/maketools`` refuses (MCPs board task e52e5148).

    The values are MCPs' own (``mcp_shared_py.mutation.context`` and
    mcp-shared's ``src/mutation/step.ts``), so a reader of any of the three
    steps' logs reads one vocabulary. Each refusal stops the step before a
    verdict: none of them is a surviving mutant, which the step reports as a
    failed run instead.
    """

    # ``refs/remotes/origin/main`` names no commit, so nothing says what the
    # checked commit adds. A fleet check stages it when the project's
    # registry entry declares ``base_branch``; a checkout has it after a fetch.
    BASE_UNAVAILABLE = "MUTATION_BASE_UNAVAILABLE"

    # The package's ``pyproject.toml`` declares no sources under
    # ``[tool.coverage.run]`` (``source`` absent, empty or not an array of
    # strings, or ``omit`` not one): the step mutates the files coverage
    # measures, so it reads them from that one declaration (MCPs board task
    # 9c456c33).
    SOURCES_UNDECLARED = "MUTATION_SOURCES_UNDECLARED"

    # A git question the step needs answered failed after the base resolved.
    GIT_FAILED = "MUTATION_GIT_FAILED"

    # A changed source file differs from ``HEAD``: the step mutates files in
    # place and puts ``HEAD``'s bytes back, so it runs over committed work only.
    TREE_DIRTY = "MUTATION_TREE_DIRTY"

    # cosmic-ray failed to enumerate or apply a mutant, or its worker ended
    # other than normally, so the mutant was judged by nothing.
    COSMIC_RAY_FAILED = "MUTATION_COSMIC_RAY_FAILED"

    # coverage could not report the suite's per-test contexts, so nothing
    # says which tests run a changed line.
    COVERAGE_UNAVAILABLE = "MUTATION_COVERAGE_UNAVAILABLE"

    # A set of tests failed with no mutant applied, which would read every
    # mutant they run as killed.
    BASELINE_FAILED = "MUTATION_BASELINE_FAILED"

    # A baseline round's JUnit report holds a case naming no file or no
    # time, or names no case in a file the round ran, so nothing says what
    # that file's share of the tests costs, which orders a mutant's files
    # and sets its timeout (MCPs board task 3b386c0d).
    BASELINE_UNREPORTED = "MUTATION_BASELINE_UNREPORTED"

    # The package's prepare command, which derives files from its sources,
    # failed over the restored sources. API's packages name none today; the
    # code is here because the lifted core can raise it.
    PREPARE_FAILED = "MUTATION_PREPARE_FAILED"

    # cosmic-ray left a mutated file differing from ``HEAD``; the step put
    # ``HEAD``'s bytes back before refusing.
    TREE_NOT_RESTORED = "MUTATION_TREE_NOT_RESTORED"

    # The step's time could not be recorded where its check reads it. MCPs'
    # boundary raises it when maketools' record-span fails; it is here so
    # every code the lifted core names has a member of the same value.
    SPAN_UNRECORDED = "MUTATION_SPAN_UNRECORDED"

    # The span file check-budget reads holds a line that is not
    # ``<whole seconds> <epoch seconds it ended> <bounded span name>``.
    SPAN_UNREADABLE = "MUTATION_SPAN_UNREADABLE"

    # The bound the step holds itself to could not be read. MCPs' boundary
    # raises it when maketools' span-bound fails; API's reads its bound from
    # ``maketools.bounded_spans`` in process, so it is here because the
    # lifted core names it.
    BOUND_UNREAD = "MUTATION_BOUND_UNREAD"

    # The step's bound passed with mutants not yet run: it started no
    # further trial, put ``HEAD``'s bytes back, and named each mutant it did
    # not run (MCPs board task 3b386c0d).
    OVER_BOUND = "MUTATION_OVER_BOUND"


__all__ = [
    "BoardBridgeErrorCode",
    "BoardWatchErrorCode",
    "CiWakeErrorCode",
    "Hpc3ErrorCode",
    "LockWakeErrorCode",
    "MaketoolsErrorCode",
    "McpClientErrorCode",
    "MutationErrorCode",
    "SessionLabelErrorCode",
]
