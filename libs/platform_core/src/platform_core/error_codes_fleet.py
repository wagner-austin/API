"""What the fleet dispatcher refuses: :class:`FleetErrorCode`, alone.

SPLIT OUT OF :mod:`platform_core.error_codes_tooling` ON 2026-09-29, when a
new member (``NODE_STACK_MISMATCH``, MCPs board task 554bffc1) took that
module past the 600-line ceiling. The fleet's vocabulary was already the
largest there, about a third of the file, and it is the one that grows with
every capability a node can declare, so it is the one that leaves. The rule
:mod:`platform_core.error_codes_tooling` states still decides where a code
belongs; this module is that rule's fleet half.

``platform_core.errors`` re-exports the class as the package's public
surface, as it did before; the few modules that imported it from
``error_codes_tooling`` directly now name this module, and nothing is left
behind to redirect them.
"""

from __future__ import annotations

from platform_core.error_codes import ErrorCodeBase


class FleetErrorCode(ErrorCodeBase):
    """Dispatching work to the machines on the tailnet.

    A sibling of :class:`Hpc3ErrorCode` rather than a section of it, because
    the two answer to different schedulers. HPC3 has Slurm: partitions, QOS
    ceilings, preemption, service units. A workstation on the tailnet has none
    of those and is bounded instead by the thing Slurm never has to think
    about -- somebody is sitting at it. Folding these into the Slurm enum
    would put codes there that can never fire on a cluster, and the first
    reader to meet ``NODE_OWNER_RESERVED`` in a Slurm traceback would have to
    work out that it cannot happen.

    Same discipline as its sibling: no generic member. A code that covers
    everything identifies nothing.
    """

    # Capacity -- the local analogue of GPU_MODEL_EXHAUSTED, and it exists for
    # the same measured reason. Admissible and going-to-finish are different
    # questions: on 2026-09-04 two overlapping suites on one box held 66
    # processes and 77.9 GB of commit while doing no work at all.
    NODE_MEMORY_EXHAUSTED = "NODE_MEMORY_EXHAUSTED"
    NODE_DISK_EXHAUSTED = "NODE_DISK_EXHAUSTED"
    NODE_OWNER_RESERVED = "NODE_OWNER_RESERVED"
    # The node is running on its battery (MCPs board task 3268afdf). Distinct
    # from NODE_OWNER_RESERVED because nobody capped it and nothing it holds
    # is short: it has the room and is the right kind of machine, and a check
    # placed there drains the battery it runs on. Measured 2026-11-03 on
    # loki, a laptop off its charger: 23 to 32 W through back-to-back NixOS
    # VM checks, 35 percent falling to 30 in seven minutes. It clears when
    # the node is back on mains, with no edit.
    NODE_ON_BATTERY = "NODE_ON_BATTERY"
    # The node answers ssh over the tailnet but reaches neither package index
    # a check's setup downloads from (MCPs board task e70cdf05). Distinct from
    # NODE_UNREACHABLE, which is the hub failing to reach the node: here the
    # node answers and cannot reach out. Measured 2026-11-25 on lavender, which
    # had lost its IPv4 lease to the LAN's DHCP: ssh answered, `curl
    # https://pypi.org/simple/pip/` failed 'Could not resolve host', and the
    # queue kept sending it checks whose setup then failed as the package's
    # own red. It clears when either index answers again, with no edit.
    NODE_EGRESS_LOST = "NODE_EGRESS_LOST"
    NODE_UNREACHABLE = "NODE_UNREACHABLE"
    # Distinct from NODE_UNREACHABLE, and the distinction is the whole point:
    # "was never asked" is not "did not answer". A node the workspace declares
    # disabled is deliberately off -- travelling, unprovisioned, retired --
    # and dispatching to it is a request that should never have left the
    # ground, not a fault to investigate on the tailnet.
    NODE_DISABLED = "NODE_DISABLED"
    # The node lacks a tag the project requires (MCPs board task 41f45bd7):
    # its platform is the other dialect, or the project needs a CUDA device
    # and the node declares none. Distinct from the three capacity codes
    # because no amount of waiting changes it, and from NODE_DISABLED because
    # the node is on and fine -- it is the wrong kind of machine for this
    # suite, and the answer is another node, never this one later.
    NODE_LACKS_TAG = "NODE_LACKS_TAG"
    # The project names the one node it runs on, and this is another (MCPs
    # board task bf7a9460): MCPs/execution-served-diphtheria reads that
    # host's own search container on 127.0.0.1, which no other node can
    # reach, and no tag singles a host out. Distinct from NODE_LACKS_TAG
    # because the node is the right kind and still never the answer: only
    # the named node is.
    NODE_NOT_PINNED = "NODE_NOT_PINNED"
    # A host target was asked of a project whose registry entry declares none
    # (MCPs board task 57791f39): its node, workers and deadline are written
    # nowhere, so there is no node whose account the target could run on.
    HOST_TARGET_UNDECLARED = "HOST_TARGET_UNDECLARED"
    # The session ledger's fleet arm (MCPs board task 5a3865bf). The agent
    # reads a node's ~/.claude/sessions/<pid>.json records over ssh and hands
    # them to `task_session_observe`. A record that is not the shape the
    # harness writes is refused by name rather than recorded with a field
    # invented for it -- the ledger's whole value is that every row is a
    # fact somebody can trace to a file.
    SESSION_RECORD_UNREADABLE = "SESSION_RECORD_UNREADABLE"
    # A record that names its own machine (`pidDomain`, 2.1.270 onward) and
    # names a different one than the node it was read from. That is
    # corruption, not a remote session, and recording it under the node's
    # name would be the ledger's first lie -- the same refusal pcsession-mcp
    # makes for the hub's own directory.
    SESSION_MACHINE_MISMATCH = "SESSION_MACHINE_MISMATCH"

    # The lease -- one project's environment, mutated by one dispatch at a
    # time. This is the code that answers the incident the package was written
    # for: `poetry sync` reinstalling a package under a live interpreter.
    LEASE_HELD = "LEASE_HELD"
    LEASE_NOT_HELD = "LEASE_NOT_HELD"
    LEASE_EXPIRED = "LEASE_EXPIRED"
    # Distinct from LEASE_HELD, because the two send a reader in opposite
    # directions. A held environment is per node and the answer is another
    # node; a held fleet-wide resource -- the one `corvis_test` every MCPs
    # database suite migrates -- has no second copy anywhere, so the only
    # answer is to wait. One code would send half its readers hunting for
    # capacity that could not have helped.
    RESOURCE_HELD = "RESOURCE_HELD"

    # Toolchain -- what a node must already have to be dispatched to.
    # Measured 2026-09-04: `make` was present on one node of three.
    NODE_TOOL_MISSING = "NODE_TOOL_MISSING"
    NODE_PYTHON_MISMATCH = "NODE_PYTHON_MISMATCH"
    # Node.js older than the projects' floor. Measured 2026-09-25: serendipity
    # carried v18.13.0 and was dispatched to, because node was judged on
    # presence alone.
    NODE_NODEJS_MISMATCH = "NODE_NODEJS_MISMATCH"
    # A node's elevated runner whose ssh session does not hold an
    # administrator's token: every build it launched at RunLevel Highest
    # would fail to register, so it claims nothing (MCPs board task
    # a98d7083).
    NODE_NOT_ELEVATED = "NODE_NOT_ELEVATED"

    # Staging -- the bytes the node is entitled to run.
    STAGE_DIGEST_MISMATCH = "STAGE_DIGEST_MISMATCH"
    STAGE_ARCHIVE_UNREADABLE = "STAGE_ARCHIVE_UNREADABLE"

    # The tree a dispatch has to carry. A project is not self-contained here:
    # its pyproject names path dependencies, and its Makefile calls a launcher
    # at the repository root. Measured 2026-09-04, the first dispatch that
    # reached a node staged the project alone and could not have resolved its
    # own lockfile.
    PROJECT_MANIFEST_MISSING = "PROJECT_MANIFEST_MISSING"
    PROJECT_MANIFEST_UNREADABLE = "PROJECT_MANIFEST_UNREADABLE"
    PROJECT_DEPENDENCY_ESCAPES_ROOT = "PROJECT_DEPENDENCY_ESCAPES_ROOT"

    # Exporting one commit of a project for the queue's node lane (MCPs board
    # task fd5cabfa, A2). Five codes, split where the reader's next action
    # splits: a project the registry declares without a remote is a
    # registry line to write; a sha the remote does not have is a push the
    # submitter has not made; a fetch or archive that failed for any other
    # reason is git's own words, a network question on the hub; and a job
    # whose tags disagree with the registry's declaration for its project is
    # a submitter that copied the wrong line, refused rather than run under
    # the wrong capability.
    PROJECT_REMOTE_MISSING = "PROJECT_REMOTE_MISSING"
    SHA_NOT_ON_REMOTE = "SHA_NOT_ON_REMOTE"
    EXPORT_FAILED = "EXPORT_FAILED"
    PROJECT_TAGS_MISMATCH = "PROJECT_TAGS_MISMATCH"
    # A project spec a check carries in place of a registry file (MCPs mig
    # 1139, board task 30ca8546) that this runner's project schema does not
    # decode, or that names a tag, remote or resource the rolled registry
    # does not declare: the submitter's render to fix, refused, never run.
    PROJECT_SPEC_INVALID = "PROJECT_SPEC_INVALID"
    # The fifth, added for the companion repositories a project's export
    # carries beside it (MCPs board task 0515040d): a declared ref the
    # companion's remote does not serve. Distinct from SHA_NOT_ON_REMOTE,
    # and the split is the same one the four above are split on. A sha the remote lacks is
    # the SUBMITTER's unpushed commit, one `git push` from checkable by the
    # session that submitted it; a ref the remote lacks was written into
    # the registry and is wrong for every job of that project until somebody
    # edits that line. Sending the second reader to look for their own
    # unpushed work would waste the one fact the refusal has.
    COMPANION_REF_NOT_ON_REMOTE = "COMPANION_REF_NOT_ON_REMOTE"
    # The sixth (MCPs board task 8454b6a9): an install step the registry
    # declares today names a path the exported commit does not contain,
    # because the step was declared after the commit was made. Measured
    # 2026-09-26: packages/db at a 2026-09-21 commit ran 'bash
    # scripts/testdb-setup.sh' and closed exit 127, which read as a broken
    # commit. It is neither the commit nor the submitter: today's registry
    # cannot build that commit, so it is refused before any lease.
    INSTALL_PATH_NOT_IN_COMMIT = "INSTALL_PATH_NOT_IN_COMMIT"
    # The seventh (MCPs board task 579a5ab0): a remote that refused the
    # credential the hub's git sent it, or asked for one the hub's
    # credential helper did not answer. Never sent again: the next attempt
    # carries the same credential and is refused the same way, and neither
    # the commit nor a registry line is wrong. On 2026-10-20 diphtheria's gh
    # login was rejected, and every job of the proof of ae154507f was sent
    # three times and refused EXPORT_FAILED with git's 'could not read
    # Username', which read as a network fault and was broadcast as the
    # repository having gone private. The fix is on the control host, so
    # the code names that.
    REMOTE_CREDENTIAL_REJECTED = "REMOTE_CREDENTIAL_REJECTED"

    # Dispatch and its record.
    DISPATCH_FAILED = "DISPATCH_FAILED"
    # Distinct from DISPATCH_FAILED, which is work that ran and exited
    # non-zero. This is work that never started: a launch reported success
    # while nothing ran, and the ledger recorded a run that did not exist.
    DISPATCH_NOT_LAUNCHED = "DISPATCH_NOT_LAUNCHED"
    # An unstarted claim two live runs could be; refused, never guessed (MCPs task 5a4f9b3e).
    DISPATCH_CLAIM_AMBIGUOUS = "DISPATCH_CLAIM_AMBIGUOUS"
    RUN_RESULT_UNREADABLE = "RUN_RESULT_UNREADABLE"
    RUN_UNKNOWN = "RUN_UNKNOWN"
    LEDGER_ROW_UNPARSABLE = "LEDGER_ROW_UNPARSABLE"
    FEED_EVENT_UNPARSABLE = "FEED_EVENT_UNPARSABLE"

    # Workspace configuration -- the one document every command reads.
    WORKSPACE_NODE_UNKNOWN = "WORKSPACE_NODE_UNKNOWN"
    WORKSPACE_PROJECT_UNKNOWN = "WORKSPACE_PROJECT_UNKNOWN"

    # The corvis dispatch queue, which a runner on the hub claims work from.
    # Two codes, split where a reader's next action splits: a malformed
    # ANSWER means the tool's contract moved and the fix is in the MCP
    # package, while a queue job naming something this workspace does not
    # declare means the registry here is behind and the fix is a config
    # line. One code would send half its readers to the wrong repository.
    QUEUE_ANSWER_MALFORMED = "QUEUE_ANSWER_MALFORMED"
    QUEUE_CREDENTIALS_MISSING = "QUEUE_CREDENTIALS_MISSING"
    # The queue (or the board beside it) gave NO answer: the connection was
    # refused, reset or timed out before any HTTP status came back. Distinct
    # from an answer the runner cannot use, because a serving node runner
    # asks again at its next poll instead of ending: a deploy recreating
    # mcp-fleet refuses every call for a minute or two, and on 2026-10-05 one
    # such refusal at 11:54:58Z cost row bde22e57 a whole tick (MCPs board
    # task 8993c306).
    QUEUE_UNANSWERED = "QUEUE_UNANSWERED"

    # The CI runner roster (`tools/fleet/runners.json`) -- which GitHub
    # Actions runner installs each machine carries, and the host assets their
    # job classes honestly require. Written 2026-09-08, the day that state
    # was still folklore: a keepalive scheduled task nobody had recorded took
    # six runners offline when a WSL restart missed it, and every host asset
    # (licensed game tree, llama.cpp checkout, /data) had been placed by hand.
    #
    # Same split as the registry codes above. An unreadable spec raises --
    # an audit that could not read its own roster has established nothing.
    # Drift itself carries NO code: it is one printed line per disagreement
    # plus a non-zero exit, because raising on the first would hide the rest.
    RUNNER_SPEC_UNREADABLE = "RUNNER_SPEC_UNREADABLE"
    # A host named on the command line that the roster does not declare.
    # Distinct from drift: the operator asked about a machine this document
    # has never heard of, and auditing nothing while exiting 0 would read as
    # a healthy host.
    RUNNER_HOST_UNKNOWN = "RUNNER_HOST_UNKNOWN"
    # The audit script's output did not parse. The script promises one
    # CHECK line per declared item; anything else on stdout means the
    # transport or the script is corrupt, and scoring a corrupt transcript
    # would let a mangled line read as a passing check.
    RUNNER_AUDIT_UNPARSABLE = "RUNNER_AUDIT_UNPARSABLE"
    # Onboarding a repository onto the self-hosted fleet (2026-09-09, the
    # operator's mandate after the last hand-rolled install). Two codes,
    # split where the reader's next action splits: an unmintable token is a
    # gh/auth/permissions question on the LOCAL machine, while an
    # already-onboarded repo means the roster says this work is done and
    # re-running it would register duplicate runners.
    RUNNER_TOKEN_UNAVAILABLE = "RUNNER_TOKEN_UNAVAILABLE"
    RUNNER_ALREADY_ONBOARDED = "RUNNER_ALREADY_ONBOARDED"
    # The audit's dropped-job row (MCPs board task 715b9ec5) could not read
    # GitHub's runner list: like an unmintable token, a gh/auth/permissions
    # question on the LOCAL machine, raised rather than read as runners
    # GitHub does not list, which would name every busy runner dropped.
    RUNNER_GITHUB_UNREADABLE = "RUNNER_GITHUB_UNREADABLE"
    # fleet-runners --prune asked GitHub to delete a registration no roster
    # host declares (MCPs board task 1e9ab738) and gh refused: the same LOCAL
    # auth or permissions question, raised so the registrations not yet
    # removed are not reported as gone.
    RUNNER_DEREGISTRATION_REFUSED = "RUNNER_DEREGISTRATION_REFUSED"
    # fleet-runners --drain and --resume (MCPs board task f19d66a5). A drain
    # takes a runner out of GitHub's pool by removing its custom labels, which
    # is what every workflow on the self-hosted fleet targets, before it waits
    # for the runner to be idle and stops it; on 2026-11-04 a hand drain of
    # lavender that read the unit idle and then stopped it cut two MCPs jobs
    # the runners had taken in between. Three codes, split where the reader's
    # next action splits. DRIFTED: GitHub's reading of a runner is not the
    # roster's (it carries custom labels the roster does not declare, or its
    # registration went while the act ran), so removing and restoring the
    # roster's labels would change the pool the roster describes; a refusal
    # before the first change changes nothing. REFUSED: gh would not change a
    # runner's labels, or its answer did not hold what was asked, the same
    # LOCAL auth or permissions question as the other runner codes. TIMEOUT:
    # a runner still held a job at the host's job timeout; the drain put every
    # label back and started the units it had stopped before raising.
    RUNNER_LABELS_DRIFTED = "RUNNER_LABELS_DRIFTED"
    RUNNER_LABELS_REFUSED = "RUNNER_LABELS_REFUSED"
    RUNNER_DRAIN_TIMEOUT = "RUNNER_DRAIN_TIMEOUT"


__all__ = ["FleetErrorCode"]
