# fleet

Dispatch a project's build to another machine on the tailnet, with a ledger,
per-node budgets, and an event stream a session can subscribe to.

**This exists because of a measured incident, not because distributing builds
is nice.** On 2026-09-04 five AI sessions were working this monorepo at once
and destroyed each other's work twice in one hour:

1. A GPU measurement run died mid-flight with exit −1, no traceback and no
   out-of-memory event. Another session had started `make check` in the same
   project, whose `poetry sync --with dev` uninstalled and reinstalled
   `model_trainer_server` into the **shared** `.venv` — deleting
   `site-packages/model_trainer/**` out from under a live interpreter. Every
   Makefile's `lint` *and* `test` target runs that sync, so one `make check`
   opens the window twice, and 40 of the 48 Makefiles do it against one
   `.venv` per **project**, not per session.
2. Ninety minutes later the box held 66 wedged test processes from two
   overlapping runs of one project, holding **77.9 GB of commit** with an
   aggregate CPU delta of 0.016 s over 5 s — doing nothing, and leaving 22 GB
   of 179 GB free. Nothing had refused either dispatch.

The pre-run reaper (then `scripts/reap-test-processes.ps1`, since 2026-09-20
`tools/maketools`' `reap-stale`) was blamed for the first and is innocent:
its filter requires a command line matching `*pytest*` or `*exec(eval*`, its
sweep only considers processes older than sixty minutes, and an aggregate
CPU-idle gate aborts if any candidate is burning CPU. The collision is
structural — a shared mutable environment with no lock — not a rogue killer.

---

## The three files

```
registry/         the workspace, split by concern (MCPs board task 4a78c916)
  machines/       the fleet's one roster, one file per machine, named by it
                  (machines/colossus.json is colossus): who it is, how it is
                  reached, and what dispatch may take from it (MCPs board
                  task e447de72; see "The roster" below)
  settings.json   fleet-wide settings: data paths, serve and poll seconds,
                  the record paths below, and under identity the fleet's
                  ssh key, Cloudflare zone and account and VPN profile digest
  projects/       one file per project, named by its path (projects/MCPs/
                  mcp-shared.json is MCPs/mcp-shared): what it costs, what it
                  needs and where its commits come from (source)
runs/
  ledger.jsonl    append-only; every dispatch ever made from this machine
  feed.jsonl      append-only; the event stream subscribers tail
  leases.json     live state; who holds which project's environment
  retires.jsonl   append-only; every run owed its directory's retire from its
                  lease, until a retire is done; a collect pass retires each
                  owed run no lease or running ledger row still holds
  mirrors/        one bare git mirror per sourced project; the node runners
                  fetch a submitted sha into it and archive it from there
  host-claims/    live state; each node's claims whose launch is under way,
                  one file each, and the lock its runners claim in turn by
```

**`registry/` is tracked and the three records are not**, because they are
different kinds of thing. The workspace describes the fleet and belongs to
everybody; the records are this machine's own history and live under `runs/`,
which the monorepo gitignores. The workspace sat under `runs/` at first and
was therefore invisible to git — so the one thing every command requires would
not have survived a fresh clone, and the package would have arrived unrunnable.

**One reader assembles the directory**, `fleet.core.workspace_files`, into the
document the decoder has always read, so no command knows the split exists.
It was one `fleet.json` until it reached 2252 lines; every file is now well
under 600. Record paths still resolve against `tools/fleet`, the directory
holding `registry/`.

The ledger and feed are history and are never rewritten. Leases are live
state and are: a release has to make a claim stop existing, and an
append-only log of "taken"/"released" would make every reader replay the file
to answer one question.

## Commands

Run an evaluator-pinned proposal and record admission through its existing controller:

```bash
python -m fleet.cli.research_propose --root PRIVATE_SPEC_ROOT --digest SPEC_SHA256 \
    --report-task TASK_UUID
```

`proposal.json` requires an explicit `host`: `null` for the caller's local
rootless daemon, or an SSH alias such as `colossus` for that node's existing
`execdocker` lane. The remaining frozen fields are `python`, `script`, `policy`,
`ledger`, `socket`, `image`, `program`, `context` and `timeout`. Only the pinned
program and approved context enter the sandbox. Policy, journal, credentials and
admission stay on the evaluator host. Remote operations use the shared bounded
SSH transport with individually quoted arguments; placement is never retried on
another host. Cleanup verifies removal of this invocation's containers and
propagates a transport failure if cleanup cannot be confirmed.

The optional report flag publishes metadata from the completed admission under
the maintained service identity. Publication failure propagates after admission;
inspect the journal before rerunning. This command records a proposal; submission,
reconciliation and final authorization retain their existing controllers.

```bash
fleet-nodes     --config registry                   # what is free right now, and why each lane claims nothing
fleet-preflight --config registry --project P       # would it run, and where
fleet-preflight --config registry --project P --node lavender
fleet-run       --config registry --project P \
                --agent <label> --session <uuid> --repo-root <path>
fleet-collect   --config registry                   # close out what finished
fleet-collect   --config registry --run <run-id>
fleet-watch     --config registry                   # the event stream
fleet-watch     --config registry --run <run-id>
fleet-cancel    --config registry --run <run-id>
fleet-agent     --config registry \                 # one tick of the HUB lane's runner
                --agent <label> --session <uuid> --repo-root <path> [--announce]
poetry run python -m fleet.cli.node_agent \         # one tick of ONE node's runner
                --config registry --node <alias> [--announce]
poetry run python -m fleet.cli.publisher_ticks \    # the hub pump's record of its bridges
                <publisher>=<exit code>=<directory> ...
```

`fleet.cli.publisher_ticks` is the hpc-wake pump's last row each tick (MCPs
board task 9f1367d5): for each wake bridge it ran, it reads the checkout the
bridge ran from (`fleet.core.checkout`) and records the repository, HEAD,
whether a tracked file differed and the exit code through MCPs
`dispatch_publisher_tick`, under the hub runner's identity. That is how an
audit's query learns which commit the hub ran.

`fleet-run` returns as soon as the suite is running and does **not** wait for
it. The build outlives the command because it is launched as a transient
systemd user unit, owned by the node's user manager rather than by the ssh
call (see "One dialect: `sh`" below).

**Something therefore has to go back and ask, and that is `fleet-collect`.**
For every dispatch the ledger still calls running it reads the node's recorded
exit status, and for each that has one it appends the closing row, emits
`passed` or `failed` on the feed, and releases the lease. It is safe to run as
often as you like: an unfinished run is left exactly as it was and a finished
one is closed once.

It exits 0 for a failing suite. The status is whether *collection* worked, not
whether the work passed — otherwise a shell loop stops on the first red build,
which is the one moment somebody wants it still reporting.

```bash
while true; do
  fleet-collect --config registry
  fleet-watch   --config registry
  sleep 30
done
```

`--agent` and `--session` are required and are the board's own identity
fields, so a ledger row and a board post can be matched by whoever reads both.
A default would be one label shared by every session, which is the same as
having none.

## `fleet-runners`: a CI runner host is disposable

The self-hosted GitHub Actions runners live on one roster, `runners.json`:
which runners each host carries, which assets their jobs need, the CI slice
their jobs share, and, in each host's `base`, the nixpkgs packages a fleet
node lacks for them. `fleet-runners` holds the hosts to it:

```bash
fleet-runners --spec runners.json                                   # audit every host
fleet-runners --spec runners.json --host lavender --onboard owner/repo
fleet-runners --spec runners.json --host lavender --register yes
fleet-runners --spec runners.json --host lavender --drain yes        # before a switch
fleet-runners --spec runners.json --host lavender --resume yes       # after it
```

The operator, on 2026-09-26, while lavender was being recovered by hand from a
full disk: "it justcis a github runner". A machine whose only job is running
CI holds nothing that needs saving, so the answer to any fault on it is to
wipe it and install it again (board task 1aa6a021). A runner host is a NixOS
fleet worker since MCPs board task 9aba868d, so that install is the netboot's:
`make render-documents` renders the roster into `rendered/runner-hosts.json`
(`runner_host_document`), every runner unit with its drop-ins, every hygiene
unit and script, the job scope's sudoers rule, the packages and the assets;
MCPs' `fleet-reach render` carries it into `fleet-mcp/nixos/roster.json`; and
the flake's `runner-host.nix` builds the host's generation from it, so a
netboot install or a switch lays the whole runner host and nothing is
provisioned by hand. The boot script `fleet-ci-cpuset` holds the runners to
the CPUs the host's roster file reserves for them
(`dispatch.budget.reserved_cores`): whole physical cores, the highest-numbered
first, set as the CI slice's `AllowedCPUs` and read back from its
`EffectiveCPUs` (MCPs board task 349e25ee). A weight alone let CI take every
core on lavender, and a check sharing a core with it ran past its budget.

What no generation can carry is GitHub's half, each runner's registration.
`--register yes` is that half (`runner_register`):

1. it asks the host, as root, which installs hold no `.runner`;
2. it mints one **registration token** per repository of those with `gh`,
   and writes each to `/var/lib/fleet-runner-tokens` on the host, root's
   alone, streamed over stdin and never an argument;
3. it restarts each of those units, whose setup step runs GitHub's own
   `config.sh` with its repository's token, and waits until each holds a
   `.runner`;
4. the **audit**, whose findings are the verdict and the exit code.

A registered install is skipped, so a registration cut short by anything is
finished by running the same command again, and one over a healthy host
mints nothing. `--onboard` adds a repository's install to the roster and
prints the render, switch and register steps that lay it.

**A switch is bracketed by `--drain yes` and `--resume yes`** (`runner_drain`,
MCPs board task f19d66a5). A switch restarts every runner unit whose
definition changed, and a restart ends the job the unit holds. On 2026-11-04
lavender was switched by a hand loop that read each unit idle and then stopped
it, and two MCPs jobs (packages/wiki-cli and taskboard-mcp of run
41764089450) were taken by their runners between the reading and the stop and
ended with no step run. So the drain stops GitHub's assignment first: it
removes each runner's custom labels, which every workflow on the fleet
targets, then stops each unit only once GitHub has read its runner not busy at
every reading across 30 seconds after the labels went, and reads it back
inactive. A job a runner already held runs to its end, up to the host's
`job_timeout_minutes`; past that the drain starts what it stopped, restores
every label and refuses with `RUNNER_DRAIN_TIMEOUT`. `--resume yes` starts
each unit that is not active, restores the roster's labels and waits for
GitHub to read each runner online. Both refuse with `RUNNER_LABELS_DRIFTED`,
changing nothing, when GitHub's labels for a runner are not the roster's, and
an install GitHub has not registered yet (one an onboard just added) is
stopped and started without its labels, for `--register yes` to register.

**What a runner host holds, and why none of it needs saving:**

| State | What happens to it on a reinstall |
|---|---|
| Registration tokens | Minted fresh by every `--register`; they expire within the hour |
| Each runner's `.runner`, `.credentials`, service | Written by config.sh; `--replace` takes back the old registration of the same name |
| `_work` job trees | The job's own state, emptied as it ends: the job-completed hook (`runner_work_clear`) empties the workspace and removes every clone beside it under `_work/<repository>`, which every workflow's checkout and MCPs' sibling clones recreate anyway. On lavender on 2026-10-30 the two API installs each held a torch venv their last job built, 5706 and 6389 MB, until their next job (MCPs board task 621902c3) |
| `_work/_update` | The runner's unpacked self-update, which it never removes: ci-clean removes one no file of which changed within an hour, 682 MB in each of lavender's seven installs on 2026-10-30 (MCPs board task 621902c3) |
| poetry venvs | Caches; the next job recreates them. ci-clean removes a venv whose recorded sources are all gone, while jobs run (MCPs board task ecb13d3d) |
| npm's, pip's and poetry's download caches | `~/.cache/fleet-tools/<generation>`: the job-started hook (`runner_tool_caches`) reads or starts the generation, writes it into its runner install's marker under `~/.cache/fleet-jobs`, and hands the job its paths through `GITHUB_ENV`, npm's one per runner install because concurrent writers corrupted a shared one; ci-clean removes a generation whole once no marker names it, the fleet nodes' rule (`tool_caches`). Removing single files instead could part a poetry metadata file from its body and fail every later lock (MCPs board task 4b405239) |
| Docker images and volumes | The pull cache and nothing else: services mount tmpfs (MCPs `check.yml`), and ci-clean prunes daily |
| Docker build cache | What the jobs' `docker build` steps leave; ci-clean prunes daily what no build used for a week, then the reclaimable cache above 10 GB, `BUILD_CACHE_BOUND_GIB` in `runner_base` (MCPs board task 46c7b11b; 60 GB, then 20, until board task 621902c3) |
| Chrome, the gte-small model cache, llama.cpp | Roster assets the generation provides from the store: nixpkgs' Chrome, the model files every worker reads, and the llama.cpp checkout at MCPs' `artifacts.json` revision |
| ci-clean script, service and timer | Written in `ci_clean`, carried in the document and installed by the generation |
| ci-clean's report | `/var/lib/ci-clean/last-run`, in the state directory systemd makes for the service (`StateDirectory=ci-clean`), world-readable: each run writes the sha256 of the script that ran, when it started, every pass's closing line, the daemon's build cache records before the prunes and after them, which generation each runner install's last job read and what the current one holds, and each install's job trees: whether a job runs from it, when its last job started and its hook last emptied them, and the files and MB they hold. `test_runner_hygiene_host` reads it, because the runner account's home is closed to the fleet's user (MCPs board tasks 46c7b11b, 4b405239 and 621902c3) |
| fleet-runner-reaper script, service and timer; each runner unit's `fleet-kill.conf` | Rendered from `runner_reaper_render`, carried in the document and installed by the generation. Every 30 s the reaper kills what a finished job left in a runner unit's cgroup: every process outside the unit's own tree while no Worker runs, the orphan trees rooted before the earliest live Worker while one does, and a Worker older than the host's `job_timeout_minutes` with everything under it, because GitHub has ended its job by then. The audit's `orphans:<repo>:<runner>` rows count the same, older than that timeout (MCPs board task 53528106). `--dropped UNIT PID START` ends one Worker the hub's reap pass names as holding a job GitHub dropped: it writes each pid's argv, then kills the Worker and every process of the unit under it, and never the listener (MCPs board task 715b9ec5). Once every unit's leftovers are reaped, a pass restarts each unit whose `Slice=` drop-in names `listeners.slice` while its cgroup is still in `runners.slice`, the moment its Listener runs with no Worker: a unit running a job is read again five times a second for up to `PLACE_WAIT_SECONDS`, 20 s, because a single read missed the seconds between two jobs on every pass for 82 minutes. A unit whose main process's environment lacks a job hook its `fleet-job-scope.conf` sets is restarted the same way, since a runner reads its hooks only when it starts: the provision of 2026-10-30 left both MCPs units on lavender without the job-completed hook (MCPs board task 621902c3) |
| Each unit and drop-in | Carried in the document byte for byte, at the path `runner_unit_files` names, and installed by the generation, which a switch replaces whole |
| A `manual` asset | One no build may fetch: the document names it apart, and MCPs' `runner-host.nix` refuses to build a host that needs one, since a netboot install never places a file by hand. Lavender declares none since an archived game client's licensed game jar, which nothing read once its CI left the host (board task 4f228608), was dropped from its roster (MCPs board task faec98a5) |

**The disk ceiling.** The audit fails a host whose root uses more than
`base.disk.ceiling_gb`, and the row's id carries both numbers, so every line,
passing or failing, says what is allowed and what normal was:
`disk:/:ceiling-150gb:baseline-18gb@2026-10-20`. The baseline is lavender's
root after its reimage and the fleet node provision and before any runner,
18 GB used of 915 GB at 2026-10-20T00:33Z. The ceiling is the operator's
figure, 'Get it under 150' (board task 621902c3), and sits under what the
host's own bounds would let its root hold, `disk_bounds_gb` in
`runner_base`: the baseline, the 10 GB build cache bound, `cache_ceiling_gb`
and one `work_ceiling_gb` per install, 193 GB for lavender's seven. So the
root row is its own requirement, which a host can fail with every area
inside its bound; the runner host's disk case
(`tests/test_runner_disk_host.py`) reads the same figure on the host and
names both. It trips long before the 536 GB of leaked volumes that filled
lavender's disk on 2026-09-25.

## `fleet-agent`: serving the corvis dispatch queue

Everything above is driven from a shell on this machine. `fleet-agent` is how
a session **anywhere** — a phone, claude.ai, another machine — gets work onto
the fleet without any of them being able to reach it.

The queue lives in corvis, as the `dispatch_*` tools on `fleet-mcp` (MCPs
repo, migration 486). A submitter calls `dispatch_submit`; that writes a row
and nothing runs. `fleet-agent` runs **here**, where the ssh keys are, claims
a row and executes it through exactly the engine the commands above use.

**The work travels toward the keys, never the other way.** The corvis server
has no route to the `100.x` tailnet and holds no key, so no inbound path to
the fleet is ever opened and no fleet credential ever lives on an
internet-facing multi-tenant box. That is the whole reason the queue is
inverted.

**Since MCPs board task fd5cabfa the queue has two lanes and two kinds of
runner** (the section after this one). `fleet-agent` is the HUB lane's: it
claims `build-bases` and the five session verbs (restart, revive,
graceful and hard kill, and since MCPs mig 564 `compact-session`, which
runs `session-audit compact` and leaves the session running), runs each on
the hub and closes it in the same tick. The make targets are the NODE lane's, claimed
by one `fleet-node-agent` per enabled node. A `fleet-agent` hub tick is
therefore four passes, in this order:

1. **claim** — take at most one hub-lane job (`dispatch_claim` with
   `lane: "hub"` and no tags), run it here, report it started and closed.
2. **publish** — hand the queue every project the registry declares at the
   commit `refs/fleet/rolled` names (`dispatch_registry_publish`), which
   refuses each queued job naming a project it does not declare (MCPs board
   tasks `1915b042` and `0be88a36`).
3. **observe** — read every enabled worker's Claude Code session records
   (`~/.claude/sessions/<pid>.json`) over ssh and hand them to the board's
   session ledger through `task_session_observe`, keyed by the machine they
   came from (MCPs board task `5a3865bf`). The script goes out as `sh`,
   like every other remote act, the one dialect since the fleet's last
   Windows node left it (board tasks `cd5010c4` and `e705f08c`). The hub
   is not visited: its own directory is recorded by `pcsession-mcp`. The
   machines visited are the roster's enabled workers, vpn-jumps and session
   hosts (`fleet.core.observe.observable`); with none, the tick logs that
   it observed nothing and reads no credential. A node that is asleep is
   one logged line, not a failed tick.
   This pass writes to the **taskboard**, so it needs `TASKBOARD_MCP_API_KEY`
   (mcp-taskboard's `MCP_INTERNAL_KEY`) beside the queue's key.
4. **reap** — read the roster (`runners.json` at the rolled commit) and, for
   each runner host, ask `gh` for each repository's runners and the
   host's job scope helper for each unit's `Runner.Worker`s by pid, start and
   age. A Worker over five minutes old is holding a job GitHub dropped when
   GitHub reads its runner not busy, online or offline, or does not list it,
   or when a newer Worker in its unit superseded it. A runner GitHub reads
   busy keeps its job even while its listener is offline. Where one is named, the pass reads again two
   minutes later and ends each Worker both readings name, by pid, through
   `fleet-runner-reaper --dropped UNIT PID START` as root on the host (MCPs
   board task `715b9ec5`). This pass runs `gh` on the hub, as the runners'
   token minting does.

No loop. The interval belongs to whatever schedules it, where it is visible:

```bash
export FLEET_MCP_API_KEY=...      # mcp-fleet's MCP_INTERNAL_KEY
export TASKBOARD_MCP_API_KEY=...  # mcp-taskboard's MCP_INTERNAL_KEY (observe pass)
export CORVIS_TENANT_ID=...       # the tenant whose queue this serves
while true; do
  fleet-agent --config registry --agent fleet-hub-diphtheria \
              --session <uuid> --repo-root ~/PROJECTS/API
  sleep 30
done
```

**It exits 0 for a refused job**, the same argument `fleet-collect` makes for
a failing suite: the status is whether *the agent* worked. A job no node had
capacity for was handled correctly — the refusal goes back to the queue with
its code and message verbatim, where the submitter reads it. Exiting non-zero
would stop the loop on exactly the condition the loop exists to keep
reporting.

**A job refused after its lease was taken gives the lease back first**
(`fleet.core.run_lease.abandon`, MCPs board task e12affc5). A staging or
launch failure used to close the queue row and leave the lease standing for
the project's whole window, so the resubmission the refusal invites was
refused `LEASE_HELD` by the run that had just died: job 7143a25e, 793 s after
job 4d8b28a9 failed to send its payload to serendipity. The feed gets the run's
terminal `refused` line with the same reason. A `LEASE_HELD` refusal gives
nothing back, because that lease belongs to another run.

**The hub runner is the machine holding the control duty, by name.** Its
label is `fleet-hub-<alias>` and its session the version-5 UUID of
`fleet-agent/hub/<alias>` (`fleet.cli.tick.runner_identity`, which names the
sessions and netboot runners the same way by their lanes), and a base rebuild
or other hub job is reported started on that alias, so moving the duty gives
the new holder its own label (MCPs board task c39ee056). austinpc's former
pair, `fleet-runner-austinpc` and session a850f688, stays bound to the runner
that used it and is never reused.

### Research queue polling

`python -m fleet.cli.tick --api-root /home/corvis/PROJECTS/API
--log-directory /private/logs --lane research` runs a bounded research poll
through the existing rolled launcher. `research-announce` registers the stable
runner identity. The control-duty `fleet-research` scheduler row supplies the
same 180-second cadence and 40-minute outer deadline as the other fleet ticks.
On 2026-10-28, board task `3dff6fbf` verified the deployed scheduler on
Diphtheria against the installed Ziggurat controller: both retained HPC3 and
WRDS pilots reached `passed` through automatic ticks, and repeat submissions
returned the original receipts. The metadata and scope of that check are in
[the installed-controller record](../hpc3/wiki/pages/wrds-installed-controller-verification.md).

The control host reads private `tools/fleet/runs/research.json`, with exactly
`tenant`, `node`, `host`, `python`, `root`, `env_file` and `script` fields.
`node` is the queue's explicit controller node, `host` its SSH alias, and all
four paths are absolute paths on that host. `python` names an installed frozen
fleet runtime; `root` holds tenant-authorized requests; `env_file` supplies
native-report environment assignments; `script` is the private remote tick path.
Credentials are never included in queue payloads or controller transcripts.
The current environment file sets the runner label only; maintained native
reporters read their credentials through the existing workspace configuration.

Submit `command: "research"`, `project: "research/hpc3"` or `"research/wrds"`,
an explicit `node` and board `taskId`, and
`researchRequest: {backend, specSha256, attempt}` through `dispatch_submit`.
The digest resolves only to `root/<specSha256>/request.json`. That document
must bind the authenticated tenant, backend and attempt. Every referenced
immutable input uses `{path, sha256}` and is rehashed on every poll.

An HPC3 request additionally names `python`, pinned `script`, `policy`, `trial`
and `cluster`, plus absolute mutable `ledger` and `directory` paths. It requires
an explicit `phase`; private requests without it are refused and must be rebuilt
and re-pinned. `phase: "validation"` requires the `native_attempt` identity.
It invokes the maintained proposal controller:
`admitted` submits once, `submitting` or `running` reconciles, and `complete`
requires a fresh native inspection matching the journal's allocation and
RunRecord. Admission budgets remain in the existing research journal.

`phase: "final"` instead requires `remote_manifest`, the frozen final ciphertext
manifest path. `directory` names the consumed local grant whose verified private
delivery receipt binds the original journal's one-shot release. The adapter calls
`submit-final` once, then `reconcile-final` after the grant's exclusive `native`
directory exists. The controller reuses native staging, submission, accounting
and dataset verification; completion retains the original validation record.
The cluster's report task must equal the shared queue task. A missing receipt or
failed final submission never restores the grant or authorizes another allocation.

A WRDS request additionally names `python`, pinned `spec`, absolute `output`
and boolean `adopt`. `adopt: true` reconciles a pre-existing native attempt.
Otherwise durable submission intent is recorded before invoking the maintained
held-submission command. Subsequent polls inspect the receipt and resume a held
job. Completed work is collected and checked against a freshly measured native
completion digest, local artifact hashes and the shared RunRecord.

Four requests may be active; one least-recently-renewed receipt is polled per
tick. The existing shared fleet lease file protects `research/controller` on
the configured node and `research-controller@<node>` only for the bounded
controller operation. Native scheduler waiting consumes no local worker slot.
Cluster resource requests and allocation limits stay with the native controllers.
Transport failure records progress and preserves the receipt for the next poll.
Missing submission receipts, changed inputs and partial collections refuse
success; they never authorize a replacement native job. Stop an active native
job through its controller and reconcile; generic queue cancellation is only
available before a research request is claimed.

For an already-completed HPC3 validation attempt whose original request pins
a defective controller, the evaluator can invoke `fleet.cli.research_native`
with its usual reference flags and `--handover <plan-sha256>`. The plan lives at
`root/<plan-sha256>/handover.json` and has exactly `request_sha256`,
`replacement_sha256`, `provenance`, `selfcheck`, `wheels_dir`, `native_job_id`,
`record_sha256`, `recipe` and `checksums`. The four file inputs use the same
`{path, sha256}` contract. The replacement request may change only `python`;
all other fields must equal the original. Its installed runtime is checked
against the pinned provenance and wheels before native result verification.
Unsettled or final attempts refuse without submission. Successful verification
and report publication precede an exclusive `handover.sha256` marker under the
original request's poll lock. Ordinary ticks remeasure the same handover and
include its digest in their completion observation; requests with no handover
explicitly report `handover_sha256: null`. Install matching adapter and consumer
versions before use; the strict observation decoder rejects an older shape.

**The netboot runner arms machines, and nothing is typed** (MCPs board task
83102d9d). A `netboot-arm` row (MCPs migs 807 and 809, queued only by
`dispatch_netboot_arm`) names one roster machine as its requested node. The
`fleet-netboot` hub-runner row runs `fleet.cli.tick --lane netboot` on the
machine holding the netboot duty, as `fleet-netboot-<alias>`
(`fleet.cli.tick.runner_identity`), with the installed netboot release, the
node binary, the served root and the workspace env file. The agent claims the
lane with no node filter, since the machine an arm names is its target and
never where it runs. Before the job is reported started it checks the
release's seal with that release's own verifier (`fleet.core.sealed_release`,
the check the session verbs make too) and reads the tailnet writer OAuth
client, `TAILNET_WRITER_CLIENT_ID` and `TAILNET_WRITER_CLIENT_SECRET` (MCPs
board task 3b4c0931), from the
env file through `platform_core.env_file`, the one reader of the stack's
`.env`; then it runs the release's own `fleet-netboot arm --node <machine>
--registry <the registry directory the tick loaded>`, whose `machines/` names
each machine's boot MAC, with the seal's revision as
`--commit` and the key in the arm's environment alone
(`fleet.core.netboot_arm`). Exit 0 with one `NETBOOT ARMED` line closes it
`passed` with that line, which names the key's id and never the key. A refusal
raised before anything is minted (`NETBOOT_ARM_MACHINE_UNKNOWN`,
`NETBOOT_ARM_MACHINE_NOT_ARMABLE`, `NETBOOT_ARM_LIVE`) closes it `refused` with
the arm's own text, and any other exit `failed` with its output's tail. Output
carrying a `tskey-` is never copied into a detail.

**The ledger row names the submitter, not the runner.** A row stamped with
the hub runner's label would record only that the runner ran something; the
queue job carries the enqueueing session's label and UUID, and those are what
`run_lease.take` is given.

**What a runner holds is asked of the queue, never remembered locally.** A
runner that crashed between launching a suite and writing itself a note would
otherwise strand a job on a node with nothing left that knows to collect it.

## Two lanes, one runner per node: `fleet-node-agent`

Until 2026-09-21 the queue had ONE runner, the hub's `fleet-agent`, claiming
the oldest row once per tick whatever it was. Two defects followed from that
shape and MCPs board task fd5cabfa names them: nine nodes behaved as one slow
node, because a tick claimed one job and the next tick was three minutes
away; and a session revive waited behind a queue of checks, because the FIFO
had one head. Two changes end both.

**The queue is partitioned into lanes** (MCPs migration 532, `packages/db`).
A row's `command` decides its lane: `build-bases` and the session verbs are
the `hub` lane (the session verbs have their own `sessions` lane since mig 795,
and `netboot-arm` the `netboot` lane since mig 807), `check`/`lint`/`test` are
the `node` lane, and
`dispatch_claim` takes `lane` and claims only from that one. A revive never
queues behind a check because no runner ever asks for both at once
(`test_agent.py` pins the hub claim; `test_node_agent.py` the node claim).

**Every enabled node has a runner of its own, on the hub.** `fleet-node-agent
--config registry --node <alias>` is one tick for one node
(`fleet.cli.node_agent`). Every tick is a job of the MCPs hub runner (MCPs
board task b27bd34a): one resident loop, `session_audit.hub_runner`, kept
alive on diphtheria by the account's `corvis-hub-runner.service` user unit
(MCPs `scripts/host/lib/hub-runner.sh`, board task c39ee056; austinpc's two
Windows instances are retired, board task edaabb43), runs every row of MCPs
`scripts/fleet/hub-jobs.json` its machine's duties name, and its fleet rows
expand to one job per node `registry/machines/` dispatches to and the hub's
own. Each job runs `poetry run --
python -m fleet.cli.tick` in `tools/fleet` as a transient unit bound to the
runner's, fires on the multiples of 180 s since the epoch, runs one at a
time, and is ended at its row's 2400 s deadline; each writes its log under
the directory the runner passes as `--log-directory`. MCPs `maketools
ship-hub-runner` cuts and installs the runner's release, and its release-sync
row keeps it current.
The runners live on the hub and not on the nodes because the hub holds the
git credentials and the ssh keys, and the tailnet policy lets a
`tag:corvis-node` open no socket to it. Two checks submitted in one breath
are claimed by two runners in one tick, which is the measurement A1 asks for
and the wiki page (`fleet-check-runner`, mcps-codebase) carries.

**A tick fills its node's room, not one slot of it** (MCPs board task
48842bfd). After every job it launches, a runner runs its whole gate again
(`fleet.cli.node_ready.ready_state`: the ledger, which already charges the
run just launched, then the probe) and claims again, until the node has no
room or the lane nothing it fits (`fleet.cli.node_agent.fill_pass`). It stops
at the first job it refuses, so a node that stops answering mid-staging
refuses one job, not the lane. Each pass leaves out of its claim what a lease
on the node holds now (`fleet.core.run_lease.held_on_node`, below), so the
pass after a launch never claims a second job of the project still running
and refuses it `LEASE_HELD`; that job waits in the lane instead. Each
pass logs `<alias> launched N job(s) this pass`.

**A node runner serves across its starts: a run is closed when it ends, a
job claimed when it arrives** (MCPs board tasks c1d48330 and 8993c306,
`fleet.cli.node_serve`, `fleet.cli.node_watch`). Measured 2026-10-04, a
finished row was closed only by the start after it ended and a queued job
claimed only by a start, so every session waiting on a fleet verdict waited
up to two 3-minute ticks beside its work. The 100-second watch that followed
covered 100 s of each 180 s, and a fill running past the next fire skipped
it: loki's 77fee544 ended 05:53:35Z on 2026-10-05 and closed at 05:57:44Z.
Now a start runs its collect and fill passes and keeps serving. Its watch,
on a thread of its own, is handed the runs the queue says this runner holds
running and each run the fill pass launches, reads each held run's result
off the node every `node_poll_seconds` (5 in `registry/settings.json`) and settles one
that has ended through the same `collect_one_job` the collect pass uses,
under one lock so a run is settled once. At the same pace the main thread
lists the queued jobs (one `dispatch_list`) and runs the fill pass again
when a job naming this node or no node has arrived since its last fill, or
the watch has settled a run since then: the same fill pass, so a claim still
goes through the probe, the tags, the leases and the owner reservation. At
each fire boundary, a multiple of 180 s since the epoch
because the MCPs hub runner fires each tick there, it runs the collect pass again, which renews every running
job's queue lease as each start did. It hands over only 10 s before a
boundary and only while no settle is under way, once it has served
`node_serve_seconds` (1200 in `registry/settings.json`, at most 1800 so a drain ends
inside the launcher's 39-minute wall) or `refs/fleet/rolled`, read through
git from its records directory, names another commit than the one its
registry was extracted from, so a roll still takes effect at the next
boundary; a serve past its time claims nothing more. **Nor does a serve the
roll has moved past** (MCPs board task 1fd01f09, `fleet.cli.node_roll`):
every claim reads the ref just before it asks the queue, and asks for
nothing on a move, and again just after the queue hands over a job, and
gives that job back unstaged (`FLEET_ROLL_MOVED`, through `dispatch_report`
`lost`) on a move. The read after the claim comes after the job was queued,
so a job queued once `make fleet-roll` returned runs the rolled registry's
install steps; job 0fa14fab, claimed by pendragon 16 s before its boundary
on the registry before roll 84bc5ff0b6a9, is the case. The first read that
finds the move stops the serve's listing until its handover. The fires that
arrive while it serves are skipped, since the row runs one at a time, and the node
goes unwatched only for those 10 s and the next start's few, once a serve. A
serve of zero seconds is one start's shape: its opening passes, no listing,
no read of the roll but its claims', and a handover at the first boundary.
A serve is started only from a rolled extraction: its `--config` must be
`<extractions>/<commit>/tools/fleet/registry`, and a checkout's registry is
refused before the queue is asked. A poll that finds
a run still going writes nothing to the queue, and a watch holding no run
waits on its condition with no call. A serve's log ends `<alias> served N s
from <time>: F fire(s), P fill pass(es), Q poll(s), C run(s) closed, K still
watched; handed over at <time> before the <time> fire: <reason>`.

**A node that misses a read costs a poll, never the serve, and a renewal is
written once a fire** (MCPs board task c1d48330, `fleet.cli.node_collected`).
Between 2026-10-06T20:16Z and 2026-10-07T03:48Z, 3 of 265 node rows closed
more than 30 s after their checks through the runner's own doing, besides an
outage of the shared ledger (board task 9fcc78a3) and mcp-fleet's deploys:
lavender-wsl stopped answering ssh at 02:53Z, a settle's tail read raised
and ended the serve, and the watch had counted an unanswered collect as a
closed run (1d5d0a1a and 24c4e934, 192 s); serendipity adopted run 220c2a9e
and never handed it to the watch (47.5 s); and twice a start report landing
during the collect pass made a just-started run look lost to two jobs, so
DISPATCH_CLAIM_AMBIGUOUS ended the serve. Nine lease renewals came under
60 s after the one before, from collect passes rerun while the queue
recovered. Now every collect says what it did (settled, renewed, still
running, unreachable, not live, not held) and only a settle counts as
closed; the settle reads the transcript's tail first, with a read the node
may miss, so an unreachable node changes nothing and is read again at the
next poll; a run the collect pass adopts goes to the watch and is the
pass's own; a job that names a run is the one that launched it when this
runner holds it, and another runner's run when that runner does
(serendipity's two runners share one node); a run still going has its
lease renewed only once it was last set 70 s or more ago (`leaseExpiresAt`,
decoded to whole seconds, so 60 s let a pair land 59.2 s apart), so the
boundary's pass renews and a pass seconds later writes nothing; a removal of
cache generations the node does not answer is left to the next one; and a run
whose node missed the boundary's read is owed a renewal, which the watch
makes at its first read that reaches the node.

**A settle closes the queue job before it removes cache generations.** The
node's cache generations no run reads (`fleet.core.cache_generations`) are
removed after the row and the queue job are closed, not inside the retire,
since housekeeping's script round trip stood between a finished check and
its close (11 to 24 s per settle on loki and sedona); a removal that fails
after the close leaves nothing a later one does not remove.

**A run that never settles is retired too** (MCPs board task 3d9eec0d). The
lease records the run's retire owed in `runs/retires.jsonl` before anything is
staged, so a run refused while staging, which gives its lease back, and a
launch whose runner ended, whose lease lapses, are retired by the next collect
pass on their node as a settled run whose node missed the retire is. Before:
12 run directories on six nodes, measured 2026-10-18, from runs the feed ends
at `refused` or at `leased` or `staged`, none of them in the record.

A retire the node answered and failed is recorded `failed` and no pass sends
it again, since its fault would fail it again. Once the fix is rolled, the
session that made it runs `python -m fleet.cli.owe_again --config registry
--run <run> --because "<what fixed it>"` on the hub, and the node's next
collect pass retires the run.

**Every cache on a node has an owner that bounds it** (MCPs board task
346abc45), measured 2026-10-18 before the change:

| State | Owner and bound |
|---|---|
| Poetry virtualenvs | In the project (`POETRY_VIRTUALENVS_IN_PROJECT`), inside the run's directory, so the retire removes them with the run. Before: execdocker's cache held 168 (19 GB) on lavender-wsl, 77 (8.5 GB) on diphtheria and 33 (3.7 GB) on colossus, never swept |
| npm's and poetry's download caches and Playwright's browsers | `<cache root>/tools/<generation>`, the generation named in `tools/current`; a build starts a new one when the current is 14 days old (`fleet.core.tool_caches`) and writes the one it reads into its run directory. After each retire, every generation that is not current, that no run directory names and that stopped being current over an hour ago is removed whole, so no tool finds half of one of its entries. Inside a generation, every `playwright install` also removes each browser no live link under `.links` names. Before: poetry's held 10 to 23 GB per node, per-file removal was measured to break both tools, and `<cache root>/ms-playwright`, outside every generation, was bounded only by those installs |
| A docker project's copy in execdocker's home | Removed by the build when it runs to its end, and by the retire on a node that declares `docker`. Before: lavender-wsl held eight stopped builds' copies, 11 GB |
| MCPs' prepared installs and venvs (`npm-installations`, `python-venvs`, `fleet-prepare`) | MCPs maketools' prepare store: the three newest entries per pool are kept, and an older one is removed once it has gone an hour unused |

**A node claims only what its tags admit.** The claim sends the node's
derived tags (`fleet.contracts.tags.node_tags`: its platform, plus `gpu` for
a CUDA device, `testdb` for a node whose `test_database` is true, and `rust`
or `cxx` for each toolchain the node declares a version of) and the
queue's `required_tags <@ tags` containment returns
only jobs the node satisfies. A job's `required_tags` should be the
project's from its registry file, but what a job NEEDS is its project's
declaration: every claim names the projects the runner fits, each assessed
against that declaration and the runner's tags, so the job's own tags only
route it. The runner refuses `PROJECT_TAGS_MISMATCH` on claim only when a job
requires a tag its project does not declare; a job naming fewer runs under
the declaration. This workspace's declared `gpu` is held to
the CUDA devices the fleet audit's inventory measures through `nvidia-smi`
on every pass (its `roster.gpu` row, MCPs board task e447de72), so the
tags the hub plans by are the devices the nodes have.

**`testdb` is the one tag the roster does not measure** (MCPs board task
6bbfd171). A node declares `test_database: true` when it runs
`corvis-fleet-testdb`, the loopback postgres container on tmpfs that MCPs
`scripts/host/lib/fleet-testdb.sh` defines once and every Linux testdb
node's provisioning sources (diphtheria's `scripts/host/diphtheria/provision.sh`,
and every other Linux node's `scripts/host/fleet-node/provision.sh`, which
replaced lavender-wsl's `scripts/host/lavender/provision-fleet-node.sh` of
MCPs board task c4fc4f3e), and that MCPs
`scripts/testdb-setup.sh --container corvis-fleet-testdb` restarts empty and
migrates before a run, as a CI job's service container is fresh. Every MCPs
project whose suite starts from `packages/db`'s global test setup names that
step as an install step and requires `testdb`, so it only reaches a node where
the setup can succeed. No node is pointed at the production cluster's
`corvis_test` (measured 2026-09-26: sedona and serendipity both refuse the
cluster's 6432 anyway), which would put the `corvis_app` credential on it.

**Every testdb node is a Linux one.** From 2026-10-02 (MCPs board task
daae17f2) until board task e705f08c a Windows node could hold the same
container through Docker Desktop, installed by `install-windows-testdb.ps1`;
that installer, the Windows build and the Windows probe left with the
fleet's last Windows node, so the container exists only where a Linux
provisioner put it.

**A testdb node also carries the gte-small model directory** (MCPs board
tasks 1d8e2e0e, f7085447 and f28396f8). MCPs `packages/embed` and
mcp-proxy's live tool-search block load `Xenova/gte-small` from
`<stage root>/cache/models` with remote fetch off, and a node whose directory
lacks the model fails the block by name instead of waiting on
huggingface.co. Every node's directory was filled by hand on 2026-10-07, and
the two nodes that joined after it, colossus and loki, each failed their
first mcp-proxy check with no directory at all on 2026-10-09. The linux
provisioners fill it (MCPs `scripts/host/lib/fleet-node.sh`,
`step_fleet_model_cache`).

**`corvis-fleet-testdb` is node-local** (MCPs board task c4fc4f3e). The
workspace's `node_local_resources` lists the exclusive resources each node
runs its own copy of, and a lease holds such a name as `<name>@<node>`, so
it contends only with a lease on the same node, while every other declared
name stays one thing in the fleet (`fleet.contracts.resources.scoped`). The
check made before a node is chosen asks only about fleet-wide names. Until
this, the name read as fleet-wide, and on 2026-09-29 lavender-wsl closed
every testdb job it claimed while diphtheria ran one as `RESOURCE_HELD ...
held fleet-wide`, so two testdb nodes still ran one testdb suite at a time.

**No project holds `corvis-fleet-testdb` any more** (MCPs board task
f50e40ea). Until 2026-12-10 every testdb project declared it, so a node ran
one database suite at a time, because each one recreated the cluster's one
`corvis_test`. Over the 24 hours to 2026-12-10T08:44Z, 1,544 testdb checks
waited a median 191.5 s in the queue (p90 1,755 s) for a median run of
104 s. Each run's `test-database` step now clones a database of its own from
the node's migrated template (MCPs board task 42784b8e), so the rows dropped
the resource and `node_local_resources` is `[]`. Database suites on one node
are bounded by the claim's core and memory fit like every other check. They
keep the `testdb` tag and the `test-database` step. The node-local scoping
stays for any resource a node runs one copy of.

**lavender-wsl was the second testdb node** (MCPs board task c4fc4f3e), from
2026-09-29 until lavender was reimaged to Ubuntu on 2026-10-19 and the WSL
guest went with Windows (MCPs board task 1e9ab738); lavender itself carries
the lane since. Until 2026-09-29 diphtheria was the only node carrying
`linux` and `testdb`, and that day 17 queued jobs could land nowhere else, the
tail about six hours behind, while diphtheria sat at load 42 to 57 on 8
cores. lavender-wsl was the WSL2 Ubuntu on lavender that already hosted the
GitHub runners: 16 logical cores and 25.4 GB given to the distro, g++ 13.3.0,
Node 24.21.0 from NodeSource. The hub reached it as `Host lavender-wsl`
through lavender's own sshd, which ran `nc` to `127.0.0.1:2222` inside the
distro over the session's stdin and stdout, so no port opened on the tailnet;
the first way in, `ProxyJump lavender` through WSL's localhost relay, kept a
dead mapping for the port after an sshd restart on 2026-09-29. Half its cores
and memory were reserved for the runners beside it, as half of lavender's
cores are now.

**lavender-wsl was the second docker node** (MCPs board task c4fc4f3e), over
the same span. On
2026-09-29 diphtheria's stack grew past the half of its memory the fleet
leaves it (14.2 GB available against the 16 GB reservation after the 09:54Z
reboot), so it claimed nothing, and every project requiring `docker`,
`tools/fleet-execution-linux` among them and so every roll, had nowhere to
run. lavender-wsl's system daemon was Ubuntu's docker.io, the runners' rootful
one, which ships no rootless tooling, so MCPs
`scripts/host/lib/fleet-exec-docker.sh`, the definition diphtheria's
provisioning sources too, installs Docker's `docker-rootless-extras` archive
of the same release (29.1.3, pinned by its sha256, since Docker publishes
none), gives `execdocker` its own rootless daemon, grants the runner account
the sudo the isolated build uses, and holds docker.io, because Ubuntu's
unattended upgrades would otherwise move it away from the declaration. Its
`docker` was `29.1.3`, the ServerVersion that daemon reported as rootless.

**`rust` is declared as a version and re-measured every tick** (MCPs board
task 1e2da299). `services/covenant-radar-api` builds the maturin crate
`libs/cleargbm_rs` from source in `poetry sync`, and on 2026-09-26 no node
had cargo, so the project requires `rust`. A node's `rust` is the version
`cargo --version` printed there (`1.98.1` on diphtheria, installed by rustup
at user scope, reversible by removing `~/.rustup` and `~/.cargo`), or null.
The toolchain probe asks cargo on every runner tick, and the runner claims the
`rust` tag exactly when cargo answers a version, whatever the declaration says
(see *Tags are detected every tick* below), so the tag cannot outlive the
toolchain. The Linux dialect puts `~/.cargo/bin` on every script's PATH beside
`~/.local/bin`, so the probe and the build find the same cargo.

`libs/covenant_ml` builds the same crate and requires `rust` alone. From
2026-10-03 (board task eaf80425) it also required `windows`, because its
`benchmarking/power.py` tests called the Win32 power-throttling boundary
through `ctypes.WinDLL`. Once serendipity was reimaged to Linux on 2026-10-20,
no runner carried `windows`, so no node would take the check. The module was
removed for MCPs board task 2e880b79, under the operator's 2026-10-20 ruling
that Windows code is converted to Linux.

**`cxx` is the same contract for node-gyp's C++ toolchain** (MCPs board task
3f19c136). Every MCPs TypeScript project installs with a root `npm ci`, which
rebuilds `hnswlib-node` under node-gyp, so every project in the registry
whose install runs a plain `npm ci` requires `cxx` (`MCPs/execution`, which
installs with `--ignore-scripts`, does not). A node's `cxx` is what
`g++ -dumpfullversion` prints. Measured 2026-09-27: diphtheria has g++
13.3.0, and no Windows node had the VC tools then, so those projects queued
for diphtheria instead of failing in `npm ci` on a Windows node.

**Tags are detected every tick, and the declaration is only compared** (MCPs
board task 939ec5c7). A runner claims with what its node's toolchain probe
answers this tick (`fleet.contracts.detection`): its platform, `gpu` when
nvidia-smi lists a device, `testdb` when the `corvis-fleet-testdb` container
exists, `rust`, `cxx`, `docker` and `stack` when each answers a version, and
`ffmpeg` when the executable is found, and `hooks` when the build account's
system interpreter imports every pinned tool of the check in one `-c` (MCPs
board task ec895824), answering that interpreter's version. `hooks` routes
MCPs `packages/claude-hooks`, whose check runs on the system interpreter as
Claude Code runs the hooks; its live cases run on a disposable board the
`testdb` tag provides, so the tag no longer asks for the build account's
`~/.claude/corvis-hooks.json` and a node runs the check whatever the roster
places on it (MCPs board task fd0a92fe). The package is one project,
`MCPs/packages/claude-hooks-linux`, since its Windows twin left the registry
(MCPs board tasks c1832d51 and 5b040fdb); diphtheria is the node carrying
the tag, its pins installed by MCPs `scripts/host/lib/hooks-tools.sh`. A node with pip but without
the tools is offered `python -m pip install --user` at the versions the hub
ran that check with.
A `go` tag routed the fleet's one Go module from 2026-10-05 (MCPs board task
1da15750) until that module was retired, when the tag, its probe line and
the Go package on the runner hosts left with it (MCPs board tasks e4187d58
and 50e078d7). `chrome` is Google Chrome at the path
Playwright's channel `chrome` launches, `/opt/google/chrome/chrome`, never
looked for on a PATH it is not on (MCPs board task 2f596185).
It routes MCPs `web-scraper`, whose check launches that channel in three
real-browser cases: diphtheria, a `cxx` node without Chrome, failed exactly
those three on 2026-10-04 (fleet job 874c160c) and 2026-10-09 (56d7fbb5)
and passed the other 490, so the verdict depended on which node claimed the
suite. A node without it is offered the .deb Google ships. `pdftotext` routes MCPs
`packages/wiki-check`, whose audit rules read PDF sources through poppler's
pdftotext and depend on its exact page breaks (MCPs board task 6dd73ada). It
is found on the PATH and asked `-v`. Every live runner had it on 2026-10-11,
but nothing declared it and the roster's apt packages lacked poppler-utils;
a node without it is offered `sudo apt-get install -y poppler-utils`.
`nixos-test` routes MCPs `fleet-mcp/nixos`, whose check is `nix flake check`
booting NixOS test VMs (MCPs board task 3268afdf). It is asked inside a
check's unit, one `sh -c` of `NIXOS_TEST_PROGRAM`: present, with nix's
version, when `/dev/kvm` is readable and writable there and nix's
`system-features` name `kvm` and `nixos-test`. Until it existed the project
was pinned to loki by name, and on 2026-11-03 loki ran those checks back to
back on battery while serendipity, lacrymal and lavender could have taken
them; colossus runs NixOS without `/dev/kvm` and answers absent. No package
manager here installs it: a node gets it from its NixOS generation. The
project declares `worker_ram_gb` 16.0: the first job routed by the tag,
d7e8bd84, went to serendipity under the old 8.0, which had 13 GB free, and
was OOM-killed after 6 min 50 s; loki's passing run of the same commit
peaked at 15.3 GB, so a node short of that refuses the check instead.
lavender, the runner host, gets ffmpeg and pdftotext from
`runners.json`'s base `nix_packages` and Chrome from its `assets`, so a
reinstall keeps all three tags, and `test_runner_contracts.py` fails if a
tagged tool a Linux node installs is missing from that list or Chrome's path
from those assets. Installing a tool therefore makes a
node eligible on its next tick with no file edited, and a toolchain that
disappears takes its tag with it. Each difference from the node's machine file is logged
on every tick, for example `pendragon (pendragon) declares cxx none but its
probe reports cxx '17.14.37710.0', so it claims with the cxx tag; set cxx to
'17.14.37710.0' in its registry/machines file`, because the hub's own planning (`fleet-run`,
preflight) still reads the declaration without asking the node. Until this
change a node whose answer differed from its declaration claimed nothing at
all, for every job. Measured 2026-10-02, every dispatchable node's answer
matched its declaration.

**Each writer has its own probe scripts on a node** (MCPs board task
939ec5c7). The capacity and toolchain probes are written to the node's stage
root and run there, as `fleet-capacity-<writer>` and `fleet-toolchain-<writer>`
(`fleet.core.names.capacity_probe_stem`): a runner writes as its runner name
(`serendipity`), and `fleet-run`, `fleet-nodes`,
`fleet-preflight` and `fleet-bootstrap` each as their own command name. Until
2026-10-03 every caller wrote one `fleet-capacity.ps1` and one
`fleet-toolchain.ps1` per node, and serendipity's two runners, which tick on
the same minute, collided on the toolchain script every tick: the node runner
read `The process cannot access the file ... because it is being used by
another process`, the elevated one `Set-Content : Stream was not readable`,
and the node claimed nothing with 11.5 GB free. The two old files stay on
each node's stage root until removed by hand; nothing writes or runs them.

**The identity is derived, never configured.** The label is
`fleet-node-<alias>` and the session id is the version-5 UUID of
`fleet-node-agent/<alias>`, so every tick of one node's runner is one session
on the board's ledger and `held_by` finds its own claims across ticks. Each
node job's boot command runs the tick once in its `announce` lane before its
first tick, which posts the check-in that registers that session (MCPs mig
530) and claims nothing. The hub's job does the same through the tick's
`hub-announce` lane: the queue's close posts a task-naming job's
outcome under the closer's label, and an exit-session job names the finished
task (MCPs board task 2fecad69).

### What a node-lane job carries: a commit, not a working tree

`dispatch_submit` for a `check`/`lint`/`test` REQUIRES a `sha` (forty hex; the
queue's `fleet_dispatch_jobs_sha_pin` CHECK refuses a node-lane row without
one) and the runner exports THAT commit:

1. the project's `source` in its registry file names its `remote`, the `path`
   inside the repository the recipe runs in, and the `install` steps a clean
   export needs before `make check` (argv lists under a grammar that admits
   no shell syntax, rendered into the node's script as spelled);
2. the sha is fetched from the remote into a bare mirror on the hub
   (`runs/mirrors/<key with / as ->.git`, `git fetch --no-tags --force
   <remote> +<sha>:refs/fleet/fetched`, so the next fetch offers that ref's
   history and receives only new objects, inside the mirror's fetch turn,
   so a second export of one commit waits and then finds it held: MCPs board
   task 86f70457; a commit that ref already reaches is exported with no turn
   at all, since every job of a push gate exports one commit: MCPs board task
   5280a25d) BEFORE any lease is taken, so a sha the remote has never seen is
   refused `SHA_NOT_ON_REMOTE` with nothing held, and a project with no
   `source` is refused `PROJECT_REMOTE_MISSING` by name; a fetch git loses
   (a reset connection, a TLS drop, a timeout) is sent again, up to three
   attempts within 900 s, before the job is refused `EXPORT_FAILED` naming
   each attempt (`fleet.core.mirror_fetch`, MCPs board task dfcdfb48: six
   such refusals in three days to 2026-10-18, one of which passed on
   resubmission at the same sha);
3. `git archive --format=tar.gz <sha>` is staged through the same verified
   transport every dispatch uses, so the tree on the node equals the commit
   by construction, and the staged tree is made a one-commit repository
   (`git init`, `git add --all --force`, one commit as `fleet`) because MCPs
   `packages/db`'s migrator admits test migrations against `HEAD`;
4. every repository the project's `source` declares under `companions` is
   staged BESIDE it, its declared `ref` fetched at its TIP into its own hub
   mirror, eight companions at once, into `<stage_root>/<directory>` — which
   is `../<directory>` from the export root, the layout a workstation
   already has — as a clone with its history out of the node's own mirror of
   that remote, which is sent only what it lacks as a commit is, and a
   companion already clean at that commit is kept as it is
   (`fleet.core.companion_stage`, MCPs board task 5280a25d: one wiki-check
   launch carried 17 companions' whole histories, the MCPs one 266 MB);
5. the build script points npm, poetry and Playwright at the current
   generation of the node's caches
   (`<stage_root>/cache/tools/<generation>/{npm,pypoetry,ms-playwright}`), keeps poetry's
   virtualenv in the project, runs the install steps at the export root,
   and `make check` in `path`.

**Why a companion exists and why a node cannot fetch one itself** (MCPs board
task 0515040d). A repository whose check reads a second repository has
nothing to read on a node, which is handed that project's commit and nothing
else; every `check-fleet` job for it died in `make lint` before a single
test. The node cannot go and get it: both repositories are private and a node
holds no git credential, measured on sedona 2026-09-22 as `git ls-remote`
exiting 128 with "could not read Username for 'https://github.com'". So a
companion travels from the hub with the work, through the same mirrors,
bundles and digest-verified transport as the project's own commit. It names a
`ref` for checks that intentionally follow an upstream branch; the resolved
commit is recorded on the feed, so a verdict can be read against the workspace it was
measured with. The directory is REPLACED each run unless its refs, its branch
and an empty `git status --ignored` say it is already that commit's clean
clone, and the bundle stays in a `<directory>.stage` beside it, so what the
recipe reads is one commit's clone and nothing else. Every project declares
`companions`, `[]` for a check that reads only its own tree. centipede carries
MCPs at `main`, because its mutation step runs from MCPs' shared harness
(MCPs board task 2359f0ac), and the repositories whose checks run MCPs'
published maketools carry it the same way.

**Every remote script ends at the first command that failed**
(`fleet.core.dialect.checked_script`): `sh` scripts carry `set -e`. Measured
on sedona 2026-09-22, when the fleet still sent PowerShell: `powershell -File`
exited 0 even when a native command in the script exited non-zero, so a `tar`
that unpacked nothing and a `git init` that never ran were both reported as a
staged tree.

`fleet-run` still dispatches the working tree (its own tarball, no sha) for
the interactive case; the queue path never does.

### The verdict is posted where the closure can cite it

When the collect pass finds the suite finished it reads the result and the
last 200 lines of the transcript off the node, composes one line
(`fleet.core.verdict`) and closes the job with it as the detail. A job that
names a task gets its row from the queue itself: the close writer in MCPs
`packages/db` (`fleet-dispatch/outcome.ts`) posts every terminal outcome,
passed, failed, refused or cancelled, to the task's thread in the
transaction that closes the job, opening `@<submitter> FLEET JOB <id>
<status>`, under the closing runner's label (MCPs board task 2fecad69). The
mention is what wakes a submitter above the board-wake context ceiling, and
until it existed a refused job posted nothing at all. A job that names no
task gets this runner's own post, in the `fleet` room addressed
`@<submitter>`:

```
FLEET-CHECK 3f2a9c1e MCPs/packages/wiki-search sha=<40 hex> node=lavender exit=0 banner=yes tests=887p/0f coverage=statements=100% branches=100% budget=within:41s/300s ended=2026-09-21T10:04:12Z log=lavender:/home/corvis/fleet/stage/logs/<run>.log run=<run>
```

`banner` is whether `=== ALL CHECKS PASSED ===` appeared; `tests` and
`coverage` are read from vitest's, pytest-cov's, the Gradle summary's or node's
built-in runner's own lines (node's `ℹ pass`, `ℹ fail` and `ℹ all files` rows,
read as `tests=60p/0f coverage=lines=100.00% branches=100.00%`; MCPs board
task ed8e76a7) and say `unread` when none printed them. `budget` is maketools' five-minute check budget
verdict (MCPs board task 1b152218): `over:<took>s/<budget>s` from its
`CHECK OVER BUDGET` line, which fails a check whose every suite passed,
`within:<took>s/<budget>s` from its `CHECK BUDGET` line, and `unread` when
the run printed neither. `ended` is when the check ended, UTC to the
second: the time the node's result records, or when the runner stopped a
run past its lease (MCPs board task c1d48330), so the row's `closed_at`
minus it is how long a finished check waited to be closed, which no other
record carried. The line ends `registry=<commit>`, the rolled commit whose
registry gave the run its install steps (MCPs board task 1fd01f09,
`fleet.core.run_registry`): the launch writes it to `registry-commit.txt`
beside the run before it starts the unit, and the tail read prints it back
as a `FLEET_REGISTRY:` line, so a run settled by a serve on a later roll
still names the one it was launched on; `working-tree` is a `fleet-run`
from a checkout, and `unread` a run launched before the record. The same
line is the job's close `detail` on the
queue, so a closure may quote it as its check evidence and the manager audit
resolves it against the `fleet_dispatch_jobs` row it names.

From an MCPs package, `make check-fleet` submits HEAD for the package with
its tags and prints the job id (`packages/maketools/README.md`); `make check`
stays local.

### A node that serves catalog models drains the models lane too

The queue's `model-load` and `model-unload` jobs (MCPs mig 896, board task
62b1bb0a) name a model of the catalog in MCPs corvis-db
(`fleet-dispatch/model-catalog.ts`) as `models/<id>`, and each names the node
the queue placed it on. A node serves models when its machine file's
`dispatch` declares `models` (null on every other node, and on any node a
reinstall wrote, since a reinstall leaves no build behind):

```json
"models": {
  "servers": {
    "llama-server": "/home/corvis/build/llama.cpp-b11457/build/bin/llama-server",
    "whisper-server": "/home/corvis/build/whisper.cpp-v1.9.5/build/bin/whisper-server"
  },
  "backend": "vulkan",
  "cache": "/home/corvis/models",
  "first_port": 8091,
  "last_port": 8094,
  "idle_seconds": 600
}
```

Each catalog row names the server that runs it (MCPs board task 228aa097):
llama.cpp's `llama-server` for a GGUF chat model, and whisper.cpp's
`whisper-server` for `whisper-large-v3-turbo`, the speech-to-text model
chat's voice call posts each spoken sentence to (`POST /inference`).
`servers` names the binary of each one the node has built.

That node's serve (`fleet.cli.node_models`, MCPs board task b9235198) claims
the models lane before every fill pass and runs each job to its close there:

- **A load** is refused unless the catalog lists the node's backend, the
  node has built the model's server, and the file under `cache` has the
  catalog's size and sha256, named with both digests when it does not.
  Otherwise the server starts as the transient user unit
  `fleet-model-<id>.service`, on the node's tailnet address and the lowest
  free port of its range. llama-server runs with `-ngl 999 -fit off`, so
  every layer goes on the GPU or none is served, and passes once `/health`
  answers and its log reads `offloaded N/N layers to GPU`; whisper-server
  passes once `/health` answers and its log reads `whisper_backend_init_gpu:
  using <device> backend`. A passed load reports `dispatch_report
  action='loaded'` with `http://<tailnet address>:<port>`. A server that
  exits, does not answer in 300 s, or is not wholly on the GPU fails and is
  stopped.
- **An unload** stops that unit and passes. Its close names the GPU free
  bytes the tick's own probe read before the stop and after it, because the
  tick keeps only each runner's latest row, which the next stop overwrites
  (audit 7b709022). An unload whose GPU cannot be read is refused, naming
  the fault.
- **Idle** copies chat's rule (its deleted `src/chat/api/activity.py`): a use
  is a request somebody made, never a probe. For llama-server that means
  llama.cpp's prompt and generated token counters moved, or a request is in
  flight, read from `/metrics`, so the runner's own `/health` and `/metrics`
  reads never count; whisper-server has no counters, so its uses are the
  `processing '<file>'` lines its log gains as each transcription starts.
  Every collect pass reads each served model. One unused for its
  `idle_seconds`, kept in `/proc/uptime` seconds on the node, is stopped with
  no unload job. That, and a server found exited, is recorded on its passed
  load with `dispatch_report action='ended'` (MCPs mig 897), so the next load
  of it queues a new job.

The tailnet lets demure, where chat runs, reach a model port only by a grant
(MCPs `fleet-mcp/tailnet-policy.source.hujson`: colossus 8091 to 8094).

## Subscribing from a Claude session

`fleet-watch` prints one line per event and exits. That is the whole
integration:

```
Monitor({command: "fleet-watch --config registry", description: "fleet events"})
```

There is deliberately no `--follow`. A polling loop belongs in the shell where
its interval and filter are visible, not hidden inside the command.

**Filter for every terminal kind, not just the happy one.** `refused`,
`passed`, `failed`, `cancelled` and `lost` all end a run;
`fleet.contracts.feed.TERMINAL_KINDS` names them together so a subscriber
cannot enumerate the successes and think it is done. Silence is not success —
that is exactly what the two wedged suites looked like from outside.

## What the budgets are for

**Memory divides; cores only bound.** Every xdist worker importing torch
reserves about 1.1 GB of commit while its working set stays at a few
megabytes, so Task Manager makes a wedged run look harmless. `sedona` has 20
logical cores and 11.4 GB free: dispatching on the core count asks for ~22 GB
and reproduces incident (2) on a smaller machine. `admissible_workers`
divides free memory by what a worker costs and clips to the cores left after
the owner's reservation — never the other way round.

`reserved_cores` and `reserved_ram_gb` have no cluster analogue at all. Slurm
never has to leave a core for the person sitting at the node.

**The limit is the host's, not each runner's, and a node may say how many
checks its CPUs carry** (MCPs board task a85ef09e). A node that declared
`elevated` had two runner identities, two processes on the hub, until the
fleet's last Windows node left it (board task e705f08c), and each used to
charge the launches it had under way from its own memory, for the 40 to 80
s before a run reaches the ledger. On 2026-10-07 serendipity (8
cores, 4 reserved) held three runs and 6 workers that way, and fleet job
c858b46b, a check of a since-retired MCPs package, ran 321 s of its 300 s
budget. Now every claim
under way is written to `runs/host-claims/<node>/<job>.json` until its
launch ends (`fleet.core.host_claims`), every runner of the host charges all
of them, and a claim pass runs inside the host's claim turn
(an exclusive `flock` on `runs/host-claims/<node>.turn`, as every hub turn
is, `fleet.core.file_turn`), so two processes claiming for one host,
one runner's overlapping ticks included, claim one at a time and never both
read the room one claim is about to take. The pool alone was
still too generous there: fleet job 25d07c7c, that package's check, granted
2 of the 4 spare cores beside an execution-elevated run granted the other 2,
took 306 s (build 73.7 s, suite 195.6 s) where it takes 162 s alone (build
48.8 s, suite 109.5 s), because a check's install, build and lint phases run
wider than its test workers. So `budget.checks_at_once` is how many
budgeted checks a node's CPUs carry at once, across its runners, measured:
serendipity's is 1, and `null` leaves a node to its pools until someone
measures it.

**A check yields memory to the stack; free memory is `MemAvailable`** (MCPs
board tasks a282400d and d111690a). diphtheria reserved 16 GB from
2026-09-20, sized when it read 26.4 GB free; once the stack's backends moved
in, `MemAvailable` already excluded them and the reservation counted them a
second time, so the node refused every dispatch (179 `NODE_OWNER_RESERVED`
ticks by 18:30Z on 2026-09-29). From then the Linux capacity probe
(`fleet.core.linux_capacity_probe`) also took off what every memory-capped
stack container could still grow into, so a job would never meet a worker
growing to its cap; on colossus that held back 17.13 of an idle host's
19.59 GiB available (8d3e4b16, 2026-10-15). The kernel decides instead now:
every check starts through MCPs' fleet-check-unit at `OOMScoreAdjust=1000`
with `OOMPolicy=stop`, so when the host runs out the check is ended before
any stack container, and the whole of it, with the result `oom-kill`
(`fleet.core.linux_unit_end`). `fleet.cli.node_settle` then gives such a job
back to the queue rather than closing it failed, and the queue requeues it
once and fails it the second time (`fleet.cli.job_close.give_back`), so a job
too big for any node never loops. `free_ram_gb` is `MemAvailable`, and a
node's `reserved_ram_gb` is the only memory dispatch holds back, for whoever
uses the machine. The compose caps stay, as runaway containment.

**That every stack host's compose caps can fire is summed in MCPs** (MCPs
board task 8d3e4b16). On 2026-10-15 a fifth doc-extract replica took the
caps diphtheria declared past what the probe then read free, and nothing
had counted the caps against the host. MCPs' `host-memory-budget.test.ts`
fails when the caps a stack host's compose files declare could not all be
reached before the host runs out, from `scripts/fleet/host-memory.json`,
which `make host-memory-measure` there measures on each host in one read:
its `MemAvailable` and each capped container's cap and resident memory.
colossus's `reserved_ram_gb` is 1.5 since 2026-10-15: its 6.0 held memory for
`glimmer.service` and a desktop session, and the operator stopped glimmer
and ruled colossus a server. Its `reserved_cores` fell from 8 to 4 the same
day for the same reason: four were glimmer's and the desktop's (aa8a6d0e1),
four the OCR service's two torch processes at `OMP_NUM_THREADS=4`
(3f384639a), which stay.

**A node on its battery takes no check** (MCPs board task 3268afdf). The
Linux capacity probe prints `on_battery=yes` when any
`/sys/class/power_supply` entry of type `Battery` reads `Discharging`, and
`no` otherwise, a node with no battery included; a probe that prints neither
is unreadable, never read as mains. `capacity.assess` refuses such a node
with `NODE_ON_BATTERY` after the disk refusal and before every load
refusal, since no load falling clears it, and the node takes the next job
once it is back on mains. On 2026-11-03 loki, off its charger, drew 23 to
32 W through back-to-back NixOS VM checks and fell from 35 to 30 percent in
seven minutes.

**A node that cannot reach the internet takes no check** (MCPs board task
e70cdf05). The Linux capacity probe asks, from the node, both package indexes
a check's setup downloads from, `curl --head` to `https://pypi.org/simple/pip/`
and `https://registry.npmjs.org/` with 3 s to connect and 5 s in all each, and
prints `egress_<n>=<curl exit> <target>` per target, then `egress_count=`
(`fleet.core.linux_egress_probe`). Any HTTP answer is reach, and a node reaches
the internet when one index answers. A count that is missing or zero, a counted
target with no line and a curl the shell could not run (exit 126, not
executable, or 127, not found) make the probe unreadable, never reach. `capacity.assess` refuses a node that reached neither with
`NODE_EGRESS_LOST`, naming each target and curl's failure, after the battery
refusal and before every load refusal, so the node runner's gate claims nothing
and its tick tells the queue why. On 2026-11-25 lavender lost its IPv4 lease to
the LAN's DHCP and still answered ssh over the tailnet, so it went on claiming
checks, and fleet job 376c6670 failed `make setup` in packages/maketools as
that package's own red.

**How many runs a node holds is live, not declared** (MCPs board task
939ec5c7). Every node used to declare `max_concurrent_runs`, and every node
declared 1: on 2026-10-02 thirteen jobs queued behind four running while the
probes showed memory a second run could have used. The field is gone from
`NodeBudget`, the registry and every reader. `capacity.assess` now charges a
node's live runs first, from the ledger (`records.live_load`): the workers each
was granted come off the node's cores and `workers x worker_ram_gb` comes off
its free memory, whether or not those workers have spawned yet, and what is left
is granted. One grant is capped at `capacity.job_ceiling`, half the cores the
owner leaves rounded up and never below the project's `minimum_workers`, so the
first job leaves room for a second. On the fleet as declared on 2026-10-20 the
ceiling was sedona and lacrymal 9, pendragon 7, loki 5, colossus and lavender
4, serendipity 3 and diphtheria 2, unless a project's minimum is higher;
loki left the roster on 2026-10-25 (board task e705f08c). A node whose budget
declares `checks_at_once` of 1 refuses that second job, so since MCPs board task
b96f9da1 its ceiling is every core its owner leaves: on the roster of
2026-11-05, serendipity 6, diphtheria and demure 4, and lenovold 2. That day
serendipity had run MCPs/mcp-shared at 3 workers, with check phases of 100 to
143 s at a load of 1.4.

**A node running several jobs is never offered one its own lease file would
refuse.** The projects a runner hands `dispatch_claim` are the ones that fit by
room, less every one `run_lease.held_on_node` finds held on that node now: a
project already running there (`LEASE_HELD`), and every project declaring a
node-local resource or staging a companion that another run there holds
(`RESOURCE_HELD`; every testdb project was one, through the node's own
`corvis-fleet-testdb`, until MCPs board task f50e40ea). A claimed job refused
for either is closed for good, so the job stays queued for another node or a
later tick, and the runner logs what it left out.

A node shared with CI keeps its headroom through its reservations, not a run
count: lavender became a CI runner on 2026-09-06 and `opus-artifact-sweep-0902`
saw a heavy job saturate it until ssh connections were **reset** (TCP 22 and 445
open, tailscale direct: alive and overloaded, not down). That is why
`lavender` reserves 8 of its 16 cores and the linux probe reads the CI
slice, and both still bound every grant.

## The roster, and `enabled`

**The fleet is written down once**, one file per machine under
`registry/machines/`, named by the machine (MCPs board task e447de72).
Until 2026-10-19 it was written down twice: MCPs `fleet-mcp/fleet-nodes.json`
held every machine on the tailnet with its identity and reach, and
`registry/nodes.json` here held the machines dispatch may use with what each
can take. Both declared `enabled` and `platform`, each declared a `gpu` and a
`test_database`, and nothing held them together but a comparison a session
ran by hand. On 2026-09-05 they disagreed about whether loki should answer,
and every auto-select dispatch paid an ssh timeout rediscovering it; on
2026-10-19 lacrymal's `test_database` read true here and false there until a
session noticed. The operator, that day: "One roster. Fold fleet-nodes.json
into the API registry and have everything read it." It lives here because
every dispatch must work with no MCPs checkout present, and MCPs already
reads this registry. Each runner stages the registry it read beside every
run and exports its path as `CORVIS_FLEET_REGISTRY`, so a suite on a node
reads the roster the runner that launched it read.

**A machine's file** carries what this package decodes
(`fleet.contracts.machine`) and what MCPs `fleet-mcp` decodes beside it
(`fleet-mcp/src/registry-types.ts` documents every field):

| field | what it says |
|---|---|
| `role` | `hub` (reaches everything else, runs the docker fleet), `vpn-jump` (holds the UCI VPN and proxies to hpc3; MUST have a Cloudflare tunnel, because a node holding the VPN loses its tailnet endpoint), `worker`, `session-host` (runs the operator's Claude Code sessions), or `client` (reaches the fleet, never provisioned by us: the phone) |
| `platform`, `user` | `linux`, the one platform this package decodes since board task e705f08c, and the account the fleet provisioned (null for a client) |
| `enabled`, `disabledUntil` | whether it is expected to answer at all, and the date a time-bound disable ends |
| `tailnetIp`, `tunnel`, `reachKey`, `bootMac`, `duties`, `ciWorkersPerRunner` | how it is reached and what it holds, read by MCPs `fleet-mcp` |
| `ledger_observer` | which arm records its sessions in the agent session ledger |
| `guest` | null, or `{host, sshPort}` for a machine reached through the one it runs inside |
| `boot` | what it must bring back after a reboot beyond sshd and Tailscale |
| `dispatch` | the reason it takes no dispatched work, or what dispatch may take from it with `held` |
| `notes` | prose for a reader; nothing parses it |

The fleet-wide identity (the fleet's ssh key and its fingerprint, the
Cloudflare zone and account, and `uciVpnProfileSha256`, the SHA-256 of
`uci-duo-profile.xml` measured byte-identical on loki and sedona on
2026-09-04, so a vpn-jump whose profile differs is known not to run the
working nodes' VPN config) is `settings.json`'s `identity`.

**Add a machine here first, as one new file**, which MCPs `fleet-mcp`'s
`fleet-enroll` writes, then audit it. On the new machine, at its console,
the `fleet-node-setup` skill from a CORVIS stick (repo `corvis-stick`,
`stick-templates/skills/fleet-node-setup/`) provisions sshd, the key, the
ACLs, hardening and power policy, then re-measures all of it and exits
non-zero if any did not take.

**Enabling or disabling a machine is one edit and an audit.** `enabled` is
said once, in its file, and decides both what the audit expects and whether
work may be sent there. Then re-run the host-side `fleet-audit` on the hub:
the corvis `fleet_*` tools serve a stored snapshot and probe nothing (a
container on the compose network has no route to a 100.x address), so until
the audit re-runs they keep reporting the old state and are not wrong to. The
MCPs hub runner's `fleet-audit` row also runs it every twenty minutes.

**A time-bound disable goes in `disabledUntil`, never in `notes`.** A date in
prose has no reader: loki's note said "re-enable on 2026-09-08", and on
2026-09-09 it was still disabled while a session reported HPC3 transport down
and named that very disable as why the fallback jump host was unavailable.
`disabledUntil` is compared against the clock on every audit: on and after
that date the machine reports as DISABLE EXPIRED and the run exits non-zero
until somebody re-enables it or moves the date. Null is a standing gap, a box
that cannot answer and has no known return date.

**`ledger_observer` declares which arm records the machine's sessions** in
the agent session ledger (MCPs board task c90b6fb7): `pcsession`
(pcsession-mcp's observer on the hub, every 30 s), `fleet-arm` (this
package's observe pass, every 3 minutes) or `none`. The audit reads the
machine's watermark from `agent_session_observer_passes` (MCPs mig 529) and
reports `LEDGER NOT OBSERVED <node> <age>`, exiting non-zero, when it is
older than three of that arm's ticks or was never stamped.

**`guest` names the machine a node runs inside** (MCPs board task c4fc4f3e).
The first was lavender-wsl, lavender's WSL2 Ubuntu, until lavender's reimage
to Ubuntu on 2026-10-19 (MCPs board task 1e9ab738), and no machine declares a
guest now: the hub's ssh config reached it through lavender's sshd, which ran
`nc` to `127.0.0.1:<sshPort>` inside the distro, and its sshd bound that
loopback address alone. A guest has no tailnet device, so its `tailnetIp` is its
host's, the tailnet policy owes it no hosts entry, and the audit judges its
sshd bind and AllowUsers against 127.0.0.1. This package read the guest's
host as the node's `wsl_host` until board task e705f08c, which removed the
field with the Windows platform; MCPs `fleet-mcp` still decodes `guest`.

**`boot` is what a machine must bring back after a reboot** beyond sshd and
Tailscale, which the audit holds every owned machine to without a
declaration (MCPs `fleet-mcp/src/standard-boot.ts`, board task ebc80a03).
Each unit is a systemd unit or a listener (MCPs `fleet-mcp/src/boot-registry.ts`
accepts no other kind), and says in `purpose` what breaks without it, because that is what
the alert has to say. Declared from a measurement of the machine, never from
memory; `units: []` says it carries nothing else.

**`dispatch` is required, and silence is not a reason.** A string is why the
machine takes no dispatched work and declares no capacity: `austinpc`, the
hub, sat for weeks enabled, 24 logical cores and invisible to the scheduler,
with no way to tell a decision from an oversight, and its file now says why.
An object is what dispatch may take from it (stage root, cores, RAM, CUDA
device, test database, toolchain, budget), with `held` null when its runners
claim work or the reason they do not. A node dispatches exactly when its
machine is enabled and not held, and a held reason on a machine that is off
is refused, since a machine that is off claims nothing already. lavender's
Windows lane was held that way on 2026-09-29 (MCPs board task 7e467416): it
kept its capacity because lavender-wsl's `guest` named it, and stayed
enabled because the audit and the session observer still visited it, so a
runner whose scheduled task outlived the retirement logged `lavender is
disabled in registry/machines/lavender.json; claiming nothing` and asked the
node nothing, until the reimage to Ubuntu on 2026-10-19 replaced both.

Every machine declares `enabled`, and the decoder refuses one that leaves it
out. Neither default is safe: defaulting it to `true` is the defect this
field was added for, and defaulting it to `false` would silently shrink the
fleet with nothing to notice the missing capacity.

**"Was never asked" is not "did not answer."** Three states, three codes,
three different next actions:

| state | what happened | what to do |
|---|---|---|
| `NODE_DISABLED` | deliberately off; not probed at all | edit its `registry/machines` file |
| `NODE_UNREACHABLE` | should have answered, did not | check the tailnet |
| `NODE_MEMORY_EXHAUSTED` | answered, no room | wait |

A reader handed one code for all three goes to the wrong place twice. A named
`--node` that is disabled is refused rather than rerouted, for the same reason
an unreachable one is: running somewhere else answers a question nobody asked.
In auto-select a disabled node is skipped **without an ssh call**, which is the
whole saving — the alternative costs a ten-second `ConnectTimeout` per node per
dispatch.

## The lease is the part that fixes incident (1)

A dispatch takes a lease on `(node, project)` and holds it for the run, so two
`make check`s on one project on one node cannot overlap and the environment
mutation is serialised **by construction** rather than by everyone
remembering. Different projects on one node run concurrently.

Expiry is required and has no "forever" spelling: the failure being designed
against is a wedge, and a wedge holding an unexpiring lease turns one stuck
suite into a project nobody can ever build again.

## How a dispatch is put on a node

Tar, because no node has `rsync` and all three have `tar`. Not git: uncommitted
work is the normal state here and the standing rule is no branches, so "push
and pull" would refuse to dispatch the thing you are actually working on.

The archive crosses over **scp**, as bytes. Until 2026-09-26 it crossed as one
base64 line streamed into PowerShell, because raw bytes do not survive ssh
INTO a shell; scp uses ssh's file transfer, where no shell reads them. The
base64 route's cost grew with the archive through a pipeline that reads line
by line: an 83 MB archive did not land on serendipity inside the 120 s ssh
deadline, and scp copied it in 7.3 s with its digest intact (MCPs board task
140e7042).

The node digests the landed archive and reports. **Only then is it told to
unpack.** Verifying after extraction would mean an unverified tree had
already landed where the build looks, and a truncated tree builds and fails in
a way that reads as the code's fault.

`.venv` leads the exclusion list, and not for tidiness: it is the thing this
package exists to stop two dispatches sharing, and one machine's has absolute
paths baked into it. The node builds its own from the lockfile that is sent.

**The archive itself is built outside the repository**, and getting that wrong
twice is instructive. Left beside `fleet.json` it was staged by the next
dispatch, which grew 185 KB → 1.4 → 4.5 → 13.5 → 20.7 → 42.5 MB, each carrying
its predecessors. Excluding the directory it sat in fixed the size and broke
something worse: `tools/hpc3` commits 294 run documents under
`tools/hpc3/runs`, force-added past the monorepo's `**/runs/` ignore, and its
suite reads them — so the exclusion failed four of its tests for a reason that
read as hpc3's fault. A scratch file inside the tree being staged is the whole
error, and excluding a directory to compensate is how a fix becomes a second
bug.

**A project is not the unit of staging, and the first real dispatch proved
it.** `tools/fleet` went to sedona as one directory, which is what "dispatch a
project" reads as and cannot build: its `pyproject.toml` resolves
`platform-core` at `../../libs/platform_core`, its Makefile includes
`../../scripts/make/shell.mk` and calls `../../tools/maketools/scripts/run.py`
(which puts `libs/platform_core/src` on `sys.path`), its `scripts/guard.py` imports from
`<root>/libs/monorepo_guards/src`, and those rules then read
`monorepo-guards.toml` from the root. `fleet.core.manifest` computes the set:
the project, its transitive **path dependencies read out of the manifests that
declare them**, and the shared paths the monorepo asserts about its own layout.

The path dependencies are read from `pyproject.toml` rather than declared
beside each project in the registry, because poetry already reads the
authoritative list every time anybody builds and a second copy drifts silently
in the direction of staging too little — which surfaces as a lockfile error on
a node and reads as the project's fault.

## The other kind of lease: a thing there is one of

A `(node, project)` lease serialises a project's environment on one machine.
Some suites contend for something a node does not own. MCPs `packages/db` runs
`migrate-test` before vitest, and that applies migrations to a single shared
`corvis_test` — two of them deadlock on an `AccessExclusiveLock` whether they
are on one machine or three. Distributing that suite moves the CPU contention
off one box and leaves the database contention exactly where it was, and makes
it worse: two nodes cannot see each other's processes, and a per-node capacity
check admits both while neither node is short of anything.

So a project may declare what it needs exclusively:

```json
"packages/db": {
  "worker_ram_gb": 0.5, "minimum_workers": 4, "expected_minutes": 6,
  "exclusive_resources": ["corvis_test"]
}
```

The names are free strings, because what is exclusive is a fact about the
world rather than about this package — `corvis_test` is one database because
there is one, and no introspection here would discover that.

**It is the same lease record**, not a second kind of claim. One thing to
expire, one to release, no way for two to disagree about whether a run is
still going.

`RESOURCE_HELD` is a separate code from `LEASE_HELD` because the two send a
reader in opposite directions. An environment is per node, so the answer is
another node. A fleet-wide resource has no second copy, so the answer is to
wait — and the refusal says so rather than leaving somebody hunting for
capacity that could not have helped:

```
cannot dispatch: corvis_test is held fleet-wide by opus-weight-injection-0902
(run tools-fleet-1788562637, tools/fleet on sedona), 570s remaining;
there is one of it in the fleet, so no other node is an alternative
```

It is checked **before any node is probed**, by both `fleet-run` and
`fleet-preflight`, through the same function `leases.acquire` enforces with.
Probing three nodes to collect three identical refusals costs three round
trips and produces a message shaped like a capacity problem.

## What a project requires of a node: `required_tags`

Some suites cannot run on every kind of node, whatever is free on it. The
first was `slime` (MCPs board task 41f45bd7, 2026-09-21): its browser project
drives a real scene through headless Chromium on the machine's GPU with ANGLE
over Direct3D 11, refuses every other platform by name
(`slime/scripts/chromium-launch.ts`), and under the software rasteriser draws
a frame every few seconds, so on a CPU-only or linux node it would not fail —
it would time out, in a way that reads as a regression in the change under
test. So a project declares what it needs, and the declaration is REQUIRED,
`[]` for the ordinary suite any node may run. slime required `gpu` and
`windows` until board task e705f08c, and left the registry with idle when
the operator retired both games on 2026-12-03 (MCPs board task da2de05c).
centipede is the browser project that requires `gpu` now, for the WebGL its
browser suite draws in Chromium (MCPs board task 2a06915d):

```json
"centipede": {
  "worker_ram_gb": 1.5, "minimum_workers": 8, "expected_minutes": 5,
  "required_tags": ["gpu"]
}
```

The eight-worker minimum reserves 12 GB for the ordinary browser check and
uses Lavender's eight available dispatch CPUs as one allocation. Admission
still refuses a grant that would exceed a node's CPU quota, owner reservation
or free memory. The five-minute estimate describes the required check; the
execution lease retains its separate slack for setup. Optional mutation keeps
its separately measured checker and runner memory. These resource settings
do not prove a candidate finishes within five minutes: the complete check's
elapsed time and coverage decide that (MCPs board task 36042b1c).

**A node never declares tags.** Its tags are DERIVED from the two measured
fields it already carries: `platform` gives `linux`, and a `gpu`
that is a device rather than `null` gives `gpu` (`fleet.contracts.tags`). A
declared `tags` column would be a second copy of those facts, and the copy is
the one that drifts: a box whose card was pulled would keep its `gpu` tag
until somebody remembered the list. Derived, the tag is exactly as true as the
measurement, and `gpu` keeps the meaning it has always had here — a CUDA
device `nvidia-smi` reports, never an integrated adapter. The fleet audit's
`roster.gpu` row holds each declaration to the devices its inventory reads
through `nvidia-smi` on every pass (MCPs board task e447de72), which is how
"which nodes may carry this tag" is a measured fact: sedona, lavender and
diphtheria, as of 2026-10-20.

The planner checks tags **first**, before disk, cores and memory, and
refuses with `NODE_LACKS_TAG` naming the tags missing:

```
colossus lacks gpu: the project requires gpu and this node carries linux.
Tags come from the node's declaration and from the tools its toolchain probe
found, so the answer is another node, or this one once the missing tool is
installed.
```

Auto-select skips such nodes, and when EVERY node that answered refused on
its tags the fleet-wide refusal is `NODE_LACKS_TAG` too — nothing is full and
waiting fixes nothing — while one tagged node that is merely busy keeps the
capacity answer, because that node will take the work later. A project
naming `windows` or `elevated` is refused at decode, since no node carries
either after board task e705f08c.

**`centipede` is a project of another repository**,
`github.com/wagner-austin/centipede` (private, the same account as this one),
not a path under `--repo-root`, so `fleet-run` (which stages the working tree
under that root by its `pyproject.toml`) refuses it at staging with
`PROJECT_MANIFEST_MISSING`. The queue path runs it: its `source` names that
remote with `path: ""`, MCPs as a companion, and the install steps a clean
export needs (MCPs' `fleet-prepare install`, `npm ci`, then `npx playwright
install chromium`), and `fleet-node-agent` exports the submitted sha from it.
slime was the first project of this shape (fd5cabfa, A2) and left the
registry on 2026-12-03 (MCPs board task da2de05c). The MCPs packages
(`MCPs/packages/wiki-search`, `MCPs/mcp-shared-py`, `MCPs/packages/maketools`
and the rest) are the same shape: another repository's remote, the package's
directory as `path`, and the install its checkout needs at the repository
root.

**`MCPs/packages/wiki-search` requires `linux`** (MCPs board task fd5cabfa,
2026-09-25). Its install builds `hnswlib-node` from source with node-gyp,
which needs a C++ toolchain, and the nodes of the time had none:
dispatch job dd0b2ab3 failed on sedona with node v24.20.0 at `gyp ERR!
find VS`, and de32d61e on serendipity the same way under node 18. Its only
passes, 6c81f413 among them, ran on diphtheria, whose linux toolchain builds
it. The tag said so rather than letting a Windows node claim a check it
could not install, until no Windows node was left (board task e705f08c).

**`MCPs/execution-twin` requires `docker`** (MCPs board task 83b5c38f,
2026-10-21). It is the execution workspace again, ending with MCPs
fleet-prepare's `twin-lane` phase, whose marker makes its `make check` run
`tests/passkey-twin.test.ts` alone: mcp-proxy's `make test-twin`, which
starts Keycloak and mailpit, so the build runs as execdocker against that
user's rootless daemon. A push from ziggurat touching one of mcp-proxy's
Keycloak twins queues it, because a node runs a project's `make check`
whatever the command (`MAKE_TARGET`), and only `vitest.twin.config.ts`
includes the twins. Since MCPs board task 94d23062 sent a push's container
suites to their project's fleet `make test`, the twins, which that run never
includes, were refused as UNRUNNABLE; before it they ran on ziggurat and
failed EACCES on `/var/run/docker.sock`. It names no node, so any node
carrying the tag runs it, and it is no deploy gate: `MCPs/execution-deploy`
runs the same case.

**`osrs-lab/desktop-input` and `osrs-lab/observer` require `docker`** (board
task fd8e5f9b, 2026-11-02). They are Java builds, and no node has a JDK,
Gradle or an X server: colossus, demure and lavender each answered none of
`java`, `gradle`, `xvfb-run` or `openbox` over ssh that day. So each
directory's `make check` builds the image osrs-lab's `desktop-input/Dockerfile`
pins (JDK 17, Gradle 8.10.2, Xvfb, Openbox), tagged by that file's hash, and
runs Gradle in it under Xvfb with Openbox, so the desktop tests drive the
container's own screen. The tag sends it to execdocker's rootless daemon,
which runs that container. Gradle and JaCoCo print no counts of their own,
so the build's `check-summary.gradle` init script prints `TESTS TOTAL:` and
`COVERAGE TOTAL: lines <c>/<t> branches <c>/<t>` lines, and the verdict
reads them (`GRADLE_COVERAGE_TOTAL`). Run that
way on colossus, desktop-input passed 68 tests at lines 592/592 and branches
378/378. The observer ran 477 tests and stopped at its own coverage gate,
lines 725/951 and branches 461/646. Each declares 4 workers of 1.5 GB, the
4 cores and 6 GB its runs were measured in.

**`osrs-lab/build-runner`** (board task 7de1aee5, 2026-11-15) owns the
shared container and Gradle runner's CPU-grant, cache reuse, invalidation,
deliberate-fault and concurrent-reader checks. Its separate Docker-lane
project holds workers of the Java modules' 1.5 GB, but at least six of them
since board task 078a80b0: its 22 lanes, two cores each where the grant
allows, share the grant two at a time at four, and five of its eight runs at
four from 2026-12-05 to 2026-12-08 overran the 300 s budget, while every run
at six to eight finished inside it (colossus 258 s and sedona 245 s at six,
loki 211 s at eight).
The OSRS package lift moves those shared checks out of desktop-input, whose
own check continues verifying native input. The registry is published before
the consuming repository moves its shared runner into this directory.

**`osrs-lab/observer-input-coverage`** (board task 4a83389f, 2026-11-02) is
the same observer build with one per-class JaCoCo gate in place of the
module's: its `make check` runs the observer's tests and then only that
directory's report and verification over the observer's input classes that
read no live Client, so the `COVERAGE TOTAL` the verdict records is those
classes' alone, and `check-summary.gradle` prints a `COVERAGE CLASS` row for
each. On colossus it passed 479 tests at lines 142/142 and branches 66/66,
with the same tags and workers as the observer.

**`osrs-lab/recorder`** (board task bc97ff15, 2026-11-04) is the passive
recorder's own `make check`, run in the same image since osrs-lab 6cf54e9. Its
release gate merges the recorded logged-in coverage of its live readers and
refuses a recording whose class ids differ from the build. On colossus it
passed 359 tests at lines 1723/1723 and branches 1453/1453, with the same tags
and workers as the observer. **`osrs-lab/recorder-release`** (the same task)
goes on to the jar: its `make check` runs the recorder's packaging gate,
`shadowJar`, then starts the archive it packed accountless under Xvfb, closes
its window through the window manager and requires that jar's own complete
audit of the trace it wrote; on colossus at osrs-lab bc0a28b it passed with
the same counts.

**`osrs-lab/brain`** (board task 488e5f06, 2026-11-04) is the planner
library's own `make check`, run in the same image since osrs-lab 4fd53f3; it
holds the hash-pinned manual-play replay corpus the observer's replays also
read. On colossus it passed 267 tests at lines 1112/1112 and branches
1109/1109, with the same tags and workers as the observer.

**`osrs-lab/live-coverage`** (board task 488e5f06, 2026-11-04) is the shared
check of kept JaCoCo live runs that the recorder's and the observer's coverage
gates both execute, refusing a run whose classes or class ids differ from the
build's, run by its own `make check` in the same image. On colossus, over the
sources osrs-lab 7558b0a committed, it passed with input-policy, 13 tests at
lines 85/85 and branches 60/60, with the same tags and workers as the observer.

**`osrs-lab/manual-desktop`** (board task b2ee9cbe, 2026-11-05) is the manual
desktop image's own `make check`, run in the same image: its configuration
tests start real PulseAudio daemons against the image's audio files, beside
input-policy's. The directory holds no main source, so the `COVERAGE TOTAL` the
verdict records is input-policy's. On colossus at osrs-lab e33ff2b, the commit
whose `manual-desktop/Dockerfile` change made it needed, it passed 9 tests in
30 s at lines 37/37 and branches 26/26, with the same tags and workers as the
observer.

osrs-lab declares no phone project. On 2026-12-08 the operator ruled it full PC
with no mobile (MCPs board task c75c1019), so osrs-lab removed its `mobile` and
`phone-run` directories and the registry dropped `osrs-lab/mobile` and
`osrs-lab/phone-run`.

**`osrs-lab/input-policy`** (board task b2ee9cbe, 2026-11-05) is the input
boundary policy's own `make check`, run in the same image since osrs-lab
6176e3d: its tests at full coverage and its scan of every module's production
sources. Its `packaged-classes.gradle` is the packaged-class gate the recorder
and the observer's login plugin artifact apply. On colossus it passed 5 tests in
18 s at lines 37/37 and branches 26/26, with the policy scan over 138 production
sources, and the same tags and workers as the observer.

**`osrs-lab/character-site`** (MCPs board task 6f9947b1, 2026-11-19) is the
Jagex character page driver's own `make check`, run in the same image, which
carries Google Chrome stable for it: its tests start a real headed browser,
Playwright's own Chromium and Google Chrome, as an ordinary process against
pages they serve on two loopback origins and attach Playwright over the
debugging port, with every line and branch covered. Its verbs against the
live site run by hand on loki, on the operator's screen, and never here. Same
tags and workers as the observer.

**`osrs-lab/watched-run`** (MCPs board task 9c14235d, 2026-11-19) is the
watched run script's own `make check`, run in the same image: the observer's
liveClient gate builds the live client, and `watched-run/test.sh` then runs
every verb and refusal of `watched-run.sh` (start, alive, status, request,
close, restore) against a real client under xvfb-run. quick-run's `host.sh`
calls only some of those verbs, and until this entry no node or CI ran the
suite. Same tags and workers as quick-run.

**`osrs-lab/quest-reference`** (MCPs board task ad70ea01, 2026-11-20) is the
Quest Helper reference adapter's own `make check`, run in the same image: it
fetches the unmodified Quest Helper source the RuneLite Plugin Hub publishes,
compiles it against the newest RuneLite release, resolves every RuneLite
reference its classes make, and holds the adapter, the shop item highlights
of a purchase step among what it exports, to a full line and branch gate. The
observer's check runs it as a subproject: inside fleet job 62eecd0e at
osrs-lab 283a9bc6 on serendipity its 8 tests passed at lines 123/123 and
branches 38/38, but until this entry no fleet line could name its own
verdict. Same tags and workers as the observer.

**`coax-drone/site`** (MCPs board task c88f1f08, 2026-11-12) is coax-drone's
site directory's own `make check`, the pages lift.austinwagner.org serves: it
installs the site's pinned TypeScript, type definitions, Playwright and
three.js from its own `package-lock.json`, installs Playwright's Chromium
into the cache the fleet points it at, type-checks every module, and runs the
site's `tests` under node's built-in runner at 100% of the covered modules'
lines, branches and functions, reading the committed CAD export and wiki from
the same clone; its browser cases open the pages in headless Chromium with
SwiftShader's software WebGL, and the last of them holds `pages.mjs` and
`model.mjs`, which only a browser runs, to every line and branch from
Chromium's own coverage. It needs no image, install step or companion, only a
Linux node with node 22.8 or later for the coverage thresholds; every node
measured on 2026-11-12 runs v24.22.1. Fleet job 5c236243 passed it at
coax-drone 4484f0c on loki, 60 tests in 209 s at one worker.
The repository's root check, which needs FreeCAD's kernel, is the separate
project `coax-drone` (06e04ed3f): its install step bootstraps the pinned
FreeCAD environment and it stages MCPs beside the export as a companion.
It declares a minimum of five workers (MCPs board task d3e5e7b1) because its
check has a 300 s budget and nothing narrower has fitted it: on 2026-12-06 the
focused suite alone took 246 and 255 s at three workers on sedona (fleet jobs
74eb483d and 82bbe19e) and 222 s at four on colossus (05aff3b7), with a
replay phase of about 120 s still to run, and the one pass that day was at
five on sedona (28bda301, 299 s). A node that affords fewer refuses the job
instead of starting a run its budget ends.

**`fairy/art`** (MCPs board task 5211b20a, 2026-11-23) is the fairy
repository's art pipeline, the Python package that turns Gemini's 21:9
masters into the 1600 x 720 plates the fairy's touchscreen shows and
verifies every committed asset against its record. Its `make check` installs
itself with poetry and reads mcp-shared-py and maketools from the MCPs
companion, and its mutation step measures the commit against
`origin/main`, so it declares `base_branch` `main`. Its Makefile takes zlib
from the companion's fleet flake with `nix build`, because Pillow's wheels
link the system's `libz.so.1` and a plate's PNG bytes depend on which zlib
wrote them; every enabled worker measured on 2026-11-23 runs NixOS with nix
on its PATH, so it needs only `linux`. Its 282 tests peaked at 261 MB
resident in one process on ziggurat (fairy a0e1acc).

## A project that names its node: `node`

A tag says what KIND of node a suite needs; a few suites need one particular
host, because they read what only that host holds, and no tag singles a host
out. The first were MCPs' served lanes (MCPs board task bf7a9460,
2026-10-15): `MCPs/execution-served-diphtheria` and
`MCPs/execution-served-colossus` each compare the files that host's own
search container serves on `127.0.0.1:8090` with the commit's, and a run on
any other node would read nothing. So a project may name its node:

```json
"MCPs/execution-served-colossus": {
  "required_tags": ["linux", "cxx"], "node": "colossus", ...
}
```

The key is optional and absent for every other project. The workspace
refuses a name it does not declare, and a node whose `host` is another name,
because `capacity.assess` matches the pin against the weighing node's host.
Every other node refuses the project with `NODE_NOT_PINNED`, first, before
its tags or capacity are weighed, so a runner is never offered it
(`fitting_projects`) and nobody who submits the check has to name the node.

`tools/fleet-execution-runners` is this package's own (MCPs board task
715b9ec5, A3). It was pinned to `lavender-wsl` and left the registry with
that guest on 2026-10-19, and it is declared again, pinned to `lavender`,
once runners run there. Its `make check` is this package's
`execution-runners`, which passes `--runner-host=lavender` to the suite and so
runs only the `host_runner_units` cases (`tests/_host.py`): they read, on the
host and as the fleet user, that every runner unit `runners.json` declares
for lavender is active in `listeners.slice`, that slice unbounded and
`runners.slice` at the roster's `memory_high_gb`, and every live
`Runner.Worker` in its own job scope; and they fill a slice of the fleet
user's systemd manager past its high, swap denied, beside an unbounded
sibling, and require the probe inside it to stall and the sibling's not to.
Each prints what it read as a `host reading:` line. It is no roll or deploy
gate: a runner a job holds mid-move fails it, which is what it is for.

`MCPs/execution-netboot-lacrymal` (MCPs board task d387271d) is pinned to
`lacrymal` because its case builds the installer over ssh on the netboot
duty's holder, arms and serves a clean Secure Boot VM's install through
MCPs' `fleet-netboot`, which mints the VM its own tailnet key, and then
reaches the VM over ssh at its tailnet address: lacrymal's tailnet grant
reaches every node. It was `MCPs/execution-netboot-diphtheria` until the
leaf-worker policy (MCPs board task b43ca6be) denied diphtheria the build's
ssh to citrine, and the operator chose the lane's move over a grant (MCPs
board task cbf5ac4e). Its last install step, `netboot-lane
ENV_FILE=/home/corvis/PROJECTS/MCPs/.env VM_HOST=lacrymal`, copies only the
tailnet writer client's two lines from that host's workspace `.env` into the
export, after the steps whose untracked files the node stores, so the client
is never stored with the tree, and names the host whose KVM boots the VM.
lacrymal's `.env` gets those two lines from MCPs' `duty-host-provision`, which
gives them to the machine this row pins. The VM boots on lacrymal's own KVM,
reached over ssh as any VM host is, reserving its four cores in
`.fleet/reservations`; lavender, its host until then, is retiring, and
diphtheria never held it, since on 2026-10-18 its stack left 3.6 GB of the
guest's 7.5 GB (job 86c7afcc). Its server listens on the definition's fixed
port, so `netboot-http-8780` is its exclusive resource and two runs never
start at once.

`MCPs/execution-deployed-demure` (MCPs board task 03b683d2) is pinned to
`demure` because its case runs MCPs maketools `deploy-kept` against the
database host's own checkout, `/home/corvis/PROJECTS/MCPs`: its newest
deploy record and the journaled hold that wrote it, held against the
postgres and every container of the stack running there, which only that
host's fleet user reads. It was `MCPs/execution-deployed-diphtheria` until
the database moved to demure (MCPs board task 43fa3a6c): diphtheria's deploy
now migrates nothing, so only demure's hold journals the kept database. Its
last install step, `deployed-lane`, writes the marker that makes the
execution workspace collect `tests/deployed` alone, so an audit's `command
MCPs execution-deployed-demure` line carries no other case's verdict. It
takes no exclusive resource: it only reads.

`MCPs/execution-egress-demure` (MCPs board task 523a7445) is pinned to
`demure` because its case runs one probe inside `mcp-watcher` and one
inside `mcp-doc-extract-api`, the stack's containers there, to reach
Garden Grove's archive at ggcity.org through the host's own address. It was
`MCPs/execution-egress-diphtheria` until those containers moved to demure
(MCPs board task ae130923); its case then reached them over ssh, which the
tailnet policy took from diphtheria when it became a leaf worker (MCPs board
task b43ca6be), so it runs beside them (MCPs board task b8230060). Its
last install step, `egress-lane`, writes the marker that makes the execution
workspace collect `tests/egress` alone. The site has dropped that address
since 2026-10-19 (MCPs `fleet-mcp/README.md`, Known gaps), so the case is red
until the block lifts, and a lane of its own keeps that red out of every
served check and the probe off every served run. It takes no exclusive
resource: two requests a run are all it sends.

`MCPs/execution-lead-lacrymal` (MCPs board task 770837b7, A1) is pinned to
`lacrymal` because its case runs one real planning pass, and the session
host admits that node's own key. The case starts `taskboard-mcp` over the
run database its `test-database` step prepared on the node's loopback,
carries the port to the session host's loopback with `ssh -R` (the node's
firewall admits no inbound port), and
runs session-audit's planning program, which launches a `claude -p` there
whose only MCP server is that board. Its last install step, `lead-lane`,
builds session-audit's venv and writes the marker that makes the execution
workspace collect `tests/lead` alone, so no other lane spends model usage.
That database is the run's own, so the pass that reads and files there
holds no exclusive resource (MCPs board task f50e40ea).

## The staged tree is made a git repository, and that is not decoration

Ruff honours `.gitignore` and applies it **only inside a git repository**. A
tree that carries the file but no `.git` therefore lints every path the
repository deliberately excludes.

Measured dispatching `tools/hpc3` to lavender: 902 ruff errors, all in
`tools/hpc3/runs`, which `.gitignore` line 170 excludes as build artifacts
while explicitly tracking the run documents beside them. The same tree with
`git init` run in it reports `All checks passed`. Locally `ruff check .`
passes and `ruff check . --no-respect-gitignore` reports exactly 902 — the
same number, which identifies the mechanism rather than suggesting it.

So `staging.stage` initialises a repository after extracting, and
`.gitignore` travels with the tree. Neither is any use without the other.

**The index is filled as well, since the first fleet verdict** (board task
`fd5cabfa`, 2026-09-21T10:03Z): `MCPs/packages/maketools` on diphtheria read
`1 failed, 416 passed`, the one failure asserting that `git ls-files
CLAUDE.md` names the file, which in a repository with an empty index it does
not. A checkout's suite reads its own tracked set (maketools' `lint-makefiles`
lints exactly the tracked Makefiles), so the init script indexes the tree and
commits it under the export identity (`packages/db`'s migrator reads `HEAD`,
board task 6bbfd171).

**The index is forced, since API board task 0b3591d7** (2026-10-03). The
staged tree is exactly the archive of the commit, so every file in it is one
the commit tracks, and `git add --all --force` indexes all of them. A plain
`--all` applied `.gitignore` instead and dropped every tracked file it
ignores, which is every force-added one: `tools/hpc3` at f75c4a94 on
lavender-wsl read `1 failed`, its run-document audit reading `git archive
HEAD` and finding only the one sweep a `.gitignore` negation re-includes,
with the nine force-added sweeps beside it missing. Ruff reads `.gitignore`
patterns, not the index, so the lint the repository was made for is
unchanged.

**The alternative was an `exclude` in the project's own ruff config, and it
would have been wrong.** The repository already states which paths are build
output; a ruff `exclude` restating it is a second copy of one policy, and the
copy that drifts is the one nobody looks at. Reproducing the environment a
build is defined against is this package's job, not the project's.

## A project's suite may read outside its own directory

`tools/hpc3` was dispatched to lavender and four of its tests failed: its
suite reads `docs/RESEARCH.md` at the monorepo root, the index of every body
of work on the machine, and a staged tree did not have it. Same class as the
guard rules that resolve their declaring module from the root — except the
guards can be *asked* (`monorepo_guards.external_inputs`) and a project's
tests cannot, because nothing but the project knows what they open.

So the project declares it:

```json
"tools/hpc3": {
  "worker_ram_gb": 0.25, "minimum_workers": 4, "expected_minutes": 5,
  "external_paths": ["docs"]
}
```

The declaration can drift from the code, and that is accepted rather than
solved: the drift surfaces as a loud remote failure naming the missing file,
which is exactly how the field was found. A declared path that has since been
renamed is refused at dispatch rather than at tar, because `tar: docs: Cannot
stat` names a path and the reader's actual fix is to edit the workspace.

### Why `tools/hpc3` left the registry on 2026-09-06, and why it is back

`tools/hpc3` was a declared project until 2026-09-06, when it was removed. Five
dispatches of it failed over two days, every one recorded in the ledger as
`failed`, and none of them was an hpc3 defect.

Its suite asserts over the **whole monorepo**, not over its own directory.
`tests/test_exported_env_readers.py` walks `("libs", "services", "clients",
"tools")` to prove every exported variable is read by something, and
`tests/test_committed_specs.py` resolves the `model_trainer.*` symbols an
image spec names. On a staged tree those tests do not merely fail — **they
answer wrongly**, reporting `HPC3_JOB_NAME: exported, read by nothing` when the
reader exists and simply was not staged. The counts settle it: 1484 tests
locally, and on lavender 1478 passed + 4 failed + 2 skipped, the same 1484,
with only the tree differing.

`external_paths` could not express this. The four working trees measured
**139 GB** (`services` alone was 130 GB) against the ~34 MB archive an hpc3
dispatch shipped then, so no declaration made the suite correct on a node,
and it was removed rather than left to answer wrongly.

The premise no longer holds. A node-lane check now ships `git archive` of
the submitted commit, and since board task 140e7042 that archive is the
WHOLE tracked tree less the data directories `data_paths` declares
(`fleet.core.archive_scope`): every package's source under `libs`,
`clients` and `tools` travels, and the 139 GB was untracked working-tree
data that was never going to. The readers `test_exported_env_readers.py`
walks for and the `platform_core` modules `test_committed_specs.py`
resolves are tracked source, so they are on the node. API declares no data
directory since 2026-12-08: `tools/hpc3/artifacts`, the last one, was the
ML research's run output and left with its archive (MCPs board task
067cc19d; tag `archive/2026-12-08-ml-research`).

## Cancelling

`fleet-cancel` kills exactly one dispatch by name. There is no sweep, no
"cancel everything on this node", and no age heuristic — a direct response to
what this fleet is for, since the incident behind it was work destroyed by
something that was not trying to destroy it.

It **will** cancel a run whose lease has already lapsed. That is precisely the
wedge case, and refusing because the lease is gone would leave the only tool
that can stop it unable to.

**A stop ends the build's whole process tree, not only its task.** The
build is a transient systemd user unit, and stopping it stops its control
group, every process the build started whatever became of its parent. A
Windows build needed a recorded `$PID`, `taskkill /T` and a kill-on-close
job object for the same (measured on sedona 2026-09-23 and in MCPs board
task e40bca34); all three left with the fleet's last Windows node (board
task e705f08c).

**The node runner stops two kinds of run by itself**, through the same
`fleet.core.stop` path (MCPs board task fd5cabfa):

- **One whose queue job was cancelled under it.** `dispatch_cancel` marks the
  queue row terminal and has no route to a node, and a cancelled job is not
  live, so until this nothing looked at it again: slime-1790104328 was
  cancelled at 2026-09-22 20:22Z and closed here only at 00:49Z, by hand. A
  tick now lists the jobs cancelled while its runner held them (a cancel keeps
  `claimedBy` and `runId`) whenever this machine's ledger has a live run on
  the node that no held job names, and stops each one it finds, closing it
  `cancelled`. A live run no cancelled job names, a `fleet-run` by hand, is
  left alone.
- **One still running past its lease.** A renewal used to have no deadline,
  so a hung suite held its node for as long as it stayed hung. Past
  `started + expected_minutes × 60 × 2` the environment is unprotected, so the
  runner stops the build and closes the job `failed` with exit 124 and
  `LEASE_NOT_HELD` in its verdict. A suite that legitimately needs longer
  needs a larger `expected_minutes`; slime's went from 12 to 15 on
  2026-09-23 because its measured runs took 1258 to 1446 s against a 1440 s
  deadline.

## Why this is not `tools/hpc3`

hpc3's contracts are Slurm-shaped — partitions, `sbatch`, GRES, requeue,
preemption, service units — and a workstation over SSH has none of those.
Forcing them in would mean optional fields, and `hpc3.contracts.workspace`
deliberately makes the illegal state unrepresentable rather than branching on
it. What lifts is the *pattern*, and it lifts wholesale: one strictly decoded
workspace, preflight before dispatch, an append-only ledger row per dispatch,
declared budgets checked before and during.

## The one rule about talking to a node

**Never interpolate a remote command.** Probing three nodes that way failed
twice on 2026-09-04: the quotes were stripped by the shells the command
crossed, and the second attempt arrived as unquoted bare words, a parser error
on the far side. `fleet.core.remote` renders the script, sends it over stdin, and runs it
by path, so the bytes that run are the bytes that were sent.

**And the rule applies one layer further in.** A build passed inline is
quoted once for the launcher and again for every shell it crosses, and one
quote misread there turns the rest of the build into arguments nobody wrote.
So the build is its own script file, sent and named by path, and the launch
interpolates one path and no code.

## One dialect: `sh`

Every node declares `platform` `linux`, and the decoder refuses any other
since board task e705f08c (the operator, 2026-10-25: "so no windows shit
then ok"). The identity registry declares the same field; the fleet audit's
`roster.agrees` row fails a node the two disagree on. `fleet.core.dialect`
renders every act as `sh`: how a file is written over ssh (`mkdir -p … &&
cat >`), how a script is run by path (`/bin/sh`), how the archive scp landed
is digested (`sha256sum`), how capacity is read (`/proc/meminfo` and `df`),
and how the suite is detached from the connection. Until that task it was
one of two dialects behind a protocol, the other PowerShell. The detach is a
**transient systemd user unit**
(`systemd-run --user --unit=fleet-<run>`): owned by the machine rather than
the connection, stoppable by
name, started or refused synchronously. It needs the account to **linger**
(`sudo loginctl enable-linger <user>`), because a user manager stops with the
user's last session otherwise and the unit would die with the ssh that started
it; the launch script checks first and names that command. The toolchain
probe asks `python3` (what `scripts/make/shell.mk` calls) and reports it
under `python`, the name the toolchain contract requires.

## What a lease can and cannot tell you

Whether a run was **protected** is a question about whether its lease covered
the run. Whether a lease is held **now** is a question about how promptly
somebody came to collect. Conflating them refused a healthy run that had
finished three minutes inside its window, twenty minutes after it ended.

So the node reports *when* the build finished as well as what it exited with,
and `fleet-collect` compares that against the deadline recomputed from the
ledger row and the project's declared duration. A run that outlived its lease
is refused — during that window a second dispatch could have entered the same
environment, which is the corruption this package exists to prevent. A run
collected late is closed normally.

## Development

```bash
make lint     # guards, ruff, mypy --strict over src tests scripts
make test     # pytest -n auto, 100% statements and branches
make check    # both
```
