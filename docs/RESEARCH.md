# Research index

**Every body of work on this machine that produces numbers someone compares.**
This is the registration directory. Read the linked wiki pages for methods,
results, limitations and corrections; use package READMEs for commands.

Start with the [API wiki](../wiki/index.md) or the
[HPC3 wiki](../tools/hpc3/wiki/index.md).

Workspace documents (`tools/hpc3/runs/hpc3*.json`) own project resources and
images. `hpc3-research-index --check` verifies the generated table and counts
tracked artifacts against the reviewed markers below. A marker records a
review of that many files, not a successful experiment or a live job count.
The `research-registration` guard requires qualified CLI names for entry points
that produce `RunRecord`s. Registration does not establish statistical power.

Historical investigation notes are retained at
[API 4a145beef](https://github.com/wagner-austin/API/blob/4a145beef16d445e9f786da8ebcce9e3d2f5c2c8/docs/RESEARCH.md).
Each project links its exact range. These are dated evidence, including
retractions and missing artifacts, rather than a second maintained index.
The focused wiki records own subsequent corrections. The snapshot is also
available offline with `git show 4a145beef:docs/RESEARCH.md`.

## Registered with the hpc3 CLI

Submit through `hpc3-submit`, `hpc3-sweep` or `hpc3-chain`. The machine-local,
untracked `tools/hpc3/runs/ledger.jsonl` records submissions; query the live
controller for job state. The table below describes registered defaults,
not available capacity, installed commands or a completed run.

<!-- generated: hpc3-projects. Do not edit by hand. -->

Rendered from `tools/hpc3/runs/hpc3*.json`. Regenerate with `hpc3-research-index --write`.

| project | partition | gpu | cpus | mem GiB | minutes | image | deterministic | resumes |
|---|---|---|---|---|---|---|---|---|
| `coax-drone` | free | cpu | 1 | 2 | 60 | `9d86f33feee1` | yes | no |
| `turkic-lstm` | free-gpu | `A100` x1 | 4 | 16 | 150 | `6e034383e300` | no | yes |

<!-- /generated: hpc3-projects -->

### `turkic-lstm` — character-level LSTM for Turkic languages

Code: separate `~/PROJECTS/LSTM` repository, not present in this checkout.
Runs: `char_lstm` training and evaluation, including `zero_shot_eval`.

- [Personal wiki methodology](https://github.com/wagner-austin/wiki/blob/main/pages/cross-entropy-as-mi-proxy-lstm-methodology.md)
- [Single-card reproducibility](https://github.com/wagner-austin/wiki/blob/main/pages/seeded-lstm-training-reproduces-bitwise-on-one-card.md)
- [Historical corpus versions, missing sidecars and listener bootstrap](https://github.com/wagner-austin/API/blob/4a145beef16d445e9f786da8ebcce9e3d2f5c2c8/docs/RESEARCH.md#L1763-L2002)

Results already on disk have no sidecar where none was emitted; later code
cannot reconstruct one honestly. Corpus/transcription versions define distinct
experiments. Single-card bit identity does not imply cross-card identity.

### `coax-drone` — the lift aircraft's sizing and mission models under input uncertainty

<!-- reviewed: tools/hpc3/runs/coax-drone-uncertainty-[0-9a-f]*.json = 10 -->
<!-- reviewed: tools/hpc3/runs/coax-drone-challenge-uncertainty-*.json = 8 -->

Code: [coax-drone calc/budget](https://github.com/wagner-austin/coax-drone/blob/main/calc/budget/README.md),
a separate repository. Runs: `coax-uncertainty shard` (`calc.budget.uncertainty_cli`),
one job-array member per shard of the sweep's cases, then `coax-uncertainty combine`.

- [Project wiki](https://github.com/wagner-austin/coax-drone/blob/main/wiki/index.md)
- [Committed sweep results](https://github.com/wagner-austin/coax-drone/blob/main/exports/uncertainty/README.md)

Each shard names the sha256 identity of the three study documents it read,
and the sweep verifies every capture those documents pin before computing, so
two results of different inputs cannot be combined. The image carries the
coax-drone wheel at the spec's commit and an mcp-shared-py wheel built from
MCPs 55e38727; the spec has one commit field, so the second is recorded here.
The payload is one staged, certified `git archive`. The first two sweeps'
held only the study documents and their captures, run by the image's wheel;
from `coax-drone-uncertainty-29d7ca5.json` on it also holds `calc/budget`,
which each member puts first on `PYTHONPATH` and refuses to run unless
`calc.budget` resolves inside it, so a sweep runs the commit its run document
names without a new image, and the run document records that commit's
`calc/budget` tree. Its mutation runs (`coax-drone-mutation-*.json`) unpack
the same kind of archive and mutate their own copy. It does not emit the
shared `RunRecord` yet (board task 33bdc088): coax-drone's pinned environment
cannot import `platform_core`, and its results are compared only with each
other.

The two markers above were read on 2026-12-08 (MCPs board task 067cc19d)
against this paragraph: all 18 run documents name `calc/budget`, and the
two that set no `PYTHONPATH` (`coax-drone-uncertainty-8fac9bb.json` and
`coax-drone-uncertainty-b942cc8.json`) are the first two sweeps it describes.

## Not registered anywhere

### `sirius` — declared as an example, never run

The example workspace was deliberately never registered. The metabolomics
workflow uses MFAssignR; the historical SIRIUS examples are not completed jobs.
[Scope decision](https://github.com/wagner-austin/API/blob/4a145beef16d445e9f786da8ebcce9e3d2f5c2c8/docs/RESEARCH.md#L2465-L2494).

### `rusted` and `tankpit` — archived with their game clients

The operator archived clients/RustedWarfareBot and clients/TankpitBot on
2026-12-02 (MCPs board task 6eca3783), and their hpc3 workspaces left with
them. Their code, client wikis, run records and the provenance notes this
index carried for them stay at the git tag `archive/2026-12-02-game-bots`:
[RustedWarfareBot](https://github.com/wagner-austin/API/tree/archive/2026-12-02-game-bots/clients/RustedWarfareBot),
[TankpitBot](https://github.com/wagner-austin/API/tree/archive/2026-12-02-game-bots/clients/TankpitBot)
and [their sections of this index](https://github.com/wagner-austin/API/blob/archive/2026-12-02-game-bots/docs/RESEARCH.md#rusted--rustedwarfarebot-system-identification-against-an-obfuscated-binary).
A result either produced is read against that tag; neither can be re-run
from this tree.

### `mi`, `mi-cu128`, `cartridge-qa`, `floor`, `cleargbm` and `code-style`: archived with API's ML research

The operator archived API's ML research on 2026-12-08 (MCPs board task
067cc19d): services/Model-Trainer, which `mi`, `mi-cu128`, `cartridge-qa`
and `floor` ran; libs/cleargbm, libs/covenant_ml and the WRDS study, which
`cleargbm` ran; and tools/code-style-eval, which `code-style` ran. Their hpc3
workspaces, image specs, run documents, results and artifacts left with them.
The code, the API wiki pages and the sections this index carried for them,
with their reviewed markers, stay at the git tag
`archive/2026-12-08-ml-research`:
[the packages](https://github.com/wagner-austin/API/tree/archive/2026-12-08-ml-research),
[the hpc3 run records](https://github.com/wagner-austin/API/tree/archive/2026-12-08-ml-research/tools/hpc3/runs)
and [their sections of this index](https://github.com/wagner-austin/API/blob/archive/2026-12-08-ml-research/docs/RESEARCH.md#mi--model-trainer-probes-and-benchmarks).
A result any of them produced is read against that tag; none can be re-run
from this tree.

## The shared record, and who uses it

`hpc3.cli.execution_inspect` produces a shared record from a completed durable
attempt's verified native execution evidence. It reports pending accounting
without claiming a completed measurement.

Use `RunRecord` from `platform_core.run_record` and `RunFingerprint` from
`platform_core.comparability` ([module table](../libs/platform_core/README.md)),
and each project's existing writer. The
[historical adoption corrections](https://github.com/wagner-austin/API/blob/4a145beef16d445e9f786da8ebcce9e3d2f5c2c8/docs/RESEARCH.md#L2495-L2562)
withdraw the false claim that LSTM and RustedWarfareBot could not adopt it.

## Adding a research project

1. Register the project in `tools/hpc3/runs/` through the existing HPC3 CLI.
2. Add its exact project heading and qualified producing commands here.
3. Emit the shared `RunRecord` and fingerprint through the existing writer.
4. Submit through the existing queue and retain the run's artifacts and identity.

Follow the [HPC3 command reference](../tools/hpc3/README.md),
[image build flow](../tools/hpc3/wiki/pages/image-build-flow.md) and
[submission rules](../tools/hpc3/wiki/pages/submission-rules.md).
Regenerate the table with `hpc3-research-index --write`; update reviewed
markers only after reading the changed evidence. Place research detail in its
existing wiki, link it here, and audit its citations. The
[earlier onboarding rationale](https://github.com/wagner-austin/API/blob/4a145beef16d445e9f786da8ebcce9e3d2f5c2c8/docs/RESEARCH.md#L2563-L2647)
remains available as a dated record.
