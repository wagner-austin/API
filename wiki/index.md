# API Platform Wiki

**Read this first.** 3 topic hubs, 12 content pages (counted 2026-12-08). Follow the hub link for your topic; each hub lists its pages with one-line descriptions. This wiki documents the *api monorepo* — its shared libs and the fleet and cluster tooling that live in it.

**Known coverage shape, stated so nobody mistakes silence for absence:** `services/` holds no service and `clients/` no client. The ML research (ClearGBM, covenant-radar, Model-Trainer, the code-style fine-tunes and the WRDS and CRSP markets study) was archived on 2026-12-08 with its 73 pages (the service port map among them) and the services hub, at the tag `archive/2026-12-08-ml-research`, where they can be read whole ([[api-package-use-inventory]]). Infrastructure reads thinner than it is: cluster submission — the largest single body of it — lives in the `hpc3` sibling wiki below, registered 2026-09-02.

## Research entry points

- [Research registration directory](../docs/RESEARCH.md): projects, producing commands and links to their detailed records.

## Hubs

[Clients](hubs/clients.md) -- no client remains: the game clients TankpitBot and RustedWarfareBot were archived on 2026-12-02, and NavProbe and OrderedKernels with API's second wave (1 page, cross-listed from infrastructure)
[Libs](hubs/libs.md) -- platform_core and monorepo_guards, the two libraries left (1 page, cross-listed from infrastructure)
[Infrastructure](hubs/infrastructure.md) -- docker-compose, Traefik, Redis/RQ, PostgreSQL, monorepo build + test + lint conventions, run-comparability env, runner listener isolation, runner job trees and the on-host runner audit, the battery refusal and the nixos-test tag, the egress refusal, the hub's tunnel route to loki, which API packages are used, stack image admission and drained node handover (12 pages; cluster submission is NOT here — `tools/hpc3` keeps its own wiki, see below)

## Sibling wikis in this repo

The sibling tree below maintains its own wiki rather than pages here.
It is registered and searchable by slug through `wiki_search_query`.

- **`hpc3`** — [`tools/hpc3/wiki/`](../tools/hpc3/wiki/index.md), 4 hubs and
  31 pages: the design record and incident narrative behind every rule the
  `hpc3` package enforces (partitions and billing, submission rules, images
  and staging identity, job arrays, node-local scratch, triage, ledger
  closures, budgets). Registered 2026-09-02. If your question is "how do I
  run this on the cluster, and what will it cost", start there, not here.

## How this works

**Three tiers:** this index (read every session) → hub pages (read when topic matches) → content pages (read when you need the facts). A content page can be linked from multiple hubs.

**Adding new content:** create the content page in `pages/`, add an inclusion link from the relevant hub(s), bump page counts here. If the topic needs a new hub, create it in `hubs/` and add one line above.

**The rules:** see `SCHEMA.md` — atomicity, frontmatter, citations, hub-link discipline. Per-service READMEs are the entry point for a single service; this wiki extends them with cross-service context.
