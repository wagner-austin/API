---
title: Service Port Map — every FastAPI service and its port
tags: [services, ports, infrastructure, routing]
related:
  - "[[monorepo-discipline]]"
source_paths:
  - README.md
  - docker-compose.yml
  - services/covenant-radar-api/docker-compose.yml
  - services/covenant-radar-api/Dockerfile
  - services/Model-Trainer/docker-compose.yml
  - services/Model-Trainer/Dockerfile
source_git_blobs:
  "README.md": e02f741bfe378ce1762db166e3e4f7e6f5f52d37
  "docker-compose.yml": 961c6c8b0df287648ea0a30cb64457ef7bc5e76b
  "services/covenant-radar-api/docker-compose.yml": f18715070a89c105837afcff1bcef89b6c315896
  "services/covenant-radar-api/Dockerfile": 1609785a17251ca8a306cd640c83a117aa099883
  "services/Model-Trainer/docker-compose.yml": 6ee0c6d02ea7208525dbdcacdf9546b57fca172a
  "services/Model-Trainer/Dockerfile": 88f748f5a0113fe5dfa4155b1d32d198e2437075
fact_checked: "2026-12-04"
confidence: high
hubs: [services]
---

# Service Port Map

Every FastAPI service in the api monorepo binds to a fixed port. Ports are assigned once in the README's Services table (or, for services that layer their own compose on top of the root, in that service's own `docker-compose.yml`) and are stable across dev / staging / prod. New services claim the next free port in the 80xx range.[^1]

## Assigned ports (2 services)

| Port | Service | Purpose |
|---|---|---|
| 8005 | `Model-Trainer` | Language model training (LoRA / QLoRA / Unsloth fine-tuning, GPT-2, Char-LSTM, CUDA) |
| 8007 | `covenant-radar-api` | Multi-domain risk prediction, Kafka streaming (XGBoost, LightGBM, ClearGBM, LogReg, RF, MLP, LSTM) |

8000, 8002, 8004, 8006 and 8011 belonged to turkic-api, qr-api, handwriting-ai, music-wrapped-api and Art-Trainer, which the operator had archived on 2026-11-01 with procart-api, which never had a port; 8001 belonged to data-bank-api, archived the same day once Model-Trainer and covenant-radar-api stopped storing through it. 8003, 8008, 8009 and 8010 belonged to transcript-api, grandma-api, github-stats-api and opportunity-radar-api, archived with API's second wave on 2026-12-04 at the tag `archive/2026-12-02-api-second-wave` (MCPs board task e990a28b); see [[api-package-use-inventory]].[^3]

## Port binding convention

The port lives in the hypercorn invocation rather than in the application config: covenant-radar-api's image starts with `exec hypercorn 'covenant_radar_api.api.main:create_app()' --bind [::]:${PORT:-8000}`.[^2] So:

- Local dev overrides port via `--bind` without touching config
- Docker maps container port → host port in `docker-compose.yml`
- No service reads its own port from env (`PORT` is only referenced by the launcher)

## Traefik and cross-service routing

Traefik (`traefik:v3`, the root compose's `gateway` service) fronts the fleet on entrypoint `:80` with `--providers.docker.exposedbydefault=false`, so a container joins the mesh only by opting in with labels.[^3] Each service exposes the standard health endpoints:[^4]

- `/healthz` — liveness (does the process respond?)
- `/readyz` — readiness (are dependencies — Redis, disk, downstream services — reachable?)

Routing is by **path prefix only**: both routers in the repo declare a `PathPrefix` rule and there is no `Host(...)` rule anywhere, so Traefik does not route by hostname.[^5] Each router pairs a `stripprefix` middleware with `loadbalancer.server.port`, which targets the *container* port (8000 for both services) — the 80xx numbers above are host-side mappings for local dev and `curl`, not inputs to Traefik's dispatch.[^6]

## Adding a new service

1. Claim the next port in the 80xx range (8012 and 8013 are both free; 8012 was doc-extract-api's until it was removed). The ports the 2026-11-01 archive and the second wave freed are free too.
2. Add the row to the README's Services table.
3. Add a `services/<name>/docker-compose.yml` overlay carrying the service block, its `ports: "<host>:<container>"` mapping, and its five Traefik labels. The root `docker-compose.yml` is infrastructure only — `redis`, `kafka`, `postgres`, and `gateway` — and declares no application service and no `expose:` key at all.[^3]
4. Wire `/healthz` + `/readyz` per the [[platform-workers-rq-pattern]] readyz helpers if the service depends on Redis.
5. Follow [[monorepo-discipline]] — strict mypy, 100% coverage, `monorepo_guards`.

## Why fixed ports

Each overlay hardcodes its own host-port mapping and the README table fixes the assignment,[^1][^6] so the same service answers on the same port in every environment. Runbooks, log queries, and troubleshooting scripts can hardcode the tuple `(service, port)` without a lookup, and when Traefik or the docker network is down `curl localhost:8005/healthz` still reaches the container directly.[^4]

[^1]: [`README.md`](../../README.md):27-28 — Services table with the port assignments verbatim (rows for 8005 and 8007).
[^2]: [`services/covenant-radar-api/Dockerfile`](../../services/covenant-radar-api/Dockerfile):83 — verbatim: `CMD ["sh", "-c", "exec hypercorn 'covenant_radar_api.api.main:create_app()' --bind [::]:${PORT:-8000}"]`. [`services/Model-Trainer/Dockerfile`](../../services/Model-Trainer/Dockerfile):110 starts the same way: `exec hypercorn 'model_trainer.api.main:create_app()' --bind [::]:${PORT:-8000}`. Verified 2026-12-04.
[^3]: [`docker-compose.yml`](../../docker-compose.yml):97-109 — the `gateway` service is `image: traefik:v3` with `--providers.docker.exposedbydefault=false` and `--entrypoints.web.address=:80`. The file's only top-level service keys are `redis`, `kafka`, `postgres`, `gateway`; a grep of the file returns zero `expose:` occurrences. Its port-map comment, lines 14-24, names the two ports above and the ten the two archives freed. Verified 2026-12-04.
[^4]: [`README.md`](../../README.md):105 — verbatim: "- Health endpoints (`/healthz`, `/readyz`)".
[^5]: [`services/covenant-radar-api/docker-compose.yml`](../../services/covenant-radar-api/docker-compose.yml):25 and [`services/Model-Trainer/docker-compose.yml`](../../services/Model-Trainer/docker-compose.yml):43 — each a single `traefik.http.routers.<name>.rule=PathPrefix(...)` label. Repo-wide sweep across every `*.yml` and `*.yaml` **re-run 2026-12-04, after the second wave: 2 `PathPrefix` rules, 0 `Host(` rules** — `/covenant` and `/trainer`. The 2026-11-01 sweep found six, the other four being `/github-stats`, `/grandma`, `/opportunity` and `/transcript`, and the 2026-08-05 sweep twelve. Corrects this page's pre-2026-07-31 claim that Traefik routed "by hostname / path prefix".
[^6]: [`services/covenant-radar-api/docker-compose.yml`](../../services/covenant-radar-api/docker-compose.yml):21-29 — `ports: - "8007:8000"` followed by the labels `traefik.enable=true`, `routers.covenant.rule=PathPrefix(\`/covenant\`)`, `routers.covenant.middlewares=covenant-strip`, `middlewares.covenant-strip.stripprefix.prefixes=/covenant`, `services.covenant.loadbalancer.server.port=8000` and `traefik.docker.network=platform-network`. [`services/Model-Trainer/docker-compose.yml`](../../services/Model-Trainer/docker-compose.yml) maps `"8005:8000"` (line 40) and points its load balancer at 8000 (line 46). No service calls another.
