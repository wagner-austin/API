# Architecture

## System Overview

The API platform is a Python monorepo using FastAPI for HTTP services, RQ (Redis Queue) for background job processing, and Redis for both job queuing and pub/sub messaging.

```
              +-----------+               +-----------+
              |  Redis    |<------------->|  Services |
              | (pub/sub) |               | (FastAPI) |
              +-----+-----+               +-----------+
                    |
              +-----v-----+
              | RQ Workers|
              +-----------+
```

Two services remain, Model-Trainer and covenant-radar-api. The packages
archived on 2026-11-01 live on at the tag `archive/api-packages-2026-11-01`,
and API's second wave, archived on 2026-12-04 (MCPs board task e990a28b), at
the tag `archive/2026-12-02-api-second-wave`.

---

## Directory Structure

```
API/
├── libs/                          # Shared libraries
│   ├── cleargbm/                  # Pure-Python gradient boosting (ClearGBM)
│   ├── cleargbm_rs/               # Rust core for ClearGBM (PyO3 bindings)
│   ├── covenant_domain/           # Loan covenant domain models & rule engine
│   ├── covenant_ml/               # Pluggable ML framework for covenants & climate
│   ├── covenant_nn/               # PyTorch neural network backends (MLP, LSTM)
│   ├── covenant_persistence/      # PostgreSQL repositories for covenant data
│   ├── monorepo_guards/           # Guard rules for monorepo integrity
│   ├── platform_core/             # Typed event schemas & platform utilities
│   ├── platform_ml/               # ML artifact handling (manifests, storage)
│   └── platform_workers/          # Workers tooling (Redis helpers, RQ harness)
├── services/                      # API microservices
│   ├── covenant-radar-api/        # Loan covenant monitoring & ML prediction
│   └── Model-Trainer/             # LLM training & tokenizer service
├── clients/                       # Client applications (every one archived)
├── tools/                         # The fleet, maketools, hpc3 and the repo tools
└── docs/                          # Monorepo documentation
```

---

## Shared Infrastructure

All services connect to shared infrastructure started via `make infra`:

| Component | Container Name | Port | Purpose |
|-----------|---------------|------|---------|
| Redis 7 | platform-redis | 6379 | Job queue, pub/sub, status tracking |
| PostgreSQL 16 | platform-postgres | 5432 | Covenant-radar persistence |
| Traefik 3 | traefik | 80, 8080 | API gateway + dashboard |
| Network | platform-network | - | Docker bridge for inter-service communication |

---

## Shared Libraries (libs/)

Libraries provide reusable functionality across services. Each is installed as a path dependency in service `pyproject.toml` files:

```toml
[tool.poetry.dependencies]
platform-core = { path = "../../libs/platform_core", develop = true }
```

### platform_core

**Purpose:** Core platform utilities shared by all services.

**Key Components:**
| Module | Description |
|--------|-------------|
| `job_events.py` | Typed job event schemas (progress, completion, failure) |
| `errors.py`, `error_codes*.py` | Typed error codes and HTTP status mappers |
| `logging.py` | JSON formatter, structured logging fields |
| `config/` | Environment-based configuration management |
| `http/` | HTTP client utilities and retry logic |
| `validators/` | Common validation functions |

**Used by:** All services

---

### platform_ml

**Purpose:** ML artifact handling, model manifests, and experiment tracking.

**Key Components:**
| Module | Description |
|--------|-------------|
| `tarball.py` | Pack and unpack model artifact tarballs |
| `manifest.py` | `ModelManifestV2` schema with versioning |
| `wandb_publisher.py` | Weights & Biases integration for experiment tracking |
| `wandb_types.py` | W&B-specific type definitions |

**Artifact Structure:**
```
model-artifact.tar.xz
├── manifest.json      # Metadata, hyperparameters, metrics
├── model.pt          # PyTorch weights
├── config.json       # Model configuration
└── vocab.json        # Tokenizer vocabulary (if applicable)
```

**Used by:** Model-Trainer

---

### platform_workers

**Purpose:** Redis and RQ job infrastructure.

**Key Components:**
|     Module       | Description |
|------------------|-------------|
| `redis.py`       | Typed Redis client protocols |
| `job_context.py` | Job execution context with cancellation support |
| `job_store.py`   | Generic job status storage in Redis |
| `rq_harness.py`  | RQ worker wrapper with heartbeats |
| `testing.py`     | Test utilities (fakeredis fixtures) |

**Job Lifecycle:**
1. **Enqueue** - Service creates job payload, pushes to Redis queue
2. **Execute** - RQ worker picks up job, runs handler with context
3. **Heartbeat** - Worker periodically updates job status in Redis
4. **Complete** - Worker marks job done, publishes completion event

**Used by:** Model-Trainer, covenant-radar-api

---

### monorepo_guards

**Purpose:** Static analysis rules for code quality enforcement.

**Key Components:**
| Module | Description |
|--------|-------------|
| `rules/` | Guard rules (no `Any`, no `cast`, etc.) |
| `checker.py` | AST-based rule enforcement |

**Used by:** CI/CD pipelines

---

### covenant_domain

**Purpose:** Loan covenant domain models, formula parser, and rule engine.

**Key Components:**
| Module | Description |
|--------|-------------|
| `models.py` | TypedDict models for deals, covenants, measurements |
| `parser.py` | Formula parser for covenant expressions |
| `engine.py` | Rule evaluation engine |

**Used by:** covenant-radar-api

---

### covenant_ml

**Purpose:** Pluggable ML framework for covenant breach prediction and climate trend analysis.

**Key Components:**
| Module | Description |
|--------|-------------|
| `backends/` | Pluggable model backends (XGBoost, LightGBM, Random Forest, LogReg, ClearGBM) |
| `backends/regressor_registry.py` | Regression backend registry (LightGBM, XGBoost regressors) |
| `optimizer/` | Optuna-based hyperparameter optimization with TPE, grid, and random search |
| `ensemble/` | Weighted ensemble and regression ensemble optimization |
| `validation/` | Cross-validation runners, splitters, strategies (stratified k-fold, time series, etc.) |
| `calibration/` | Probability calibration with Platt scaling |
| `preprocessing/` | Feature preprocessing pipelines |
| `features.py` | Feature engineering for tabular data |
| `metrics.py` | Classification and regression metrics |
| `trainer.py` | Unified training orchestrator |
| `predictor.py` | Prediction interface |
| `datasets/` | Dataset loaders (CSV, Parquet, ARFF, time series, NetCDF temporal) |
| `datasets/loaders/_netcdf_temporal.py` | McKinnon PNAS 2024 temporal feature extraction (steps 1-3) |
| `datasets/loaders/_netcdf_trend_testing.py` | McKinnon rank-trend hypothesis testing (steps 4-7) |
| `datasets/types.py` | Temporal types, rank-trend types, heat metric constants |
| `explainers/` | Model explainability (permutation importance, ClearGBM SHAP) |

**Stats:** 1924 tests, 100% statement + branch coverage

**Used by:** covenant-radar-api

---

### covenant_nn

**Purpose:** PyTorch neural network backends for covenant breach prediction and regression, extracted from covenant_ml to isolate CUDA/torch dependencies.

**Key Components:**
| Module | Description |
|--------|-------------|
| `backends/mlp/backend.py` | MLP classifier (binary classification, early stopping on AUC) |
| `backends/mlp/regressor.py` | MLP regressor (continuous prediction, early stopping on RMSE) |
| `backends/lstm/backend.py` | LSTM classifier (temporal sequence classification) |
| `backends/lstm/regressor.py` | LSTM regressor (temporal sequence regression) |
| `backends/lstm/sequences.py` | Sequence building (sliding windows, entity grouping) |
| `objectives/` | Optuna objectives for all 4 backends |

**Features:**
- CUDA support with mixed precision (fp16/bf16)
- Early stopping on validation metrics (AUC for classifiers, RMSE for regressors)
- Class weighting for imbalanced classification
- Model serialization (.pt weights + .json metadata)
- Bidirectional LSTM support

**Dependencies:** `covenant_ml` (protocols, types, metrics), `platform_ml` (device selection), `torch` ^2.5

**Used by:** covenant-radar-api

---

### covenant_persistence

**Purpose:** PostgreSQL repositories for covenant data.

**Key Components:**
| Module | Description |
|--------|-------------|
| `repositories/` | Deal, covenant, measurement repositories |
| `connection.py` | Database connection management |

**Used by:** covenant-radar-api

---

### cleargbm

**Purpose:** Pure-Python gradient boosting implementation with strict typing.

**Key Components:**
| Module | Description |
|--------|-------------|
| `histogram.py` | Histogram-based split finding |
| `tree.py` | Decision tree construction |
| `losses.py` | Loss functions (binary logistic, sigmoid) |
| `_test_hooks.py` | Protocol-based dependency injection for testing |

**Stats:** 486 tests, 100% coverage

**Used by:** covenant_ml (as a backend)

---

### cleargbm_rs

**Purpose:** High-performance Rust core for ClearGBM via PyO3 bindings.

**Key Components:**
| Module | Description |
|--------|-------------|
| `src/histogram/` | O(n) histogram building with NaN handling |
| `src/split/` | Split finding with monotonicity constraints |
| `src/tree/` | Tree construction with histogram subtraction trick |
| `src/predict/` | Ensemble prediction with sigmoid |
| `src/pyo3_module/` | PyO3 bindings (PyCFunction::new_closure pattern) |

**Stats:** 1122 tests (Rust), 100% segment coverage. All clippy lints at `forbid`.

**Used by:** cleargbm (Python integration pending)

---

## Dependency Graph

```
                    ┌─────────────────┐
                    │  platform_core  │
                    └────────┬────────┘
                             │
               ┌─────────────┴─────────────┐
               │                           │
               v                           v
      ┌────────────────┐          ┌────────────────┐
      │platform_workers│          │  platform_ml   │
      └───────┬────────┘          └───────┬────────┘
              │                           │
              └─────────────┬─────────────┘
                            v
                 ┌──────────────────────┐
                 │ Model-Trainer,       │
                 │ covenant-radar-api   │
                 └──────────────────────┘
```

**Service → Library Dependencies:**

| Service | core | workers | ml |
|---------|:----:|:-------:|:--:|
| Model-Trainer | ✓ | ✓ | ✓ |
| covenant-radar-api | ✓ | ✓ | ✓ |

Every service additionally depends on `monorepo_guards` (not a column above)
for lint-rule enforcement.

---

## Service Architecture Pattern

Each service follows a consistent structure:

```
service-name/
├── src/service_name/
│   ├── __init__.py
│   ├── main.py              # FastAPI app entry point
│   ├── api/
│   │   ├── routes/          # HTTP endpoint handlers
│   │   ├── schemas/         # Request/response Pydantic models
│   │   └── validators/      # Request validation
│   ├── core/
│   │   ├── config/          # Settings and environment
│   │   ├── contracts/       # Protocol interfaces
│   │   └── services/        # Business logic implementations
│   └── worker/              # RQ job handlers (if applicable)
├── tests/
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── Makefile
```

### Standard Endpoints

All services expose:
- `GET /healthz` - Liveness probe (is the process running?)
- `GET /readyz` - Readiness probe (is the service ready to handle requests?)

### Configuration

Services use environment variables for configuration:
- `.env` files (local development, git-ignored)
- `.env.example` files (documented examples, committed)
- Docker Compose environment sections

---

## Services In-Depth

### Model-Trainer

**Purpose:** Production-grade LLM training and tokenizer service.

**Architecture:**
```
src/model_trainer/
├── api/                          # FastAPI routes & schemas
│   ├── routes/
│   │   ├── health.py             # /healthz, /readyz
│   │   ├── runs.py               # Training/eval endpoints
│   │   └── tokenizers.py         # Tokenizer endpoints
│   └── schemas/                  # Pydantic request/response models
├── core/
│   ├── contracts/                # Protocol-based interfaces
│   │   ├── model.py              # ModelBackend, PreparedLMModel
│   │   ├── tokenizer.py          # TokenizerBackend, TokenizerHandle
│   │   └── queue.py              # Job payloads
│   └── services/
│       ├── model/
│       │   ├── backend_factory.py
│       │   └── backends/
│       │       ├── gpt2/         # GPT-2 implementation
│       │       └── char_lstm/    # Char-LSTM implementation
│       ├── tokenizer/
│       │   ├── bpe_backend.py
│       │   └── spm_backend.py
│       └── training/
│           └── base_trainer.py   # Unified training loop
├── orchestrators/                # High-level coordination
│   ├── training_orchestrator.py
│   └── inference_orchestrator.py
└── worker/                       # RQ job handlers
    ├── train_job.py
    ├── eval_job.py
    └── generate_job.py
```

**Model Backends:**
| Backend | Sizes | Capabilities |
|---------|-------|--------------|
| GPT-2 | tiny, small, medium, large | train, evaluate, score, generate |
| Char-LSTM | small | train, evaluate, score, generate |

**Tokenizer Backends:**
| Backend | Description |
|---------|-------------|
| BPE | Hugging Face Tokenizers library |
| SentencePiece | Optional, requires binaries |

**Key Design Patterns:**
- **Protocol-based contracts** - All backends implement `ModelBackend` protocol
- **Backend factory pattern** - `create_backend()` takes function dictionaries
- **Unified training loop** - `BaseTrainer` handles gradient descent, checkpointing, early stopping
- **Service container** - Explicit dependency injection via `ServiceContainer`

**Dependencies:**
- `torch` ^2.5 (CUDA 12.4)
- `transformers` ^4.45
- `tokenizers` ^0.20
- `platform-core`, `platform-workers`, `platform-ml`

---

### covenant-radar-api

**Purpose:** Loan covenant monitoring and breach prediction with pluggable ML backends.

**Architecture:**
```
src/covenant_radar_api/
├── api/                          # FastAPI routes
│   ├── routes/
│   │   ├── health.py             # /healthz, /readyz
│   │   ├── deals.py              # CRUD for loan deals
│   │   ├── covenants.py          # CRUD for covenant rules
│   │   ├── measurements.py       # Financial metric ingestion
│   │   ├── evaluate.py           # Deterministic evaluation
│   │   └── ml.py                 # Prediction, training, optimization, explanation
│   ├── decode.py                 # JSON request decoders
│   └── error_handlers.py         # Decode failures -> 400 responses
├── core/
│   ├── config.py                 # Settings re-export
│   ├── container.py              # ServiceContainer for DI
│   ├── model_paths.py            # Model path resolution under the models root
│   └── _test_hooks.py            # Container hooks for testing
├── worker/
│   ├── train_job.py              # Internal-data training job
│   ├── train_external_job.py     # External-dataset training job
│   ├── evaluate_job.py           # Deterministic evaluation job
│   ├── explain_job.py            # Explanation job
│   ├── optimize_job.py           # Hyperparameter optimization, all backends
│   ├── optimize_regression_job.py # Regression hyperparameter optimization
│   ├── _model_loaders.py         # Model deserialization per backend
│   ├── _explain_loaders.py       # Explainer construction per backend
│   ├── _optimize_common.py       # Shared optimization utilities
│   └── _test_hooks.py            # Worker DI hooks (registry, loaders, datasets)
├── worker_entry.py               # RQ worker entry point
├── streaming_worker_entry.py     # Kafka streaming worker entry point
└── _test_hooks.py                # Worker runner hooks
```

**Domain Libraries:**
| Library | Purpose |
|---------|---------|
| `covenant_domain` | TypedDict models, formula parser, rule engine |
| `covenant_ml` | Tree-based ML (XGBoost, LightGBM, Random Forest, LogReg, ClearGBM) |
| `covenant_nn` | Neural network ML (MLP, LSTM classifiers and regressors) |
| `covenant_persistence` | PostgreSQL repositories |

**Features:**
- CRUD operations for deals and covenants
- Deterministic covenant rule evaluation
- Pluggable ML backends: XGBoost, LightGBM, ClearGBM, LogReg, Random Forest (tree-based via covenant_ml); MLP, LSTM (neural via covenant_nn)
- Optuna hyperparameter optimization with Bayesian TPE
- Model explainability (permutation importance, SHAP, gradient, integrated gradients)
- External dataset training (Taiwan, US, Polish bankruptcy datasets)
- Temporal feature extraction (McKinnon PNAS 2024) and rank-trend hypothesis testing
- Background training and optimization jobs via RQ

**Dependencies:**
- `xgboost` ^3.1, `lightgbm`, `scikit-learn`
- `numpy` ^2.3
- `psycopg` ^3.3
- `platform-core`, `platform-workers`, `platform-ml`
- `covenant_ml`, `covenant_nn` (neural backends, optional torch dependency)

---

## ML Capabilities Summary

| Service | ML Type | Framework | Model Architecture |
|---------|---------|-----------|-------------------|
| Model-Trainer | Sequence modeling | PyTorch | GPT-2, Char-LSTM |
| covenant-radar-api | Tabular classification | XGBoost, LightGBM, ClearGBM, LogReg, Random Forest | Tree-based + linear (covenant_ml) |
| covenant-radar-api | Neural classification/regression | PyTorch | MLP, LSTM (covenant_nn) |
| covenant-radar-api | Tabular regression | XGBoost, LightGBM | Tree-based regressors (covenant_ml) |

**Model-Trainer is NOT suitable for:**
- Tree-based models (XGBoost, LightGBM, Random Forest)
- Tabular data classification/regression
- Non-sequence ML tasks

**Reasoning:** Model-Trainer's contracts assume `torch.nn.Module` models with tokenization pipelines. The training loop is designed for gradient descent, not boosting iterations.

**covenant-radar-api** handles tabular ML:
- 7 classifier backends + 4 regressor backends via pluggable registry
- Standalone service with dedicated `covenant_ml` + `covenant_nn` libraries
- Uses `platform_workers` for background training and optimization jobs

---

## Job Processing

Long-running tasks use RQ workers:

1. **Client** submits job via HTTP POST
2. **FastAPI** enqueues job to Redis
3. **RQ Worker** picks up and processes job
4. **Worker** publishes progress/completion to Redis pub/sub
5. **Subscribers** receive events

### Job Event Flow

```
Client → POST /jobs/train → Redis Queue → RQ Worker
                                              ↓
                                         Processing
                                              ↓
Subscriber ← Redis Pub/Sub ← Job Events (progress, complete, error)
```

### Job Types (Model-Trainer)

| Job Type | Description | Output |
|----------|-------------|--------|
| train | Train model on corpus | Model artifact tarball |
| evaluate | Compute loss/perplexity | Metrics JSON |
| generate | Generate text | Generated text |
| score | Token-level scoring | Surprisal values |
| tokenizer_train | Train BPE/SPM tokenizer | Tokenizer files |

---

## Docker Networking

Services communicate over `platform-network`:

- **Internal**: Services reference each other by container name (e.g., `http://model-trainer-api:8005`)
- **External**: Host machine accesses via localhost ports

### Port Assignments

| Service | Port | GPU Required |
|---------|------|:------------:|
| Model-Trainer | 8005 | ✓ |
| covenant-radar-api | 8007 | |

The root `docker-compose.yml` header records which archived service held each
other port.

---

## GPU Support

Model-Trainer uses NVIDIA GPU acceleration:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```

**Requirements:**
- NVIDIA GPU with CUDA support
- NVIDIA Container Toolkit installed
- Docker configured for GPU access

---

## Type Safety Standards

The monorepo enforces extremely strict typing across all services - stricter than mypy's default `strict` mode.

**MyPy Configuration:**
```toml
[tool.mypy]
python_version = "3.11"
strict = true
warn_unused_ignores = true
warn_redundant_casts = true
warn_unused_configs = true
disallow_subclassing_any = true
disallow_any_generics = true
no_implicit_optional = true
check_untyped_defs = true
no_implicit_reexport = true
show_error_codes = true
explicit_package_bases = true

# Maximum Any restrictions (beyond strict mode)
disallow_any_unimported = true
disallow_any_expr = true
disallow_any_decorated = true
disallow_any_explicit = true
```

**Ruff Banned APIs:**
```toml
[tool.ruff.lint.flake8-tidy-imports.banned-api]
"typing.Any" = { msg = "Do not use typing.Any; prefer precise types or Protocols/TypedDicts." }
"typing.cast" = { msg = "Do not use typing.cast; prefer adapters or precise types." }

[tool.ruff.lint.flake8-annotations]
allow-star-arg-any = false
```

**What This Means:**
- `disallow_any_expr` - Cannot use expressions that evaluate to `Any`
- `disallow_any_explicit` - Cannot write `Any` in annotations
- `disallow_any_decorated` - Decorators cannot produce `Any`
- `disallow_any_unimported` - Cannot use types from untyped modules
- `no_implicit_reexport` - Must explicitly re-export in `__init__.py`
- Ruff bans importing `Any` or `cast` at the lint level

**Enforced by:** MyPy strict + Ruff banned APIs + 100% coverage requirement

---

## Testing Standards

All services require:
- 100% statement coverage
- 100% branch coverage
- Pytest with xdist parallel execution

```bash
make check  # Runs mypy + ruff + pytest --cov --cov-branch
```

---

## Adding a New Service

1. Create service directory under `services/`
2. Initialize with standard structure (see Service Architecture Pattern)
3. Add `pyproject.toml` with platform library dependencies
4. Create `Makefile` with standard targets (`check`, `test`, `lint`)
5. Create `Dockerfile` and `docker-compose.yml`
6. Add port assignment to this document
7. Update `docs/services.md` with service documentation

**For ML Services:**
- If sequence/language modeling → extend Model-Trainer backends
- If tabular/tree-based ML → create standalone service using `platform_workers` + `platform_ml` (follow covenant-radar-api)
