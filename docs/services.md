# Services

## Overview

| Service | Port | Description | GPU |
|---------|------|-------------|-----|
| Model-Trainer | 8005 | Language model training with LoRA/QLoRA/Unsloth, GPT-2, Char-LSTM | Yes |
| covenant-radar-api | 8007 | Loan covenant monitoring | No |

Every other service this page described has been archived: data-bank-api,
Art-Trainer, handwriting-ai, turkic-api, qr-api, music-wrapped-api and
procart-api on 2026-11-01 (tag `archive/api-packages-2026-11-01`), and the
transcript, speech translation, GitHub stats and opportunity discovery
services on 2026-12-04 (tag `archive/2026-12-02-api-second-wave`, MCPs board
task e990a28b). Each tag holds the service with its README.

---

## Model-Trainer

GPT-2 and Char-LSTM model training with CUDA GPU support.

**Features:**
- Fine-tune GPT-2 on custom text corpora
- Train character-level LSTM models
- Background job processing via RQ
- Progress streaming via Redis pub/sub
- Model artifact packaging with manifests

**Key Endpoints:**
```
POST /jobs/train     Start training job
GET  /jobs/{id}      Get job status
GET  /jobs/{id}/logs Stream training logs
POST /generate       Generate text from trained model
```

**Requirements:**
- NVIDIA GPU with CUDA 12.4+
- NVIDIA Container Toolkit

**Start:**
```bash
make up-trainer
```

**Docs:** [README](../services/Model-Trainer/README.md) | [API](../services/Model-Trainer/docs/api.md) | [Design](../services/Model-Trainer/DESIGN.md)

---


## covenant-radar-api

Loan covenant monitoring and breach prediction service with pluggable ML backends.

**Features:**
- CRUD operations for loan deals and covenant definitions
- Financial measurement ingestion
- Deterministic covenant rule evaluation
- Pluggable ML backends: XGBoost, LightGBM, Random Forest, Logistic Regression, ClearGBM (tree-based via covenant_ml); MLP, LSTM classifiers and regressors (neural via covenant_nn)
- Feature importance ranking for tree-based models (XGBoost, LightGBM, ClearGBM)
- Model explainability (permutation importance, ClearGBM SHAP)
- Temporal feature extraction (McKinnon PNAS 2024) and rank-trend hypothesis testing
- Optuna hyperparameter optimization with Bayesian TPE
- External dataset training (Taiwan, US, Polish bankruptcy datasets)
- Background training and optimization jobs via RQ

**Key Endpoints:**
```
POST /deals                  Create loan deal
GET  /deals                  List all deals
POST /covenants              Create covenant rule
POST /measurements           Add financial measurements
POST /evaluate               Evaluate covenants for period
POST /ml/predict             Predict breach probability
POST /ml/train               Train model on internal data (background job)
POST /ml/train-external      Train model on external datasets (background job)
POST /ml/optimize            Optimize hyperparameters with Optuna (background job)
POST /ml/explain             Run feature importance explanation (background job)
GET  /ml/jobs/{job_id}       Get training/optimization job status
GET  /ml/models/active       Get active model info
```

**Start:**
```bash
make up-covenant
```

**Docs:** [README](../services/covenant-radar-api/README.md) | [API](../services/covenant-radar-api/docs/api.md)

---


## Clients

No client remains in `clients/`; [clients/README.md](../clients/README.md)
records where each archived one lives on.
