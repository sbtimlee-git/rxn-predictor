---
title: Reaction Outcome Predictor
emoji: ⚗️
colorFrom: blue
colorTo: teal
sdk: docker
app_port: 8000
pinned: false
---

# rxn-predictor

2-Stage Reaction Outcome Predictor: **Starting Materials + Reaction Conditions → Product Structure + Yield (%) ± Uncertainty**.

- **Live Web App (GitHub Pages)**: https://sbtimlee-git.github.io/rxn-predictor/
- **1-Click Live Backend Deploy (Render Docker)**: [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/sbtimlee-git/rxn-predictor)

## Architecture

1. **Stage 1 — Forward Product Prediction (`BaseProductPredictor`)**
   - **General-Purpose Transformer (`ReactionT5ProductPredictor`)**: Pre-trained [`sagawa/ReactionT5v2-forward`](https://huggingface.co/sagawa/ReactionT5v2-forward) (trained on ORD & USPTO) supporting arbitrary organic reactions (cross-couplings, amide couplings, reductions, esterifications, etc.) with beam-search Top-K ranking, RDKit validity checks, and heavy-atom conservation filtering.
   - **Fast Rule Baseline (`TemplateProductPredictor`)**: Deterministic RDKit SMARTS templates for **Suzuki-Miyaura** and **Buchwald-Hartwig** cross-couplings.
2. **Stage 2 — Domain-Aware Yield & Uncertainty Prediction**
   - **HTE Specialist (`DRFPYieldPredictor`)**: 2048-bit `DRFP` + 5-Fold `XGBoost` ensemble (`R² = 0.94` Buchwald-Hartwig, `0.85` Suzuki-Miyaura) with ensemble `± std` uncertainty.
   - **General-Purpose Transformer (`ReactionT5YieldPredictor`)**: Pre-trained [`sagawa/ReactionT5v2-yield`](https://huggingface.co/sagawa/ReactionT5v2-yield) (trained on ORD) with MC Dropout uncertainty for arbitrary organic reactions and unseen scaffolds.
   - **Auto Routing (`stage2_mode="auto"`)**: Automatically routes HTE cross-couplings to `DRFP+XGBoost` and general organic reactions to `ReactionT5v2-yield`.
3. **Web UI & REST API (`FastAPI` + `RDKit SVG`)**
   - Live 2D molecular structure previews, Top-K product cards, and batch **Ligand × Base × Solvent** condition screening.

## Benchmark Results (Public HTE Datasets)

| Dataset | Split | Train / Test | Test R² | MAE | RMSE |
|---|---|---:|---:|---:|---:|
| **Buchwald-Hartwig** (Ahneman et al., 3,955) | Random | 3,164 / 791 | **0.9403** | **4.71%** | 6.62% |
| | Out-of-Condition (Ligand) | 2,969 / 986 | 0.5244 | 14.34% | 19.40% |
| **Suzuki-Miyaura** (Perera et al., 5,760) | Random | 4,608 / 1,152 | **0.8515** | **7.62%** | 10.78% |
| | Out-of-Condition (Ligand) | 4,800 / 960 | **0.6266** | 10.88% | 15.34% |
| **Combined Starter** (9,715) | Random | 7,772 / 1,943 | **0.8705** | **7.12%** | 10.11% |

## Local & Docker Quickstart

```bash
# Run with Docker (pre-trained model included)
docker build -t rxn-predictor .
docker run -p 8000:8000 rxn-predictor
# Open http://localhost:8000
```

```bash
# Or run locally from source
python3 -m venv .venv
.venv/bin/pip install -e . fastapi uvicorn pytest
.venv/bin/python scripts/prepare_data.py
.venv/bin/python scripts/train_baseline.py
.venv/bin/uvicorn rxn_predictor.api.app:app --reload
```
