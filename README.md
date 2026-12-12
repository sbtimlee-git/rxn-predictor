# rxn-predictor

2-Stage Reaction Outcome Predictor: **Starting Materials + Reaction Conditions → Product Structure + Yield (%) ± Uncertainty**.

## Architecture

1. **Stage 1 — Forward Product Prediction (`BaseProductPredictor`)**
   - **General-Purpose Transformer (`ReactionT5ProductPredictor`)**: Pre-trained `ReactionT5v2-forward` (ORD & USPTO) supporting arbitrary organic reactions (cross-couplings, amide couplings, reductions, esterifications, etc.) with beam-search Top-K ranking, RDKit validity checks, and heavy-atom conservation filtering.
   - **Fast Rule Baseline (`TemplateProductPredictor`)**: Deterministic RDKit SMARTS templates for **Suzuki-Miyaura** and **Buchwald-Hartwig** cross-couplings.
2. **Stage 2 — Domain-Aware Yield & Uncertainty Prediction**
   - **HTE Specialist (`DRFPYieldPredictor`)**: 2048-bit `DRFP` + 5-Fold `XGBoost` ensemble (`R² = 0.94` Buchwald-Hartwig, `0.85` Suzuki-Miyaura) with ensemble `± std` uncertainty.
   - **General-Purpose Transformer (`ReactionT5YieldPredictor`)**: Pre-trained `ReactionT5v2-yield` (ORD) with MC Dropout uncertainty for arbitrary organic reactions and unseen scaffolds.
   - **Auto Routing (`stage2_mode="auto"`)**: Automatically routes HTE cross-couplings to `DRFP+XGBoost` and general organic reactions to `ReactionT5v2-yield`.
3. **Web UI & REST API (`FastAPI` + `RDKit SVG` + `ChemSketch`)**
   - Built-in **ChemSketch** 2D structure drawing modal, live RDKit 2D previews, Tanimoto Applicability Domain badge, batch **Ligand × Base × Solvent** condition screening, and **CSV/Excel lab feedback import + Active Learning retraining**.

## Ubuntu Quickstart (Recommended)

```bash
# 1. System packages (Ubuntu 22.04 / 24.04, first time only)
sudo apt-get update && sudo apt-get install -y git python3-venv libxrender1 libxext6

# 2. Clone and launch (auto-creates .venv, installs dependencies, starts Web UI)
git clone https://github.com/sbtimlee-git/rxn-predictor.git
cd rxn-predictor
./run_ubuntu.sh
```

Open your browser at `http://localhost:8000` (or `http://<ubuntu-ip>:8000` on your local network).

### Docker on Ubuntu

```bash
docker build -t rxn-predictor .
docker run -p 8000:8000 rxn-predictor
```

## Benchmark Results (Public HTE Datasets)

| Dataset | Split | Train / Test | Test R² | MAE | RMSE |
|---|---|---:|---:|---:|---:|
| **Buchwald-Hartwig** (Ahneman et al., 3,955) | Random | 3,164 / 791 | **0.9403** | **4.71%** | 6.62% |
| | Out-of-Condition (Ligand) | 2,969 / 986 | 0.5244 | 14.34% | 19.40% |
| **Suzuki-Miyaura** (Perera et al., 5,760) | Random | 4,608 / 1,152 | **0.8515** | **7.62%** | 10.78% |
| | Out-of-Condition (Ligand) | 4,800 / 960 | **0.6266** | 10.88% | 15.34% |
| **Combined Starter** (9,715) | Random | 7,772 / 1,943 | **0.8705** | **7.12%** | 10.11% |

