"""CLI script to train and benchmark the Stage 2 DRFP + XGBoost baseline across splits."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rxn_predictor.datasets.splitters import (
    condition_split,
    random_split,
    scaffold_split,
)
from rxn_predictor.models.yield_pred.drfp_xgb import DRFPYieldPredictor
from rxn_predictor.pipeline import ReactionOutcomePipeline
from rxn_predictor.schema import ReactionConditions


def load_or_encode_drfp(name: str, df: pd.DataFrame, cache_dir: Path) -> np.ndarray:
    cache_path = cache_dir / f"{name}_drfp2048.npy"
    if cache_path.exists():
        X = np.load(cache_path)
        if len(X) == len(df):
            print(f"  Loaded cached DRFP matrix {X.shape} from {cache_path.name}", flush=True)
            return X

    t0 = time.time()
    n_jobs = min(os.cpu_count() or 1, 8)
    print(f"  Encoding {len(df):,} reactions into DRFP (2048-bit, n_jobs={n_jobs})...", flush=True)
    encoder = DRFPYieldPredictor()
    X = encoder.encode(df["reaction_smiles"], n_jobs=n_jobs)
    np.save(cache_path, X)
    print(f"  Encoded & cached DRFP {X.shape} in {time.time() - t0:.1f}s", flush=True)
    return X


def evaluate_dataset(
    name: str,
    df: pd.DataFrame,
    X: np.ndarray,
    artifacts_dir: Path,
) -> dict:
    print(f"\n================ {name.upper()} ({len(df):,} reactions) ================", flush=True)
    df = df.reset_index(drop=True)
    df["_row_idx"] = np.arange(len(df))
    results: dict[str, dict] = {}

    splits = {
        "random": random_split(df, test_size=0.2, seed=42),
        "scaffold": scaffold_split(df, test_size=0.2, seed=42),
        "condition_ligand": condition_split(df, test_size=0.2, seed=42),
    }

    for split_name, (train_df, test_df) in splits.items():
        if len(train_df) == 0 or len(test_df) == 0:
            print(f"  [{split_name}] skipped (insufficient groups)", flush=True)
            continue

        tr_idx = train_df["_row_idx"].to_numpy()
        te_idx = test_df["_row_idx"].to_numpy()

        model = DRFPYieldPredictor(n_estimators=300, max_depth=6, n_folds=5)
        oof = model.fit_encoded(X[tr_idx], train_df["yield_pct"])
        test_metrics = model.evaluate_encoded(X[te_idx], test_df["yield_pct"])

        results[split_name] = {
            "train_size": len(train_df),
            "test_size": len(test_df),
            "oof_r2": round(oof["oof_r2"], 4),
            "test_r2": round(test_metrics.r2, 4),
            "test_mae": round(test_metrics.mae, 2),
            "test_rmse": round(test_metrics.rmse, 2),
        }
        print(
            f"  [{split_name:16s}] train={len(train_df):4d} test={len(test_df):4d} | "
            f"Test R²={test_metrics.r2:.4f}, MAE={test_metrics.mae:.2f}%, RMSE={test_metrics.rmse:.2f}%",
            flush=True,
        )

    # Train final model on full dataset for end-to-end pipeline usage
    final_model = DRFPYieldPredictor(n_estimators=300, max_depth=6, n_folds=5)
    oof_full = final_model.fit_encoded(X, df["yield_pct"])
    model_path = artifacts_dir / f"{name}_drfp_xgb.pkl"
    final_model.save(model_path)
    results["full_oof"] = {k: round(v, 4) for k, v in oof_full.items()}
    print(f"  Saved full ensemble model -> {model_path.name} (5-fold OOF R²={oof_full['oof_r2']:.4f})", flush=True)
    return results


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    proc_dir = root / "data" / "processed"
    artifacts_dir = root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    bh_df = pd.read_parquet(proc_dir / "buchwald_hartwig.parquet")
    suz_df = pd.read_parquet(proc_dir / "suzuki_miyaura.parquet")
    comb_df = pd.concat([bh_df, suz_df], ignore_index=True)

    X_bh = load_or_encode_drfp("buchwald_hartwig", bh_df, proc_dir)
    X_suz = load_or_encode_drfp("suzuki_miyaura", suz_df, proc_dir)
    X_comb = np.vstack([X_bh, X_suz])

    summary: dict[str, dict] = {
        "buchwald_hartwig": evaluate_dataset("buchwald_hartwig", bh_df, X_bh, artifacts_dir),
        "suzuki_miyaura": evaluate_dataset("suzuki_miyaura", suz_df, X_suz, artifacts_dir),
        "combined_starter": evaluate_dataset("combined_starter", comb_df, X_comb, artifacts_dir),
    }

    metrics_path = artifacts_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark summary -> {metrics_path}", flush=True)

    # End-to-end smoke test of the unified 2-stage pipeline
    print("\n================ END-TO-END 2-STAGE PIPELINE DEMO ================", flush=True)
    combined_model = DRFPYieldPredictor.load(artifacts_dir / "combined_starter_drfp_xgb.pkl")
    pipeline = ReactionOutcomePipeline(yield_predictor=combined_model)

    demo_cases = [
        (
            "Suzuki-Miyaura (6-bromoquinoline + phenylboronic acid)",
            ["Brc1ccc2ncccc2c1", "OB(O)c1ccccc1"],
            ReactionConditions(
                catalyst=["CC(=O)O[Pd]OC(C)=O"],
                ligand=["COc1cccc(OC)c1-c1ccccc1P(C1CCCCC1)C1CCCCC1"],  # SPhos
                base=["[K+].[K+].[K+].O=P([O-])([O-])[O-]"],
                solvent=["C1CCOC1"],
                temperature_c=100.0,
            ),
        ),
        (
            "Buchwald-Hartwig (4-bromotoluene + 4-methylaniline)",
            ["Cc1ccc(Br)cc1", "Cc1ccc(N)cc1"],
            ReactionConditions(
                catalyst=["CC(=O)O[Pd]OC(C)=O"],
                ligand=["CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1"],  # XPhos
                base=["CN(C)P(N(C)C)(N(C)C)=NP(N(C)C)(N(C)C)=NCC"],
                solvent=["CS(C)=O"],
                temperature_c=60.0,
            ),
        ),
    ]

    for title, reactants, cond in demo_cases:
        pred = pipeline.predict(reactants=reactants, conditions=cond, top_k=3)
        print(f"\nCase: {title}", flush=True)
        print(f"  Predicted Class: {pred.predicted_reaction_class}", flush=True)
        for idx, c in enumerate(pred.candidates, 1):
            print(
                f"  Top-{idx}: {c.smiles} | "
                f"P(prod)={c.product_probability:.2f} | "
                f"Yield={c.predicted_yield_pct:.1f}% ± {c.yield_uncertainty_std:.1f}% "
                f"(rule={c.matched_rule})",
                flush=True,
            )


if __name__ == "__main__":
    main()
