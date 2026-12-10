"""Active Learning retraining script merging public HTE data with logged lab feedback."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from rxn_predictor.feedback.store import FeedbackStore
from rxn_predictor.models.yield_pred.drfp_xgb import DRFPYieldPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain Stage 2 DRFP+XGBoost with lab feedback.")
    parser.add_argument("--feedback-weight", type=int, default=3, help="Upweighting factor for lab feedback rows.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    base_parquet = root / "data" / "processed" / "combined_starter.parquet"
    feedback_path = root / "data" / "feedback" / "experiments.jsonl"
    model_out = root / "artifacts" / "combined_starter_drfp_xgb.pkl"

    if not base_parquet.exists():
        raise FileNotFoundError(f"Base dataset not found: {base_parquet}")

    base_df = pd.read_parquet(base_parquet)[["reaction_smiles", "yield_pct"]]
    store = FeedbackStore(feedback_path)
    fb_records = store.list_all(limit=10000)

    if not fb_records:
        print("No lab feedback records found yet. Nothing to retrain.")
        return

    fb_df = pd.DataFrame(
        [
            {"reaction_smiles": r.reaction_smiles, "yield_pct": r.actual_yield_pct}
            for r in fb_records
        ]
    )
    if args.feedback_weight > 1:
        fb_df = pd.concat([fb_df] * args.feedback_weight, ignore_index=True)

    merged = pd.concat([base_df, fb_df], ignore_index=True)
    print(f"Retraining DRFP+XGBoost on {len(base_df):,} base + {len(fb_records):,} lab feedback (x{args.feedback_weight}) = {len(merged):,} rows...")

    model = DRFPYieldPredictor(n_estimators=300, max_depth=6, n_folds=5)
    X = model.encode(merged["reaction_smiles"], n_jobs=2)
    oof = model.fit_encoded(X, merged["yield_pct"])
    model.save(model_out)
    print(f"Updated model saved -> {model_out} (OOF R²={oof['oof_r2']:.4f}, MAE={oof['oof_mae']:.2f}%)")


if __name__ == "__main__":
    main()
