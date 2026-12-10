"""Stage 2: Yield Prediction using DRFP (Differential Reaction Fingerprint) + XGBoost Ensemble."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Iterable

import numpy as np
from drfp import DrfpEncoder
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from xgboost import XGBRegressor


@dataclass
class EvaluationMetrics:
    r2: float
    mae: float
    rmse: float
    n_samples: int


def _encode_drfp_chunk(args: tuple[list[str], int, int]) -> list[np.ndarray]:
    chunk, n_bits, radius = args
    return DrfpEncoder.encode(
        chunk,
        n_folded_length=n_bits,
        min_radius=0,
        radius=radius,
        rings=True,
        show_progress_bar=False,
    )


class DRFPYieldPredictor:
    """K-fold XGBoost ensemble trained on DRFP reaction fingerprints.

    Produces both point yield predictions (mean across ensemble members) and
    epistemic uncertainty estimates (std across ensemble members).
    """

    def __init__(
        self,
        n_bits: int = 2048,
        radius: int = 3,
        n_estimators: int = 400,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        n_folds: int = 5,
        random_state: int = 42,
    ) -> None:
        self.n_bits = n_bits
        self.radius = radius
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_folds = n_folds
        self.random_state = random_state
        self.models: list[XGBRegressor] = []

    def encode(self, reaction_smiles: Iterable[str], n_jobs: int = 1) -> np.ndarray:
        """Encode Reaction SMILES strings into binary DRFP vectors."""
        rxn_list = list(reaction_smiles)
        if n_jobs > 1 and len(rxn_list) >= 400:
            from concurrent.futures import ProcessPoolExecutor

            chunk_size = max(100, (len(rxn_list) + n_jobs - 1) // n_jobs)
            chunks = [
                (rxn_list[i : i + chunk_size], self.n_bits, self.radius)
                for i in range(0, len(rxn_list), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                fps = [fp for chunk_fps in ex.map(_encode_drfp_chunk, chunks) for fp in chunk_fps]
        else:
            fps = DrfpEncoder.encode(
                rxn_list,
                n_folded_length=self.n_bits,
                min_radius=0,
                radius=self.radius,
                rings=True,
                show_progress_bar=False,
            )
        return np.asarray(fps, dtype=np.float32)

    def fit_encoded(self, X: np.ndarray, yields_pct: Iterable[float]) -> dict[str, float]:
        """Train K-fold XGBoost ensemble on pre-encoded DRFP matrix X."""
        y = np.asarray(list(yields_pct), dtype=np.float32)

        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        self.models = []
        oof_preds = np.zeros_like(y)

        for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X)):
            model = XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state + fold_idx,
                n_jobs=-1,
                tree_method="hist",
            )
            model.fit(
                X[tr_idx],
                y[tr_idx],
                eval_set=[(X[va_idx], y[va_idx])],
                verbose=False,
            )
            oof_preds[va_idx] = np.clip(model.predict(X[va_idx]), 0.0, 100.0)
            self.models.append(model)

        return {
            "oof_r2": float(r2_score(y, oof_preds)),
            "oof_mae": float(mean_absolute_error(y, oof_preds)),
            "oof_rmse": float(root_mean_squared_error(y, oof_preds)),
        }

    def fit(self, reaction_smiles: Iterable[str], yields_pct: Iterable[float]) -> dict[str, float]:
        """Train K-fold XGBoost ensemble and return out-of-fold validation metrics."""
        X = self.encode(reaction_smiles)
        return self.fit_encoded(X, yields_pct)

    def predict_encoded(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_yield_pct, std_uncertainty_pct) arrays from pre-encoded DRFP matrix X."""
        if not self.models:
            raise RuntimeError("Model has not been fitted or loaded yet.")
        preds = np.stack(
            [np.clip(m.predict(X), 0.0, 100.0) for m in self.models],
            axis=0,
        )
        return preds.mean(axis=0), preds.std(axis=0)

    def predict(self, reaction_smiles: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_yield_pct, std_uncertainty_pct) arrays."""
        X = self.encode(reaction_smiles)
        return self.predict_encoded(X)

    def evaluate_encoded(
        self,
        X: np.ndarray,
        yields_pct: Iterable[float],
    ) -> EvaluationMetrics:
        """Evaluate on pre-encoded held-out test set."""
        y_true = np.asarray(list(yields_pct), dtype=np.float32)
        y_pred, _ = self.predict_encoded(X)
        return EvaluationMetrics(
            r2=float(r2_score(y_true, y_pred)),
            mae=float(mean_absolute_error(y_true, y_pred)),
            rmse=float(root_mean_squared_error(y_true, y_pred)),
            n_samples=len(y_true),
        )

    def evaluate(
        self,
        reaction_smiles: Iterable[str],
        yields_pct: Iterable[float],
    ) -> EvaluationMetrics:
        """Evaluate on a held-out test set."""
        X = self.encode(reaction_smiles)
        return self.evaluate_encoded(X, yields_pct)

    def save(self, path: Path) -> None:
        """Persist trained ensemble to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> "DRFPYieldPredictor":
        """Load a trained ensemble from disk."""
        with path.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
