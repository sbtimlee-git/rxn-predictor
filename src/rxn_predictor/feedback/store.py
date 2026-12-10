"""Experimental feedback storage for Active Learning loop."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field

from rxn_predictor.chemistry.standardize import build_reaction_smiles, canonicalize_smiles
from rxn_predictor.schema import ReactionConditions


class ExperimentFeedback(BaseModel):
    feedback_id: str
    timestamp: str
    reaction_class: str = "general_organic"
    reactants: list[str]
    conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    product_smiles: str
    actual_yield_pct: float = Field(ge=0.0, le=100.0)
    predicted_yield_pct: Optional[float] = None
    abs_error: Optional[float] = None
    reaction_smiles: str
    notes: str = ""


class FeedbackStore:
    """Append-only JSONL store for laboratory experimental outcomes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(
        self,
        reactants: list[str],
        product_smiles: str,
        actual_yield_pct: float,
        conditions: Optional[ReactionConditions] = None,
        predicted_yield_pct: Optional[float] = None,
        reaction_class: str = "general_organic",
        notes: str = "",
    ) -> ExperimentFeedback:
        conditions = conditions or ReactionConditions()
        can_reactants = [c for r in reactants if (c := canonicalize_smiles(r))]
        can_product = canonicalize_smiles(product_smiles)
        if not can_reactants or not can_product:
            raise ValueError("유효한 출발물질 및 생성물 SMILES가 필요합니다.")

        reagents = conditions.all_reagent_smiles()
        rxn_smi = build_reaction_smiles(
            reactants=can_reactants,
            reagents=reagents,
            products=[can_product],
            canonicalize=True,
        )
        now = datetime.now(timezone.utc)
        abs_err = (
            round(abs(actual_yield_pct - predicted_yield_pct), 2)
            if predicted_yield_pct is not None
            else None
        )
        record = ExperimentFeedback(
            feedback_id=f"exp_{now.strftime('%Y%m%d_%H%M%S_%f')[:19]}",
            timestamp=now.isoformat(),
            reaction_class=reaction_class,
            reactants=can_reactants,
            conditions=conditions,
            product_smiles=can_product,
            actual_yield_pct=round(float(actual_yield_pct), 2),
            predicted_yield_pct=round(float(predicted_yield_pct), 2)
            if predicted_yield_pct is not None
            else None,
            abs_error=abs_err,
            reaction_smiles=rxn_smi,
            notes=notes.strip(),
        )

        with self.path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")
        return record

    def list_all(self, limit: int = 100) -> list[ExperimentFeedback]:
        if not self.path.exists():
            return []
        records: list[ExperimentFeedback] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(ExperimentFeedback.model_validate_json(line))
        return list(reversed(records))[:limit]

    def summary(self) -> dict[str, object]:
        records = self.list_all(limit=10000)
        errors = [r.abs_error for r in records if r.abs_error is not None]
        return {
            "total_records": len(records),
            "tracked_mae": round(sum(errors) / len(errors), 2) if errors else None,
        }
