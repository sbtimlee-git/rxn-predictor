"""Unified 2-Stage Reaction Outcome Pipeline (Stage 1: Product -> Stage 2: Yield & Uncertainty)."""

from __future__ import annotations

from rxn_predictor.chemistry.standardize import build_reaction_smiles, canonicalize_smiles
from rxn_predictor.models.product.template_predictor import (
    BaseProductPredictor,
    TemplateProductPredictor,
)
from rxn_predictor.models.yield_pred.drfp_xgb import DRFPYieldPredictor
from rxn_predictor.schema import (
    ReactionConditions,
    ReactionPrediction,
    ScoredProductCandidate,
)


class ReactionOutcomePipeline:
    """End-to-end predictor from starting materials + reaction conditions to products & yields."""

    def __init__(
        self,
        product_predictor: BaseProductPredictor | None = None,
        yield_predictor: DRFPYieldPredictor | None = None,
    ) -> None:
        self.product_predictor = product_predictor or TemplateProductPredictor()
        self.yield_predictor = yield_predictor

    def predict(
        self,
        reactants: list[str],
        conditions: ReactionConditions | None = None,
        top_k: int = 5,
    ) -> ReactionPrediction:
        conditions = conditions or ReactionConditions()
        can_reactants = [c for r in reactants if (c := canonicalize_smiles(r))]

        rxn_class, product_candidates = self.product_predictor.predict(
            reactants=can_reactants,
            conditions=conditions,
            top_k=top_k,
        )

        scored_candidates: list[ScoredProductCandidate] = []
        if product_candidates:
            reagents = conditions.all_reagent_smiles()
            if self.yield_predictor is not None and self.yield_predictor.models:
                rxn_smiles_batch = [
                    build_reaction_smiles(
                        reactants=can_reactants,
                        reagents=reagents,
                        products=[cand.smiles],
                        canonicalize=True,
                    )
                    for cand in product_candidates
                ]
                means, stds = self.yield_predictor.predict(rxn_smiles_batch)
                for cand, y_mean, y_std in zip(product_candidates, means, stds):
                    scored_candidates.append(
                        ScoredProductCandidate(
                            smiles=cand.smiles,
                            product_probability=cand.probability,
                            predicted_yield_pct=round(float(y_mean), 2),
                            yield_uncertainty_std=round(float(y_std), 2),
                            matched_rule=cand.matched_rule,
                        )
                    )
            else:
                for cand in product_candidates:
                    scored_candidates.append(
                        ScoredProductCandidate(
                            smiles=cand.smiles,
                            product_probability=cand.probability,
                            matched_rule=cand.matched_rule,
                        )
                    )

        return ReactionPrediction(
            reactants=can_reactants,
            conditions=conditions,
            predicted_reaction_class=rxn_class,
            candidates=scored_candidates,
        )
