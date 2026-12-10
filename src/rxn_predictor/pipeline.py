"""Unified 2-Stage Reaction Outcome Pipeline (Stage 1: Product -> Stage 2: Yield & Uncertainty)."""

from __future__ import annotations

from typing import Optional

from rxn_predictor.chemistry.applicability import ApplicabilityDomainChecker
from rxn_predictor.chemistry.standardize import build_reaction_smiles, canonicalize_smiles
from rxn_predictor.models.product.template_predictor import (
    BaseProductPredictor,
    TemplateProductPredictor,
)
from rxn_predictor.models.yield_pred.drfp_xgb import DRFPYieldPredictor
from rxn_predictor.models.yield_pred.reaction_t5_yield import ReactionT5YieldPredictor
from rxn_predictor.schema import (
    ReactionConditions,
    ReactionPrediction,
    ScoredProductCandidate,
)

HTE_SPECIALIST_CLASSES = {"suzuki_miyaura", "buchwald_hartwig"}


class ReactionOutcomePipeline:
    """End-to-end predictor from starting materials + reaction conditions to products & yields.

    Supports domain-aware Stage 2 routing:
      - `drfp_xgb`: High-precision 5-fold XGBoost ensemble for HTE Suzuki-Miyaura & Buchwald-Hartwig.
      - `reaction_t5_yield`: ORD-pretrained general-purpose Transformer yield model for any organic reaction.
      - `auto`: Routes HTE cross-couplings to `drfp_xgb` and general organic reactions to `reaction_t5_yield`.
    """

    def __init__(
        self,
        product_predictor: BaseProductPredictor | None = None,
        yield_predictor: DRFPYieldPredictor | None = None,
        general_yield_predictor: ReactionT5YieldPredictor | None = None,
        stage2_mode: str = "auto",
        ad_checker: ApplicabilityDomainChecker | None = None,
    ) -> None:
        self.product_predictor = product_predictor or TemplateProductPredictor()
        self.yield_predictor = yield_predictor
        self.general_yield_predictor = general_yield_predictor
        self.stage2_mode = stage2_mode
        self.ad_checker = ad_checker

    def _select_yield_engine(self, rxn_class: str) -> tuple[Optional[object], Optional[str]]:
        has_drfp = self.yield_predictor is not None and bool(self.yield_predictor.models)
        has_t5 = self.general_yield_predictor is not None

        if self.stage2_mode == "reaction_t5_yield" and has_t5:
            return self.general_yield_predictor, f"reaction_t5_yield ({self.general_yield_predictor.model_name})"
        if self.stage2_mode == "drfp_xgb" and has_drfp:
            return self.yield_predictor, "drfp_xgb (HTE 5-Fold)"

        # auto mode: route by reaction class domain
        if rxn_class in HTE_SPECIALIST_CLASSES and has_drfp:
            return self.yield_predictor, "drfp_xgb (HTE 5-Fold)"
        if has_t5:
            return self.general_yield_predictor, f"reaction_t5_yield ({self.general_yield_predictor.model_name})"
        if has_drfp:
            return self.yield_predictor, "drfp_xgb (HTE 5-Fold)"
        return None, None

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

        ad_result = (
            self.ad_checker.assess(can_reactants, conditions)
            if self.ad_checker is not None
            else None
        )

        scored_candidates: list[ScoredProductCandidate] = []
        if product_candidates:
            reagents = conditions.all_reagent_smiles()
            engine, engine_label = self._select_yield_engine(rxn_class)
            if engine is not None:
                rxn_smiles_batch = [
                    build_reaction_smiles(
                        reactants=can_reactants,
                        reagents=reagents,
                        products=[cand.smiles],
                        canonicalize=True,
                    )
                    for cand in product_candidates
                ]
                means, stds = engine.predict(rxn_smiles_batch)
                for cand, y_mean, y_std in zip(product_candidates, means, stds):
                    scored_candidates.append(
                        ScoredProductCandidate(
                            smiles=cand.smiles,
                            product_probability=cand.probability,
                            predicted_yield_pct=round(float(y_mean), 2),
                            yield_uncertainty_std=round(float(y_std), 2),
                            yield_engine=engine_label,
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
            applicability_domain=ad_result,
            candidates=scored_candidates,
        )
