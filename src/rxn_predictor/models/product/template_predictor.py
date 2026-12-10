"""Stage 1: Forward Product Prediction interface and RDKit SMARTS baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from rxn_predictor.chemistry.standardize import (
    canonicalize_smiles,
    check_heavy_atom_conservation,
    is_valid_smiles,
)
from rxn_predictor.chemistry.templates import STARTER_TEMPLATES, ReactionTemplate, apply_template
from rxn_predictor.schema import ProductCandidate, ReactionConditions


class BaseProductPredictor(ABC):
    """Pluggable interface for Stage 1 forward product predictors.

    Implementations can be rule-based (TemplateProductPredictor) or neural
    (Chemformer / T5Chem / Molecular Transformer / Graph2SMILES).
    """

    @abstractmethod
    def predict(
        self,
        reactants: list[str],
        conditions: ReactionConditions | None = None,
        top_k: int = 5,
    ) -> tuple[str, list[ProductCandidate]]:
        """Predict (reaction_class, ranked list of ProductCandidate)."""


class TemplateProductPredictor(BaseProductPredictor):
    """RDKit reaction-SMARTS forward product predictor for starter classes.

    Applies prioritized templates, validates RDKit sanitization & heavy-atom
    conservation, and returns normalized Top-K candidates.
    """

    def __init__(self, templates: list[ReactionTemplate] | None = None) -> None:
        self.templates = templates or STARTER_TEMPLATES

    def predict(
        self,
        reactants: list[str],
        conditions: ReactionConditions | None = None,
        top_k: int = 5,
    ) -> tuple[str, list[ProductCandidate]]:
        conditions = conditions or ReactionConditions()
        can_reactants = [c for r in reactants if (c := canonicalize_smiles(r))]
        reagents = conditions.all_reagent_smiles()

        scored: dict[str, tuple[float, str, str]] = {}  # prod_smi -> (score, rule_name, rxn_class)

        for tmpl in self.templates:
            prods = apply_template(tmpl, can_reactants)
            for p in prods:
                if not is_valid_smiles(p):
                    continue
                if check_heavy_atom_conservation(can_reactants, p, reagents=reagents):
                    continue
                prev = scored.get(p)
                if prev is None or tmpl.priority > prev[0]:
                    scored[p] = (tmpl.priority, tmpl.name, tmpl.reaction_class)

        if not scored:
            return "unknown", []

        ranked = sorted(scored.items(), key=lambda x: x[1][0], reverse=True)[:top_k]
        total_score = sum(item[1][0] for item in ranked) or 1.0
        top_class = ranked[0][1][2]

        candidates = [
            ProductCandidate(
                smiles=smi,
                probability=round(score / total_score, 4),
                matched_rule=rule_name,
                is_valid=True,
            )
            for smi, (score, rule_name, _) in ranked
        ]
        return top_class, candidates
