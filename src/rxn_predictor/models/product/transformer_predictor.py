"""Stage 1 General-Purpose Transformer Product Predictor (ReactionT5v2-forward)."""

from __future__ import annotations

import math
from typing import Optional

from rxn_predictor.chemistry.standardize import (
    canonicalize_smiles,
    check_heavy_atom_conservation,
    is_valid_smiles,
)
from rxn_predictor.models.product.template_predictor import (
    BaseProductPredictor,
    TemplateProductPredictor,
)
from rxn_predictor.schema import ProductCandidate, ReactionConditions

DEFAULT_TRANSFORMER_MODEL = "sagawa/ReactionT5v2-forward"


class ReactionT5ProductPredictor(BaseProductPredictor):
    """General-purpose organic forward reaction predictor using ReactionT5v2-forward.

    Pre-trained on Open Reaction Database (ORD) and USPTO. Supports arbitrary organic
    reactions beyond starter SMARTS templates (e.g., amide coupling, reductions,
    esterifications, SNAr, cross-couplings, etc.).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_TRANSFORMER_MODEL,
        device: str = "auto",
        max_new_tokens: int = 128,
        lazy_load: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device_spec = device
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None
        self._device = None
        self._template_tagger = TemplateProductPredictor()

        if not lazy_load:
            self._load()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _load(self) -> None:
        if self.is_loaded:
            return
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if self.device_spec == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.device_spec

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self._model.to(self._device)
        self._model.eval()

    @staticmethod
    def format_input(reactants: list[str], reagents: list[str]) -> str:
        """Format canonical reactants and reagents into ReactionT5v2 prompt syntax."""
        r_str = ".".join(reactants)
        g_str = ".".join(reagents) if reagents else " "
        return f"REACTANT:{r_str}REAGENT:{g_str}"

    def predict(
        self,
        reactants: list[str],
        conditions: ReactionConditions | None = None,
        top_k: int = 5,
    ) -> tuple[str, list[ProductCandidate]]:
        import torch

        self._load()
        conditions = conditions or ReactionConditions()

        can_reactants = [c for r in reactants if (c := canonicalize_smiles(r))]
        if not can_reactants:
            return "unknown", []

        can_reagents = [
            c for g in conditions.all_reagent_smiles() if (c := canonicalize_smiles(g))
        ]
        prompt = self.format_input(can_reactants, can_reagents)

        num_beams = max(top_k, 5)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                max_new_tokens=self.max_new_tokens,
                return_dict_in_generate=True,
                output_scores=True,
            )

        raw_scores: list[float] = (
            outputs.sequences_scores.detach().cpu().tolist()
            if getattr(outputs, "sequences_scores", None) is not None
            else [0.0] * len(outputs.sequences)
        )

        # Convert beam log-probs to softmax weights and merge identical canonical SMILES
        max_s = max(raw_scores) if raw_scores else 0.0
        exp_scores = [math.exp(s - max_s) for s in raw_scores]

        merged_clean: dict[str, float] = {}
        merged_all: dict[str, float] = {}
        for seq, weight in zip(outputs.sequences, exp_scores):
            decoded = (
                self._tokenizer.decode(seq, skip_special_tokens=True)
                .replace(" ", "")
                .strip()
                .rstrip(".")
            )
            if not decoded:
                continue
            can_prod = canonicalize_smiles(decoded)
            if can_prod and is_valid_smiles(can_prod):
                merged_all[can_prod] = merged_all.get(can_prod, 0.0) + weight
                if not check_heavy_atom_conservation(can_reactants, can_prod, reagents=can_reagents):
                    merged_clean[can_prod] = merged_clean.get(can_prod, 0.0) + weight

        merged = merged_clean or merged_all
        if not merged:
            return "general_organic", []

        ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)[:top_k]
        total_w = sum(w for _, w in ranked) or 1.0

        # Tag starter reaction class if templates recognize it, else general_organic
        tmpl_class, _ = self._template_tagger.predict(can_reactants, conditions, top_k=1)
        rxn_class = tmpl_class if tmpl_class != "unknown" else "general_organic"

        candidates = [
            ProductCandidate(
                smiles=smi,
                probability=round(w / total_w, 4),
                matched_rule=f"transformer:{self.model_name}",
                is_valid=True,
            )
            for smi, w in ranked
        ]
        return rxn_class, candidates
