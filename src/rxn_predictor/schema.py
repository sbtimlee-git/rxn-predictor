"""Universal reaction data schemas designed to scale from specific reaction classes to general organic chemistry."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class ReactionConditions(BaseModel):
    """Structured chemical reaction conditions.

    All chemical species (catalyst, ligand, base, solvent, additive) are stored as
    canonical SMILES lists rather than categorical strings so models can generalize
    to unseen reagents.
    """

    catalyst: list[str] = Field(default_factory=list, description="Catalyst SMILES list")
    ligand: list[str] = Field(default_factory=list, description="Ligand SMILES list")
    base: list[str] = Field(default_factory=list, description="Base SMILES list")
    solvent: list[str] = Field(default_factory=list, description="Solvent SMILES list")
    additive: list[str] = Field(default_factory=list, description="Additive SMILES list")
    temperature_c: Optional[float] = Field(default=None, description="Temperature in Celsius")
    time_h: Optional[float] = Field(default=None, description="Reaction time in hours")
    concentration_m: Optional[float] = Field(default=None, description="Concentration in mol/L")

    def all_reagent_smiles(self) -> list[str]:
        """Return all non-empty reagent/condition SMILES in a deterministic order."""
        species = (
            self.catalyst
            + self.ligand
            + self.base
            + self.solvent
            + self.additive
        )
        return [s for s in species if s]


class ProductOutcome(BaseModel):
    """Ground-truth product outcome."""

    smiles: str
    yield_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    is_major: bool = True


class ReactionRecord(BaseModel):
    """Universal reaction record for dataset storage and model input."""

    reaction_id: str
    reaction_class: str = "general"
    reactants: list[str]
    conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    products: list[ProductOutcome] = Field(default_factory=list)
    reaction_smiles: Optional[str] = None
    source: str = "unknown"


class ProductCandidate(BaseModel):
    """Predicted product candidate from Stage 1 (Forward Product Prediction)."""

    smiles: str
    probability: float = Field(ge=0.0, le=1.0)
    matched_rule: Optional[str] = None
    is_valid: bool = True


class ApplicabilityDomain(BaseModel):
    """Tanimoto similarity-based Applicability Domain assessment."""

    level: str = Field(description="in_domain | moderate | out_of_domain")
    score: float = Field(ge=0.0, le=1.0)
    substrate_similarity: float = Field(ge=0.0, le=1.0)
    reagent_similarity: float = Field(ge=0.0, le=1.0)
    message: str


class ReactionPrediction(BaseModel):
    """Combined Stage 1 + Stage 2 prediction output."""

    reactants: list[str]
    conditions: ReactionConditions
    predicted_reaction_class: str
    applicability_domain: Optional[ApplicabilityDomain] = None
    candidates: list[ScoredProductCandidate]


class ScoredProductCandidate(BaseModel):
    """Product candidate enriched with Stage 2 yield prediction and uncertainty."""

    smiles: str
    product_probability: float = Field(ge=0.0, le=1.0)
    predicted_yield_pct: Optional[float] = None
    yield_uncertainty_std: Optional[float] = None
    yield_engine: Optional[str] = None
    matched_rule: Optional[str] = None


ReactionPrediction.model_rebuild()
