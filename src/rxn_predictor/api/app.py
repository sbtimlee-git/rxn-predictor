"""FastAPI service and Web UI backend for the 2-Stage Reaction Outcome Predictor."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rxn_predictor.chemistry.render import smiles_to_svg
from rxn_predictor.chemistry.standardize import build_reaction_smiles, canonicalize_smiles
from rxn_predictor.datasets.suzuki_lookup import (
    LIGAND_SMILES,
    REAGENT_SMILES,
    SOLVENT_SMILES,
)
from rxn_predictor.models.yield_pred.drfp_xgb import DRFPYieldPredictor
from rxn_predictor.pipeline import ReactionOutcomePipeline
from rxn_predictor.schema import ReactionConditions, ReactionPrediction

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = ROOT_DIR / "artifacts" / "combined_starter_drfp_xgb.pkl"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Reaction Outcome Predictor",
    version="0.2.0",
    description="2-Stage Reaction Outcome Prediction: Forward Product Structure + Yield & Uncertainty",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline: Optional[ReactionOutcomePipeline] = None


def get_pipeline() -> ReactionOutcomePipeline:
    global _pipeline
    if _pipeline is None:
        yield_model = DRFPYieldPredictor.load(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else None
        _pipeline = ReactionOutcomePipeline(yield_predictor=yield_model)
    return _pipeline


# Curated preset reagents (canonical SMILES) for UI dropdowns & condition screening
PRESET_REAGENTS: dict[str, dict[str, str]] = {
    "catalysts": {
        "Pd(OAc)2": "CC(=O)O[Pd]OC(C)=O",
        "Pd2(dba)3 (proxy)": "O=C(/C=C/c1ccccc1)/C=C/c1ccccc1.[Pd]",
        "None": "",
    },
    "ligands": {
        "SPhos": LIGAND_SMILES["SPhos"],
        "XPhos": LIGAND_SMILES["XPhos"],
        "P(tBu)3": LIGAND_SMILES["P(tBu)3"],
        "P(Cy)3": LIGAND_SMILES["P(Cy)3"],
        "P(Ph)3": LIGAND_SMILES["P(Ph)3"],
        "AmPhos": LIGAND_SMILES["AmPhos"],
        "CataCXium A": LIGAND_SMILES["CataCXium A"],
        "Xantphos": LIGAND_SMILES["Xantphos"],
        "dppf": LIGAND_SMILES["dppf"],
        "dtbpf": LIGAND_SMILES["dtbpf"],
        "tBuBrettPhos": "CC(C)c1cc(C(C)C)c(-c2c(OC)ccc(OC)c2P(C(C)(C)C)C(C)(C)C)c(C(C)C)c1",
    },
    "bases": {
        "K3PO4": REAGENT_SMILES["K3PO4"],
        "NaOH": REAGENT_SMILES["NaOH"],
        "KOH": REAGENT_SMILES["KOH"],
        "CsF": REAGENT_SMILES["CsF"],
        "LiOtBu": REAGENT_SMILES["LiOtBu"],
        "NaHCO3": REAGENT_SMILES["NaHCO3"],
        "Et3N": REAGENT_SMILES["Et3N"],
        "P2-Et (Phosphazene)": "CN(C)P(N(C)C)(N(C)C)=NP(N(C)C)(N(C)C)=NCC",
        "BTMG": "CN(C)C(=NC(C)(C)C)N(C)C",
        "MTBD": "CN1CCCN2CCCN=C12",
    },
    "solvents": {
        "THF": SOLVENT_SMILES["THF"],
        "MeCN": SOLVENT_SMILES["MeCN"],
        "DMF": SOLVENT_SMILES["DMF"],
        "MeOH": SOLVENT_SMILES["MeOH"],
        "MeOH/H2O (9:1)": SOLVENT_SMILES["MeOH/H2O_V2 9:1"],
        "DMSO": "CS(C)=O",
        "1,4-Dioxane": "C1COCCO1",
        "Toluene": "Cc1ccccc1",
    },
}

PRESET_EXAMPLES: list[dict] = [
    {
        "id": "suzuki_quinoline",
        "title": "Suzuki-Miyaura: 6-Bromoquinoline + Indazole Boronic Acid",
        "reaction_class": "suzuki_miyaura",
        "reactants": ["Brc1ccc2ncccc2c1", "OB(O)c1cccc2c1cnn2C1CCCCO1"],
        "catalyst": "Pd(OAc)2",
        "ligand": "SPhos",
        "base": "K3PO4",
        "solvent": "THF",
        "temperature_c": 100.0,
        "time_h": 1.0,
    },
    {
        "id": "buchwald_pyridine",
        "title": "Buchwald-Hartwig: 2-Chloropyridine + 4-Methylaniline",
        "reaction_class": "buchwald_hartwig",
        "reactants": ["Clc1ccccn1", "Cc1ccc(N)cc1"],
        "catalyst": "Pd(OAc)2",
        "ligand": "XPhos",
        "base": "P2-Et (Phosphazene)",
        "solvent": "DMSO",
        "temperature_c": 60.0,
        "time_h": 16.0,
    },
    {
        "id": "suzuki_biaryl",
        "title": "Suzuki-Miyaura: 4-Bromoanisole + Phenylboronic Acid",
        "reaction_class": "suzuki_miyaura",
        "reactants": ["COc1ccc(Br)cc1", "OB(O)c1ccccc1"],
        "catalyst": "Pd(OAc)2",
        "ligand": "XPhos",
        "base": "K3PO4",
        "solvent": "THF",
        "temperature_c": 80.0,
        "time_h": 4.0,
    },
]


class PredictRequest(BaseModel):
    reactants: list[str] = Field(..., min_length=1, description="Starting material SMILES list")
    conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    top_k: int = Field(default=5, ge=1, le=20)


class RenderRequest(BaseModel):
    smiles: list[str]
    width: int = Field(default=240, ge=80, le=600)
    height: int = Field(default=170, ge=80, le=600)


class ScreenRequest(BaseModel):
    reactants: list[str] = Field(..., min_length=2)
    catalyst: list[str] = Field(default_factory=list)
    ligands: list[dict[str, str]] = Field(default_factory=list)  # [{"name": ..., "smiles": ...}]
    bases: list[dict[str, str]] = Field(default_factory=list)
    solvents: list[dict[str, str]] = Field(default_factory=list)


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, object]:
    pipe = get_pipeline()
    return {
        "status": "ok",
        "yield_model_loaded": pipe.yield_predictor is not None,
    }


@app.get("/api/presets")
def get_presets() -> dict[str, object]:
    return {
        "reagents": PRESET_REAGENTS,
        "examples": PRESET_EXAMPLES,
    }


@app.post("/api/render")
def render_molecules(req: RenderRequest) -> dict[str, list[dict[str, Optional[str]]]]:
    items = []
    for smi in req.smiles:
        can = canonicalize_smiles(smi)
        svg = smiles_to_svg(can, width=req.width, height=req.height) if can else None
        items.append({"input": smi, "canonical": can, "svg": svg})
    return {"molecules": items}


@app.post("/predict", response_model=ReactionPrediction)
def predict(req: PredictRequest) -> ReactionPrediction:
    pipe = get_pipeline()
    return pipe.predict(
        reactants=req.reactants,
        conditions=req.conditions,
        top_k=req.top_k,
    )


@app.post("/api/predict_ui")
def predict_ui(req: PredictRequest) -> dict[str, object]:
    """UI-friendly prediction endpoint enriched with RDKit 2D SVGs."""
    pipe = get_pipeline()
    pred = pipe.predict(
        reactants=req.reactants,
        conditions=req.conditions,
        top_k=req.top_k,
    )

    reactant_views = [
        {"smiles": r, "svg": smiles_to_svg(r, width=220, height=160)}
        for r in pred.reactants
    ]

    candidate_views = []
    for cand in pred.candidates:
        candidate_views.append(
            {
                **cand.model_dump(),
                "svg": smiles_to_svg(cand.smiles, width=300, height=210),
            }
        )

    return {
        "predicted_reaction_class": pred.predicted_reaction_class,
        "reactants": reactant_views,
        "conditions": pred.conditions.model_dump(),
        "candidates": candidate_views,
    }


@app.post("/api/screen")
def screen_conditions(req: ScreenRequest) -> dict[str, object]:
    """Screen a grid of ligands × bases × solvents for the Top-1 predicted product."""
    pipe = get_pipeline()
    can_reactants = [c for r in req.reactants if (c := canonicalize_smiles(r))]
    rxn_class, prod_cands = pipe.product_predictor.predict(can_reactants, top_k=1)
    if not prod_cands:
        return {
            "predicted_reaction_class": rxn_class,
            "product": None,
            "results": [],
            "error": "입력 출발물질에서 매칭되는 반응 생성물을 찾지 못했습니다.",
        }

    top_prod = prod_cands[0]
    ligands = req.ligands or [{"name": "None", "smiles": ""}]
    bases = req.bases or [{"name": "None", "smiles": ""}]
    solvents = req.solvents or [{"name": "None", "smiles": ""}]

    combos: list[dict[str, str]] = []
    rxn_smiles_list: list[str] = []

    for lig in ligands:
        for base in bases:
            for solv in solvents:
                reagents = [
                    s
                    for s in (req.catalyst + [lig["smiles"], base["smiles"], solv["smiles"]])
                    if s
                ]
                rxn_smi = build_reaction_smiles(
                    reactants=can_reactants,
                    reagents=reagents,
                    products=[top_prod.smiles],
                    canonicalize=True,
                )
                rxn_smiles_list.append(rxn_smi)
                combos.append(
                    {
                        "ligand": lig["name"],
                        "base": base["name"],
                        "solvent": solv["name"],
                        "label": f"{lig['name']} / {base['name']} / {solv['name']}",
                    }
                )

    results = []
    if pipe.yield_predictor is not None and pipe.yield_predictor.models and rxn_smiles_list:
        means, stds = pipe.yield_predictor.predict(rxn_smiles_list)
        for combo, m, s in zip(combos, means, stds):
            results.append(
                {
                    **combo,
                    "predicted_yield_pct": round(float(m), 2),
                    "yield_uncertainty_std": round(float(s), 2),
                }
            )
        results.sort(key=lambda x: x["predicted_yield_pct"], reverse=True)

    return {
        "predicted_reaction_class": rxn_class,
        "product": {
            "smiles": top_prod.smiles,
            "matched_rule": top_prod.matched_rule,
            "svg": smiles_to_svg(top_prod.smiles, width=260, height=180),
        },
        "total_screened": len(results),
        "results": results,
    }
