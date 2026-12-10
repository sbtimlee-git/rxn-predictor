"""FastAPI service and Web UI backend for the 2-Stage Reaction Outcome Predictor."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from rxn_predictor.chemistry.applicability import ApplicabilityDomainChecker
from rxn_predictor.chemistry.render import smiles_to_svg
from rxn_predictor.chemistry.standardize import build_reaction_smiles, canonicalize_smiles
from rxn_predictor.datasets.suzuki_lookup import (
    LIGAND_SMILES,
    REAGENT_SMILES,
    SOLVENT_SMILES,
)
from rxn_predictor.feedback.importer import SAMPLE_TEMPLATE_CSV, import_bytes_to_feedback
from rxn_predictor.feedback.store import FeedbackStore
from rxn_predictor.models.product.template_predictor import TemplateProductPredictor
from rxn_predictor.models.product.transformer_predictor import (
    DEFAULT_TRANSFORMER_MODEL,
    ReactionT5ProductPredictor,
)
from rxn_predictor.models.yield_pred.drfp_xgb import DRFPYieldPredictor
from rxn_predictor.models.yield_pred.reaction_t5_yield import (
    DEFAULT_YIELD_TRANSFORMER_MODEL,
    ReactionT5YieldPredictor,
)
from rxn_predictor.pipeline import ReactionOutcomePipeline
from rxn_predictor.schema import ReactionConditions, ReactionPrediction

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = ROOT_DIR / "artifacts" / "combined_starter_drfp_xgb.pkl"
DEFAULT_PARQUET_PATH = ROOT_DIR / "data" / "processed" / "combined_starter.parquet"
FEEDBACK_PATH = ROOT_DIR / "data" / "feedback" / "experiments.jsonl"
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Reaction Outcome Predictor",
    version="0.5.0",
    description="2-Stage General Reaction Outcome Prediction with Applicability Domain & Active Learning Feedback",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_yield_model: Optional[DRFPYieldPredictor] = None
_general_yield_model: Optional[ReactionT5YieldPredictor] = None
_ad_checker: Optional[ApplicabilityDomainChecker] = None
_feedback_store = FeedbackStore(FEEDBACK_PATH)
_template_predictor = TemplateProductPredictor()
_transformer_predictor: Optional[ReactionT5ProductPredictor] = None


def _get_yield_model() -> Optional[DRFPYieldPredictor]:
    global _yield_model
    if _yield_model is None and DEFAULT_MODEL_PATH.exists():
        _yield_model = DRFPYieldPredictor.load(DEFAULT_MODEL_PATH)
    return _yield_model


def _get_ad_checker() -> ApplicabilityDomainChecker:
    global _ad_checker
    if _ad_checker is None:
        _ad_checker = ApplicabilityDomainChecker.from_parquet(DEFAULT_PARQUET_PATH)
    return _ad_checker


def _get_general_yield_model() -> ReactionT5YieldPredictor:
    global _general_yield_model
    if _general_yield_model is None:
        _general_yield_model = ReactionT5YieldPredictor(
            model_name=DEFAULT_YIELD_TRANSFORMER_MODEL,
            mc_samples=5,
            lazy_load=True,
        )
    return _general_yield_model


def _get_transformer_predictor() -> ReactionT5ProductPredictor:
    global _transformer_predictor
    if _transformer_predictor is None:
        _transformer_predictor = ReactionT5ProductPredictor(
            model_name=DEFAULT_TRANSFORMER_MODEL,
            lazy_load=True,
        )
    return _transformer_predictor


def get_pipeline(
    stage1_mode: str = "template",
    stage2_mode: str = "auto",
) -> ReactionOutcomePipeline:
    yield_model = _get_yield_model()
    general_yield = _get_general_yield_model() if stage2_mode in {"auto", "reaction_t5_yield"} else None
    product_pred = _get_transformer_predictor() if stage1_mode == "transformer" else _template_predictor
    return ReactionOutcomePipeline(
        product_predictor=product_pred,
        yield_predictor=yield_model,
        general_yield_predictor=general_yield,
        stage2_mode=stage2_mode,
        ad_checker=_get_ad_checker(),
    )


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
        "None": "",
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
        "None": "",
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
        "None": "",
    },
}

PRESET_EXAMPLES: list[dict] = [
    {
        "id": "suzuki_quinoline",
        "title": "Suzuki-Miyaura: 6-Bromoquinoline + Indazole Boronic Acid",
        "reaction_class": "suzuki_miyaura",
        "stage1_mode": "transformer",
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
        "stage1_mode": "transformer",
        "reactants": ["Clc1ccccn1", "Cc1ccc(N)cc1"],
        "catalyst": "Pd(OAc)2",
        "ligand": "XPhos",
        "base": "P2-Et (Phosphazene)",
        "solvent": "DMSO",
        "temperature_c": 60.0,
        "time_h": 16.0,
    },
    {
        "id": "amide_general",
        "title": "General Organic (Transformer): Benzoic Acid + Ethylamine",
        "reaction_class": "general_organic",
        "stage1_mode": "transformer",
        "reactants": ["O=C(O)c1ccccc1", "CCN"],
        "catalyst": "None",
        "ligand": "None",
        "base": "Et3N",
        "solvent": "DMF",
        "temperature_c": 25.0,
        "time_h": 12.0,
    },
    {
        "id": "ester_reduction_general",
        "title": "General Organic (Transformer): Methyl Benzoate + LiAlH4",
        "reaction_class": "general_organic",
        "stage1_mode": "transformer",
        "reactants": ["COC(=O)c1ccccc1", "[Al+3].[H-].[Li+]"],
        "catalyst": "None",
        "ligand": "None",
        "base": "None",
        "solvent": "THF",
        "temperature_c": 0.0,
        "time_h": 2.0,
    },
]


class PredictRequest(BaseModel):
    reactants: list[str] = Field(..., min_length=1, description="Starting material SMILES list")
    conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    top_k: int = Field(default=5, ge=1, le=20)
    stage1_mode: str = Field(default="template", pattern="^(template|transformer)$")
    stage2_mode: str = Field(default="auto", pattern="^(auto|drfp_xgb|reaction_t5_yield)$")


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
    stage1_mode: str = Field(default="template", pattern="^(template|transformer)$")
    stage2_mode: str = Field(default="auto", pattern="^(auto|drfp_xgb|reaction_t5_yield)$")


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, object]:
    yield_model = _get_yield_model()
    return {
        "status": "ok",
        "yield_model_loaded": yield_model is not None,
        "transformer_model": DEFAULT_TRANSFORMER_MODEL,
        "transformer_loaded": _transformer_predictor is not None and _transformer_predictor.is_loaded,
        "general_yield_model": DEFAULT_YIELD_TRANSFORMER_MODEL,
        "general_yield_loaded": _general_yield_model is not None and _general_yield_model.is_loaded,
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
    pipe = get_pipeline(req.stage1_mode, req.stage2_mode)
    return pipe.predict(
        reactants=req.reactants,
        conditions=req.conditions,
        top_k=req.top_k,
    )


@app.post("/api/predict_ui")
def predict_ui(req: PredictRequest) -> dict[str, object]:
    """UI-friendly prediction endpoint enriched with RDKit 2D SVGs."""
    pipe = get_pipeline(req.stage1_mode, req.stage2_mode)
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
        "stage1_mode": req.stage1_mode,
        "stage2_mode": req.stage2_mode,
        "predicted_reaction_class": pred.predicted_reaction_class,
        "applicability_domain": pred.applicability_domain.model_dump()
        if pred.applicability_domain
        else None,
        "reactants": reactant_views,
        "conditions": pred.conditions.model_dump(),
        "candidates": candidate_views,
    }


@app.post("/api/screen")
def screen_conditions(req: ScreenRequest) -> dict[str, object]:
    """Screen a grid of ligands × bases × solvents for the Top-1 predicted product."""
    pipe = get_pipeline(req.stage1_mode, req.stage2_mode)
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
    engine, engine_label = pipe._select_yield_engine(rxn_class)
    if engine is not None and rxn_smiles_list:
        means, stds = engine.predict(rxn_smiles_list)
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
        "yield_engine": engine_label,
        "product": {
            "smiles": top_prod.smiles,
            "matched_rule": top_prod.matched_rule,
            "svg": smiles_to_svg(top_prod.smiles, width=260, height=180),
        },
        "total_screened": len(results),
        "results": results,
    }


class FeedbackRequest(BaseModel):
    reactants: list[str] = Field(..., min_length=1)
    product_smiles: str
    actual_yield_pct: float = Field(..., ge=0.0, le=100.0)
    predicted_yield_pct: Optional[float] = None
    conditions: ReactionConditions = Field(default_factory=ReactionConditions)
    reaction_class: str = "general_organic"
    notes: str = ""


@app.get("/api/feedback")
def list_feedback(limit: int = 50) -> dict[str, object]:
    records = [r.model_dump() for r in _feedback_store.list_all(limit=limit)]
    return {
        "summary": _feedback_store.summary(),
        "records": records,
    }


@app.post("/api/feedback")
def log_feedback(req: FeedbackRequest) -> dict[str, object]:
    rec = _feedback_store.add(
        reactants=req.reactants,
        product_smiles=req.product_smiles,
        actual_yield_pct=req.actual_yield_pct,
        conditions=req.conditions,
        predicted_yield_pct=req.predicted_yield_pct,
        reaction_class=req.reaction_class,
        notes=req.notes,
    )
    return {
        "saved": rec.model_dump(),
        "summary": _feedback_store.summary(),
    }


@app.get("/api/feedback/template")
def download_feedback_template() -> PlainTextResponse:
    return PlainTextResponse(
        content=SAMPLE_TEMPLATE_CSV,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=lab_experiments_template.csv"},
    )


@app.post("/api/feedback/import")
async def import_feedback_file(file: UploadFile = File(...)) -> dict[str, object]:
    content = await file.read()
    try:
        return import_bytes_to_feedback(content, file.filename or "upload.csv", _feedback_store)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


_retrain_state: dict[str, object] = {
    "status": "idle",
    "message": "",
    "oof_r2": None,
    "oof_mae": None,
}


def _run_retrain_job(feedback_weight: int = 3) -> None:
    global _yield_model
    import pandas as pd

    _retrain_state.update({"status": "running", "message": "DRFP 인코딩 및 5-Fold XGBoost 재학습 중..."})
    try:
        fb_records = _feedback_store.list_all(limit=10000)
        if not fb_records:
            _retrain_state.update({"status": "idle", "message": "재학습할 실험 피드백 데이터가 없습니다."})
            return

        base_df = pd.read_parquet(DEFAULT_PARQUET_PATH)[["reaction_smiles", "yield_pct"]]
        fb_df = pd.DataFrame(
            [{"reaction_smiles": r.reaction_smiles, "yield_pct": r.actual_yield_pct} for r in fb_records]
        )
        if feedback_weight > 1:
            fb_df = pd.concat([fb_df] * feedback_weight, ignore_index=True)

        merged = pd.concat([base_df, fb_df], ignore_index=True)
        model = DRFPYieldPredictor(n_estimators=300, max_depth=6, n_folds=5)
        X = model.encode(merged["reaction_smiles"], n_jobs=2)
        oof = model.fit_encoded(X, merged["yield_pct"])
        model.save(DEFAULT_MODEL_PATH)
        _yield_model = model
        _retrain_state.update(
            {
                "status": "completed",
                "message": f"재학습 완료 ({len(fb_records)}건 피드백 반영, OOF R²={oof['oof_r2']:.4f})",
                "oof_r2": round(oof["oof_r2"], 4),
                "oof_mae": round(oof["oof_mae"], 2),
            }
        )
    except Exception as exc:
        _retrain_state.update({"status": "error", "message": f"재학습 오류: {exc}"})


@app.post("/api/feedback/retrain")
def trigger_retrain(background_tasks: BackgroundTasks, feedback_weight: int = 3) -> dict[str, object]:
    if _retrain_state["status"] == "running":
        return {"started": False, "state": _retrain_state}
    if _feedback_store.summary()["total_records"] == 0:
        raise HTTPException(status_code=400, detail="먼저 1건 이상의 실험 피드백을 기록하거나 CSV/Excel을 업로드해주세요.")
    background_tasks.add_task(_run_retrain_job, feedback_weight)
    _retrain_state.update({"status": "running", "message": "백그라운드 재학습 시작됨..."})
    return {"started": True, "state": _retrain_state}


@app.get("/api/feedback/retrain/status")
def retrain_status() -> dict[str, object]:
    return _retrain_state
