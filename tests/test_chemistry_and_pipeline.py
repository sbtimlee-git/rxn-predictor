"""Unit tests for chemistry standardization, templates, splitters, and 2-stage pipeline."""

from __future__ import annotations

import pandas as pd

from rxn_predictor.chemistry.standardize import (
    build_reaction_smiles,
    canonicalize_smiles,
    check_heavy_atom_conservation,
)
from rxn_predictor.datasets.splitters import condition_split, scaffold_split
from rxn_predictor.models.product.template_predictor import TemplateProductPredictor
from rxn_predictor.pipeline import ReactionOutcomePipeline
from rxn_predictor.schema import ReactionConditions


def test_canonicalize_and_reaction_smiles() -> None:
    assert canonicalize_smiles("c1ccccc1Br") == canonicalize_smiles("Brc1ccccc1")
    assert canonicalize_smiles("invalid_smiles") is None

    rxn = build_reaction_smiles(
        reactants=["Brc1ccccc1", "OB(O)c1ccc(C)cc1"],
        reagents=["C1CCOC1"],
        products=["Cc1ccc(-c2ccccc2)cc1"],
    )
    assert rxn.count(">") == 2


def test_heavy_atom_conservation() -> None:
    assert check_heavy_atom_conservation(["Brc1ccccc1", "OB(O)c1ccc(C)cc1"], "Cc1ccc(-c2ccccc2)cc1") == {}
    # Fluorine does not exist in reactants
    excess = check_heavy_atom_conservation(["Brc1ccccc1", "OB(O)c1ccc(C)cc1"], "Fc1ccc(-c2ccccc2)cc1")
    assert excess == {"F": 1}


def test_stage1_suzuki_and_buchwald_templates() -> None:
    predictor = TemplateProductPredictor()

    rxn_cls, cands = predictor.predict(["Brc1ccccc1", "OB(O)c1ccc(C)cc1"])
    assert rxn_cls == "suzuki_miyaura"
    assert len(cands) >= 1
    assert cands[0].smiles == canonicalize_smiles("Cc1ccc(-c2ccccc2)cc1")

    rxn_cls2, cands2 = predictor.predict(["Brc1ccccc1", "Cc1ccc(N)cc1"])
    assert rxn_cls2 == "buchwald_hartwig"
    assert len(cands2) >= 1
    assert cands2[0].smiles == canonicalize_smiles("Cc1ccc(Nc2ccccc2)cc1")


def test_leakage_free_splitters() -> None:
    df = pd.DataFrame(
        {
            "scaffold": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4", "s5", "s5"],
            "condition_group": ["c1", "c2", "c1", "c2", "c3", "c3", "c4", "c4", "c5", "c5"],
            "yield_pct": list(range(10)),
        }
    )
    tr_s, te_s = scaffold_split(df, test_size=0.2, seed=42)
    assert set(tr_s["scaffold"]).isdisjoint(set(te_s["scaffold"]))

    tr_c, te_c = condition_split(df, test_size=0.2, seed=42)
    assert set(tr_c["condition_group"]).isdisjoint(set(te_c["condition_group"]))


def test_pipeline_without_yield_model() -> None:
    pipe = ReactionOutcomePipeline()
    pred = pipe.predict(
        reactants=["Brc1ccccc1", "OB(O)c1ccc(C)cc1"],
        conditions=ReactionConditions(solvent=["C1CCOC1"]),
    )
    assert pred.predicted_reaction_class == "suzuki_miyaura"
    assert len(pred.candidates) == 1
    assert pred.candidates[0].predicted_yield_pct is None


def test_fastapi_predict_endpoint() -> None:
    from fastapi.testclient import TestClient
    from rxn_predictor.api.app import app

    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    resp = client.post(
        "/predict",
        json={
            "reactants": ["Brc1ccccc1", "OB(O)c1ccc(C)cc1"],
            "conditions": {"solvent": ["C1CCOC1"]},
            "top_k": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_reaction_class"] == "suzuki_miyaura"
    assert len(body["candidates"]) == 1

    ui_page = client.get("/")
    assert ui_page.status_code == 200
    assert "Reaction Outcome Predictor" in ui_page.text

    presets = client.get("/api/presets").json()
    assert "reagents" in presets and "examples" in presets

    render = client.post("/api/render", json={"smiles": ["Brc1ccccc1"]}).json()
    assert "<svg" in render["molecules"][0]["svg"]

    ui_pred = client.post(
        "/api/predict_ui",
        json={
            "reactants": ["Brc1ccccc1", "OB(O)c1ccc(C)cc1"],
            "conditions": {"solvent": ["C1CCOC1"]},
        },
    ).json()
    assert "<svg" in ui_pred["candidates"][0]["svg"]

    screen = client.post(
        "/api/screen",
        json={
            "reactants": ["Brc1ccc2ncccc2c1", "OB(O)c1cccc2c1cnn2C1CCCCO1"],
            "catalyst": ["CC(=O)O[Pd]OC(C)=O"],
            "ligands": [{"name": "SPhos", "smiles": "COc1cccc(OC)c1-c1ccccc1P(C1CCCCC1)C1CCCCC1"}],
            "bases": [{"name": "K3PO4", "smiles": "[K+].[K+].[K+].O=P([O-])([O-])[O-]"}],
            "solvents": [{"name": "THF", "smiles": "C1CCOC1"}],
        },
    ).json()
    assert screen["total_screened"] == 1
    assert screen["results"][0]["predicted_yield_pct"] >= 0.0
    assert ui_pred["applicability_domain"] is not None
    assert ui_pred["applicability_domain"]["level"] in {"in_domain", "moderate", "out_of_domain"}


def test_applicability_domain_and_feedback_store(tmp_path) -> None:
    from rxn_predictor.chemistry.applicability import ApplicabilityDomainChecker
    from rxn_predictor.feedback.store import FeedbackStore

    ad = ApplicabilityDomainChecker(
        substrate_smiles=["Brc1ccc2ncccc2c1", "OB(O)c1cccc2c1cnn2C1CCCCO1"],
        reagent_smiles=["C1CCOC1", "CC(=O)O[Pd]OC(C)=O"],
    )
    in_dom = ad.assess(
        ["Brc1ccc2ncccc2c1"],
        ReactionConditions(solvent=["C1CCOC1"]),
    )
    assert in_dom.level == "in_domain"
    assert in_dom.score >= 0.9

    out_dom = ad.assess(["CCCCCCCCCCCCCCCC(=O)O"], ReactionConditions(solvent=["ClC(Cl)Cl"]))
    assert out_dom.level == "out_of_domain"

    store = FeedbackStore(tmp_path / "experiments.jsonl")
    saved = store.add(
        reactants=["Brc1ccccc1", "OB(O)c1ccc(C)cc1"],
        product_smiles="Cc1ccc(-c2ccccc2)cc1",
        actual_yield_pct=78.5,
        predicted_yield_pct=72.0,
        reaction_class="suzuki_miyaura",
        notes="test run",
    )
    assert saved.abs_error == 6.5
    summary = store.summary()
    assert summary["total_records"] == 1
    assert summary["tracked_mae"] == 6.5


def test_csv_importer_and_template(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from rxn_predictor.api.app import app
    from rxn_predictor.feedback.importer import SAMPLE_TEMPLATE_CSV, import_bytes_to_feedback
    from rxn_predictor.feedback.store import FeedbackStore

    store = FeedbackStore(tmp_path / "imported.jsonl")
    res = import_bytes_to_feedback(SAMPLE_TEMPLATE_CSV.encode("utf-8"), "lab.csv", store)
    assert res["imported"] == 2
    assert res["skipped"] == 0
    assert res["summary"]["total_records"] == 2

    client = TestClient(app)
    tmpl = client.get("/api/feedback/template")
    assert tmpl.status_code == 200
    assert "reactant_1,reactant_2" in tmpl.text




