"""Flexible CSV/Excel importer for laboratory experimental data into FeedbackStore."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional
import pandas as pd

from rxn_predictor.feedback.store import FeedbackStore
from rxn_predictor.schema import ReactionConditions

SAMPLE_TEMPLATE_CSV = """reactant_1,reactant_2,catalyst,ligand,base,solvent,temperature_c,time_h,product_smiles,yield_pct,reaction_class,notes
Brc1ccc2ncccc2c1,OB(O)c1ccccc1,CC(=O)O[Pd]OC(C)=O,COc1cccc(OC)c1-c1ccccc1P(C1CCCCC1)C1CCCCC1,[K+].[K+].[K+].O=P([O-])([O-])[O-],C1CCOC1,100,2,c1ccc(-c2ccc3ncccc3c2)cc1,82.5,suzuki_miyaura,Lab run #1
Clc1ccccn1,Cc1ccc(N)cc1,CC(=O)O[Pd]OC(C)=O,CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1,CN(C)P(N(C)C)(N(C)C)=NP(N(C)C)(N(C)C)=NCC,CS(C)=O,60,16,Cc1ccc(Nc2ccccn2)cc1,64.0,buchwald_hartwig,Lab run #2
"""


def _find_col(col_map: dict[str, str], candidates: list[str]) -> Optional[str]:
    for c in candidates:
        if c in col_map:
            return col_map[c]
    return None


def _split_smiles_cell(val: object) -> list[str]:
    if val is None or pd.isna(val):
        return []
    text = str(val).strip()
    if not text or text.lower() in {"nan", "none"}:
        return []
    return [part.strip() for part in text.replace(";", ".").split(".") if part.strip()]


def _parse_float(val: object) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def import_dataframe_to_feedback(df: pd.DataFrame, store: FeedbackStore) -> dict[str, object]:
    """Validate and import rows from a DataFrame into `FeedbackStore`."""
    col_map = {str(c).strip().lower(): c for c in df.columns}

    r_all_col = _find_col(col_map, ["reactants", "starting_materials", "출발물질"])
    r1_col = _find_col(col_map, ["reactant_1", "reactant1", "substrate_1", "출발물질1"])
    r2_col = _find_col(col_map, ["reactant_2", "reactant2", "substrate_2", "출발물질2"])
    prod_col = _find_col(col_map, ["product_smiles", "product", "생성물"])
    yield_col = _find_col(col_map, ["yield_pct", "yield", "output", "수율"])

    if prod_col is None or yield_col is None or (r_all_col is None and r1_col is None):
        raise ValueError(
            "필수 컬럼을 찾지 못했습니다. (필요: reactants 또는 reactant_1, product_smiles, yield_pct)"
        )

    cat_col = _find_col(col_map, ["catalyst", "촉매"])
    lig_col = _find_col(col_map, ["ligand", "리간드"])
    base_col = _find_col(col_map, ["base", "염기"])
    solv_col = _find_col(col_map, ["solvent", "용매"])
    add_col = _find_col(col_map, ["additive", "첨가제"])
    temp_col = _find_col(col_map, ["temperature_c", "temperature", "temp", "온도"])
    time_col = _find_col(col_map, ["time_h", "time", "시간"])
    cls_col = _find_col(col_map, ["reaction_class", "class", "반응종류"])
    notes_col = _find_col(col_map, ["notes", "memo", "메모"])

    imported = 0
    skipped = 0
    errors: list[str] = []

    for idx, row in df.iterrows():
        reactants: list[str] = []
        if r_all_col is not None:
            reactants.extend(_split_smiles_cell(row[r_all_col]))
        if r1_col is not None:
            reactants.extend(_split_smiles_cell(row[r1_col]))
        if r2_col is not None:
            reactants.extend(_split_smiles_cell(row[r2_col]))

        prod_raw = "" if pd.isna(row[prod_col]) else str(row[prod_col]).strip()
        y_val = _parse_float(row[yield_col])

        if not reactants or not prod_raw or y_val is None:
            skipped += 1
            errors.append(f"Row {idx + 2}: 필수 값 누락 (reactants/product/yield)")
            continue

        y_val = max(0.0, min(100.0, y_val))
        cond = ReactionConditions(
            catalyst=_split_smiles_cell(row[cat_col]) if cat_col else [],
            ligand=_split_smiles_cell(row[lig_col]) if lig_col else [],
            base=_split_smiles_cell(row[base_col]) if base_col else [],
            solvent=_split_smiles_cell(row[solv_col]) if solv_col else [],
            additive=_split_smiles_cell(row[add_col]) if add_col else [],
            temperature_c=_parse_float(row[temp_col]) if temp_col else None,
            time_h=_parse_float(row[time_col]) if time_col else None,
        )
        rxn_cls = str(row[cls_col]).strip() if (cls_col and not pd.isna(row[cls_col])) else "general_organic"
        notes = str(row[notes_col]).strip() if (notes_col and not pd.isna(row[notes_col])) else ""

        try:
            store.add(
                reactants=reactants,
                product_smiles=prod_raw,
                actual_yield_pct=y_val,
                conditions=cond,
                reaction_class=rxn_cls or "general_organic",
                notes=notes,
            )
            imported += 1
        except ValueError as exc:
            skipped += 1
            errors.append(f"Row {idx + 2}: {exc}")

    return {
        "imported": imported,
        "skipped": skipped,
        "errors": errors[:10],
        "summary": store.summary(),
    }


def import_bytes_to_feedback(
    content: bytes,
    filename: str,
    store: FeedbackStore,
) -> dict[str, object]:
    """Parse uploaded CSV or Excel bytes and import into `FeedbackStore`."""
    suffix = Path(filename).suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(io.BytesIO(content))
    else:
        df = pd.read_csv(io.BytesIO(content))
    return import_dataframe_to_feedback(df, store)
