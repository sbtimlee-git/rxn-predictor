"""Preprocess raw public HTE datasets into the universal reaction Parquet schema."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from rdkit import Chem

from rxn_predictor.chemistry.standardize import (
    build_reaction_smiles,
    canonicalize_smiles,
    get_murcko_scaffold,
)


def _generate_buchwald_product(aryl_halide_smi: str) -> str | None:
    """In Ahneman et al. (Science 2018), all aryl halides couple with 4-methylaniline (Cc1ccc(N)cc1)."""
    from rxn_predictor.chemistry.templates import STARTER_TEMPLATES, apply_template

    amine = "Cc1ccc(N)cc1"
    for tmpl in STARTER_TEMPLATES:
        if tmpl.reaction_class != "buchwald_hartwig":
            continue
        prods = apply_template(tmpl, [aryl_halide_smi, amine])
        if prods:
            return prods[0]
    return None


def preprocess_buchwald_hartwig(data_path: Path) -> pd.DataFrame:
    """Convert Ahneman et al. Buchwald-Hartwig Excel/CSV into universal schema DataFrame.

    Expected columns: Ligand, Additive, Base, Aryl halide, Output (yield %)
    Fixed components in the original HTE screen:
      - Amine reactant: 4-methylaniline (Cc1ccc(N)cc1)
      - Catalyst precursor: Pd(OAc)2 / Pd precatalyst (encoded via ligand + Pd)
      - Solvent: DMSO (CS(C)=O)
    """
    if data_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)

    # Normalize column names flexibly
    col_map = {c.strip().lower(): c for c in df.columns}
    ligand_col = col_map.get("ligand")
    additive_col = col_map.get("additive")
    base_col = col_map.get("base")
    aryl_col = col_map.get("aryl halide")
    output_col = col_map.get("output")

    if not all([ligand_col, additive_col, base_col, aryl_col, output_col]):
        raise ValueError(f"Unexpected columns in Buchwald-Hartwig CSV: {list(df.columns)}")

    amine_smi = canonicalize_smiles("Cc1ccc(N)cc1")
    solvent_smi = canonicalize_smiles("CS(C)=O")  # DMSO
    catalyst_smi = canonicalize_smiles("CC(=O)O[Pd]OC(C)=O")  # Pd(OAc)2

    # Cache product generation per unique aryl halide
    unique_halides = df[aryl_col].dropna().unique()
    prod_cache: dict[str, str | None] = {}
    for h in unique_halides:
        ch = canonicalize_smiles(str(h))
        prod_cache[str(h)] = _generate_buchwald_product(ch) if ch else None

    records: list[dict] = []
    for idx, row in df.iterrows():
        aryl_can = canonicalize_smiles(str(row[aryl_col]))
        ligand_can = canonicalize_smiles(str(row[ligand_col]))
        base_can = canonicalize_smiles(str(row[base_col]))
        additive_can = canonicalize_smiles(str(row[additive_col]))
        prod_can = prod_cache.get(str(row[aryl_col]))

        if not (aryl_can and prod_can):
            continue

        reactants = [aryl_can, amine_smi]
        reagents = [r for r in [catalyst_smi, ligand_can, base_can, additive_can, solvent_smi] if r]
        rxn_smi = build_reaction_smiles(reactants, reagents=reagents, products=[prod_can], canonicalize=False)

        yield_val = float(row[output_col])
        yield_val = max(0.0, min(100.0, yield_val))

        records.append(
            {
                "reaction_id": f"bh_{idx:05d}",
                "reaction_class": "buchwald_hartwig",
                "reactants": reactants,
                "catalyst": [catalyst_smi] if catalyst_smi else [],
                "ligand": [ligand_can] if ligand_can else [],
                "base": [base_can] if base_can else [],
                "solvent": [solvent_smi] if solvent_smi else [],
                "additive": [additive_can] if additive_can else [],
                "temperature_c": 60.0,
                "time_h": 16.0,
                "product_smiles": prod_can,
                "yield_pct": yield_val,
                "reaction_smiles": rxn_smi,
                "scaffold": get_murcko_scaffold(aryl_can) or aryl_can,
                "condition_group": ligand_can or "none",
                "source": "ahneman_science_2018",
            }
        )

    return pd.DataFrame(records)


def preprocess_suzuki_miyaura(xlsx_path: Path) -> pd.DataFrame:
    """Convert Perera et al. Suzuki-Miyaura Excel file into universal schema DataFrame."""
    df = pd.read_excel(xlsx_path)

    # Identify SMILES columns from Perera et al. S1 format
    # Columns typically include Reactant_1_Name, Reactant_1_Short_Hand, Reactant_2_Name,
    # Catalyst_1_Short_Hand, Ligand_Short_Hand, Reagent_1_Short_Hand, Solvent_1_Short_Hand, Product_Yield_PCT_Area_UV
    # Or SMILES columns directly if present. Let's inspect and map known reagents if needed.
    cols = list(df.columns)
    yield_col = next((c for c in cols if "yield" in c.lower()), None)
    if yield_col is None:
        raise ValueError(f"Could not find yield column in Suzuki file: {cols}")

    # Fixed product for Perera et al. Suzuki HTE screen:
    # 6-chloro-1-methyl-1H-indazole + 2-methyl-1-phenyl-1H-pyrrole-boron -> coupled biaryl
    # Specifically, Reactant 1 = 6-bromo/chloro/triflate/etc. quinoline + Reactant 2 = indazole boronic acid/ester
    # Product SMILES in Perera et al. (Science 2018): Cc1ccc2c(cnn2C2CCCCO2)c1-c1ccc2ncccc2c1
    # We keep a flexible mapper for standard Perera et al. columns.
    from rxn_predictor.datasets.suzuki_lookup import (
        REACTANT1_SMILES,
        REACTANT2_SMILES,
        LIGAND_SMILES,
        REAGENT_SMILES,
        SOLVENT_SMILES,
        PRODUCT_SMILES,
    )

    product_can = canonicalize_smiles(PRODUCT_SMILES)
    catalyst_can = canonicalize_smiles("CC(=O)O[Pd]OC(C)=O")

    records: list[dict] = []
    for idx, row in df.iterrows():
        r1_key = str(row.get("Reactant_1_Name", "")).strip()
        r2_key = str(row.get("Reactant_2_Name", "")).strip()
        lig_key = str(row.get("Ligand_Short_Hand", "")).strip()
        base_key = str(row.get("Reagent_1_Short_Hand", "")).strip()
        solv_key = str(row.get("Solvent_1_Short_Hand", "")).strip()

        r1 = canonicalize_smiles(REACTANT1_SMILES.get(r1_key, ""))
        r2 = canonicalize_smiles(REACTANT2_SMILES.get(r2_key, ""))
        lig = canonicalize_smiles(LIGAND_SMILES.get(lig_key, ""))
        base = canonicalize_smiles(REAGENT_SMILES.get(base_key, ""))
        solv = canonicalize_smiles(SOLVENT_SMILES.get(solv_key, ""))

        if not (r1 and r2 and product_can):
            continue

        raw_y = row[yield_col]
        if pd.isna(raw_y):
            continue
        yield_val = max(0.0, min(100.0, float(raw_y)))

        reactants = [r1, r2]
        reagents = [x for x in [catalyst_can, lig, base, solv] if x]
        rxn_smi = build_reaction_smiles(reactants, reagents=reagents, products=[product_can], canonicalize=False)

        records.append(
            {
                "reaction_id": f"suz_{idx:05d}",
                "reaction_class": "suzuki_miyaura",
                "reactants": reactants,
                "catalyst": [catalyst_can] if catalyst_can else [],
                "ligand": [lig] if lig else [],
                "base": [base] if base else [],
                "solvent": [solv] if solv else [],
                "additive": [],
                "temperature_c": 100.0,
                "time_h": 1.0,
                "product_smiles": product_can,
                "yield_pct": yield_val,
                "reaction_smiles": rxn_smi,
                "scaffold": get_murcko_scaffold(r1) or r1,
                "condition_group": lig or "none",
                "source": "perera_science_2018",
            }
        )

    return pd.DataFrame(records)
