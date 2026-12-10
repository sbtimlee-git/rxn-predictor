"""Exact SMILES lookup tables for Perera et al. (Science 2018) Suzuki-Miyaura HTE dataset."""

from __future__ import annotations

# Reactant 1: 6-substituted quinoline derivatives
REACTANT1_SMILES: dict[str, str] = {
    "6-chloroquinoline": "Clc1ccc2ncccc2c1",
    "6-Bromoquinoline": "Brc1ccc2ncccc2c1",
    "6-Iodoquinoline": "Ic1ccc2ncccc2c1",
    "6-triflatequinoline": "O=S(=O)(Oc1ccc2ncccc2c1)C(F)(F)F",
    "6-quinoline-boronic acid hydrochloride": "OB(O)c1ccc2ncccc2c1.Cl",
    "6-Quinolineboronic acid pinacol ester": "CC1(C)OB(c2ccc3ncccc3c2)OC1(C)C",
    "Potassium quinoline-6-trifluoroborate": "[K+].F[B-](F)(F)c1ccc2ncccc2c1",
}

# Reactant 2: 1-(tetrahydro-2H-pyran-2-yl)-1H-indazol-4-yl coupling partners
REACTANT2_SMILES: dict[str, str] = {
    "2a, Boronic Acid": "OB(O)c1cccc2c1cnn2C1CCCCO1",
    "2b, Boronic Ester": "CC1(C)OB(c2cccc3c2cnn3C2CCCCO2)OC1(C)C",
    "2c, Trifluoroborate": "[K+].F[B-](F)(F)c1cccc2c1cnn2C1CCCCO1",
    "2d, Bromide": "Brc1cccc2c1cnn2C1CCCCO1",
}

# Coupled biaryl product: 6-(1-(tetrahydro-2H-pyran-2-yl)-1H-indazol-4-yl)quinoline
PRODUCT_SMILES: str = "c1ccc2c(c1)ccc(c2)-c1cccc2c1cnn2C1CCCCO1"

# Ligands
LIGAND_SMILES: dict[str, str] = {
    "P(tBu)3": "CC(C)(C)P(C(C)(C)C)C(C)(C)C",
    "P(Ph)3": "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    "AmPhos": "CC(C)(C)P(c1ccc(N(C)C)cc1)C(C)(C)C",
    "P(Cy)3": "C1CCC(P(C2CCCCC2)C2CCCCC2)CC1",
    "P(o-Tol)3": "Cc1ccccc1P(c1ccccc1C)c1ccccc1C",
    "CataCXium A": "CCCCP(C12CC3CC(CC(C3)C1)C2)C12CC3CC(CC(C3)C1)C2",
    "SPhos": "COc1cccc(OC)c1-c1ccccc1P(C1CCCCC1)C1CCCCC1",
    "dtbpf": "CC(C)(C)P(C(C)(C)C)[c-]1cccc1.CC(C)(C)P(C(C)(C)C)[c-]1cccc1.[Fe+2]",
    "XPhos": "CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1",
    "dppf": "c1ccc(P(c2ccccc2)[c-]2cccc2)cc1.c1ccc(P(c2ccccc2)[c-]2cccc2)cc1.[Fe+2]",
    "Xantphos": "CC1(C)c2cccc(P(c3ccccc3)c3ccccc3)c2Oc2c(P(c3ccccc3)c3ccccc3)cccc21",
}

# Bases / Reagents
REAGENT_SMILES: dict[str, str] = {
    "NaOH": "[Na+].[OH-]",
    "NaHCO3": "[Na+].O=C([O-])O",
    "CsF": "[Cs+].[F-]",
    "K3PO4": "[K+].[K+].[K+].O=P([O-])([O-])[O-]",
    "KOH": "[K+].[OH-]",
    "LiOtBu": "[Li+].CC(C)(C)[O-]",
    "Et3N": "CCN(CC)CC",
}

# Solvents
SOLVENT_SMILES: dict[str, str] = {
    "MeCN": "CC#N",
    "THF": "C1CCOC1",
    "THF_V2": "C1CCOC1",
    "DMF": "CN(C)C=O",
    "MeOH": "CO",
    "MeOH/H2O_V2 9:1": "CO.O",
}
