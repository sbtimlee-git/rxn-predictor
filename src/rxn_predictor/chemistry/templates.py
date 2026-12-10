"""Reaction SMARTS templates for starter reaction classes (Suzuki-Miyaura & Buchwald-Hartwig).

These templates serve two roles:
1. Stage 1 rule-based baseline forward product prediction (before Transformer fine-tuning).
2. Automatic reaction-class tagging and chemical sanity checking.
"""

from __future__ import annotations

from dataclasses import dataclass
from rdkit import Chem
from rdkit.Chem import AllChem

from rxn_predictor.chemistry.standardize import canonicalize_smiles


@dataclass(frozen=True)
class ReactionTemplate:
    name: str
    reaction_class: str
    smarts: str
    priority: float = 1.0


# Ordered by chemical selectivity priority (e.g., I > Br > Cl > OTf)
STARTER_TEMPLATES: list[ReactionTemplate] = [
    # --- Suzuki-Miyaura Cross-Coupling ---
    ReactionTemplate(
        name="suzuki_aryl_iodide",
        reaction_class="suzuki_miyaura",
        smarts="[c:1][I].[c,C:2][B]([O])[O]>>[c:1][c,C:2]",
        priority=1.0,
    ),
    ReactionTemplate(
        name="suzuki_aryl_bromide",
        reaction_class="suzuki_miyaura",
        smarts="[c:1][Br].[c,C:2][B]([O])[O]>>[c:1][c,C:2]",
        priority=0.95,
    ),
    ReactionTemplate(
        name="suzuki_aryl_chloride",
        reaction_class="suzuki_miyaura",
        smarts="[c:1][Cl].[c,C:2][B]([O])[O]>>[c:1][c,C:2]",
        priority=0.85,
    ),
    ReactionTemplate(
        name="suzuki_aryl_triflate",
        reaction_class="suzuki_miyaura",
        smarts="[c:1][O][S](=O)(=O)[C]([F])([F])[F].[c,C:2][B]([O])[O]>>[c:1][c,C:2]",
        priority=0.88,
    ),
    ReactionTemplate(
        name="suzuki_trifluoroborate",
        reaction_class="suzuki_miyaura",
        smarts="[c:1][Br,I,Cl].[c,C:2][B-]([F])([F])[F]>>[c:1][c,C:2]",
        priority=0.90,
    ),
    # --- Buchwald-Hartwig Amination ---
    ReactionTemplate(
        name="buchwald_aryl_iodide_amine",
        reaction_class="buchwald_hartwig",
        smarts="[c:1][I].[NX3;H2,H1;!$(NC=O):2]>>[c:1][N:2]",
        priority=1.0,
    ),
    ReactionTemplate(
        name="buchwald_aryl_bromide_amine",
        reaction_class="buchwald_hartwig",
        smarts="[c:1][Br].[NX3;H2,H1;!$(NC=O):2]>>[c:1][N:2]",
        priority=0.95,
    ),
    ReactionTemplate(
        name="buchwald_aryl_chloride_amine",
        reaction_class="buchwald_hartwig",
        smarts="[c:1][Cl].[NX3;H2,H1;!$(NC=O):2]>>[c:1][N:2]",
        priority=0.85,
    ),
    ReactionTemplate(
        name="buchwald_aryl_triflate_amine",
        reaction_class="buchwald_hartwig",
        smarts="[c:1][O][S](=O)(=O)[C]([F])([F])[F].[NX3;H2,H1;!$(NC=O):2]>>[c:1][N:2]",
        priority=0.88,
    ),
]


def apply_template(
    template: ReactionTemplate,
    reactant_smiles: list[str],
) -> list[str]:
    """Apply a bimolecular RDKit reaction SMARTS template to a list of reactant SMILES.

    Tries all ordered pairs of reactants so reactant order does not matter.
    Returns deduplicated canonical product SMILES.
    """
    mols = [Chem.MolFromSmiles(s) for s in reactant_smiles]
    mols = [m for m in mols if m is not None]
    if len(mols) < 2:
        return []

    rxn = AllChem.ReactionFromSmarts(template.smarts)
    products: set[str] = set()

    for i in range(len(mols)):
        for j in range(len(mols)):
            if i == j:
                continue
            try:
                ps = rxn.RunReactants((mols[i], mols[j]))
            except Exception:
                continue
            for prod_tuple in ps:
                for p in prod_tuple:
                    try:
                        Chem.SanitizeMol(p)
                        can = canonicalize_smiles(Chem.MolToSmiles(p))
                        if can:
                            products.add(can)
                    except Exception:
                        continue

    return sorted(products)
