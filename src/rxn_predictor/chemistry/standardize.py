"""RDKit-based chemical structure standardization, validation, and Reaction SMILES utilities."""

from __future__ import annotations

from typing import Optional
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold


def canonicalize_smiles(
    smiles: str,
    remove_atom_map: bool = True,
    keep_stereo: bool = True,
    largest_fragment_only: bool = False,
) -> Optional[str]:
    """Canonicalize a SMILES string using RDKit.

    Returns None if the SMILES cannot be parsed or sanitized.
    """
    if not smiles or not isinstance(smiles, str):
        return None
    smiles = smiles.strip()
    if not smiles:
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    if largest_fragment_only:
        lfc = rdMolStandardize.LargestFragmentChooser()
        mol = lfc.choose(mol)

    if remove_atom_map:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)

    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=keep_stereo)


def is_valid_smiles(smiles: str) -> bool:
    """Return True if SMILES parses into a valid RDKit molecule."""
    return canonicalize_smiles(smiles) is not None


def build_reaction_smiles(
    reactants: list[str],
    reagents: list[str] | None = None,
    products: list[str] | None = None,
    canonicalize: bool = True,
) -> str:
    """Assemble a standardized Reaction SMILES string: `reactants>reagents>products`."""
    reagents = reagents or []
    products = products or []

    def _fmt(smiles_list: list[str]) -> str:
        cleaned: list[str] = []
        for s in smiles_list:
            if not s:
                continue
            if canonicalize:
                c = canonicalize_smiles(s)
                if c:
                    cleaned.append(c)
            else:
                cleaned.append(s.strip())
        # Sort for canonical component order
        return ".".join(sorted(set(cleaned)))

    return f"{_fmt(reactants)}>{_fmt(reagents)}>{_fmt(products)}"


def get_murcko_scaffold(smiles: str, generic: bool = False) -> Optional[str]:
    """Compute Bemis-Murcko scaffold SMILES for scaffold-based data splitting."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if generic:
        scaffold = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    return Chem.MolToSmiles(scaffold, canonical=True)


def check_heavy_atom_conservation(
    reactants: list[str],
    product: str,
    reagents: list[str] | None = None,
) -> dict[str, int]:
    """Check whether all heavy element types in the product exist in reactants/reagents.

    Returns a dict of element symbols present in the product with count exceeding
    the total count available in reactants + reagents (empty dict = passes sanity check).
    """
    from collections import Counter

    def _count_elements(smiles_list: list[str]) -> Counter[str]:
        counts: Counter[str] = Counter()
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() > 1:
                    counts[atom.GetSymbol()] += 1
        return counts

    available = _count_elements(reactants + (reagents or []))
    prod_counts = _count_elements([product])
    excess = {
        elem: count - available[elem]
        for elem, count in prod_counts.items()
        if count > available[elem]
    }
    return excess
