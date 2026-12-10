"""RDKit 2D molecular structure SVG rendering utilities."""

from __future__ import annotations

from typing import Optional
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


def smiles_to_svg(
    smiles: str,
    width: int = 280,
    height: int = 200,
    transparent: bool = True,
) -> Optional[str]:
    """Render a SMILES string to a clean 2D SVG string using RDKit."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.padding = 0.12
    opts.bondLineWidth = 1.8
    if transparent:
        opts.clearBackground = False

    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()
