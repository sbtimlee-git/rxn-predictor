"""Download public HTE reaction datasets (Buchwald-Hartwig & Suzuki-Miyaura)."""

from __future__ import annotations

from pathlib import Path
import requests

# Official public datasets mirrored in IBM rxn4chemistry/rxn_yields (MIT license)
PUBLIC_DATASETS: dict[str, dict[str, str]] = {
    "buchwald_hartwig": {
        "filename": "buchwald_hartwig_ahneman.xlsx",
        "url": "https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/master/data/Buchwald-Hartwig/Dreher_and_Doyle_input_data.xlsx",
        "description": "Ahneman et al. (Science 2018) Buchwald-Hartwig HTE dataset (3,955 reactions)",
    },
    "suzuki_miyaura": {
        "filename": "suzuki_miyaura_perera.xlsx",
        "url": "https://raw.githubusercontent.com/rxn4chemistry/rxn_yields/master/data/Suzuki-Miyaura/aap9112_Data_File_S1.xlsx",
        "description": "Perera et al. (Science 2018) Suzuki-Miyaura HTE dataset (5,760 reactions)",
    },
}


def download_dataset(
    name: str,
    raw_dir: Path,
    force: bool = False,
    timeout: int = 30,
) -> Path:
    """Download a public dataset by key into `raw_dir`."""
    if name not in PUBLIC_DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(PUBLIC_DATASETS)}")

    meta = PUBLIC_DATASETS[name]
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / meta["filename"]

    if target.exists() and not force:
        return target

    resp = requests.get(meta["url"], timeout=timeout)
    resp.raise_for_status()
    target.write_bytes(resp.content)
    return target


def download_all(raw_dir: Path, force: bool = False) -> dict[str, Path]:
    """Download all configured public starter datasets."""
    paths: dict[str, Path] = {}
    for name in PUBLIC_DATASETS:
        paths[name] = download_dataset(name, raw_dir=raw_dir, force=force)
    return paths
