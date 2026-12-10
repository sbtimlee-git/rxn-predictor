"""CLI script to download and preprocess public starter datasets into Parquet."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from rxn_predictor.datasets.download import download_all
from rxn_predictor.datasets.preprocess import (
    preprocess_buchwald_hartwig,
    preprocess_suzuki_miyaura,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    print("1. Downloading public HTE datasets...")
    paths = download_all(raw_dir)

    print("2. Preprocessing Buchwald-Hartwig (Ahneman et al.)...")
    bh_df = preprocess_buchwald_hartwig(paths["buchwald_hartwig"])
    bh_out = proc_dir / "buchwald_hartwig.parquet"
    bh_df.to_parquet(bh_out, index=False)
    print(f"   Saved {len(bh_df):,} reactions -> {bh_out}")

    print("3. Preprocessing Suzuki-Miyaura (Perera et al.)...")
    suz_df = preprocess_suzuki_miyaura(paths["suzuki_miyaura"])
    suz_out = proc_dir / "suzuki_miyaura.parquet"
    suz_df.to_parquet(suz_out, index=False)
    print(f"   Saved {len(suz_df):,} reactions -> {suz_out}")

    combined = pd.concat([bh_df, suz_df], ignore_index=True)
    comb_out = proc_dir / "combined_starter.parquet"
    combined.to_parquet(comb_out, index=False)
    print(f"4. Saved combined dataset ({len(combined):,} reactions) -> {comb_out}")


if __name__ == "__main__":
    main()
