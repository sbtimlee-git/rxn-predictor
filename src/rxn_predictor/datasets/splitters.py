"""Leakage-free dataset splitters: Scaffold split, Out-of-Condition split, and Random split."""

from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(
    df: pd.DataFrame,
    group_col: str,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame ensuring no group (e.g. scaffold or ligand) appears in both train and test."""
    rng = np.random.default_rng(seed)
    groups = df[group_col].unique().tolist()
    rng.shuffle(groups)

    target_test = int(len(df) * test_size)
    test_groups: set = set()
    test_count = 0

    for g in groups:
        g_size = int((df[group_col] == g).sum())
        if test_count + g_size <= target_test or not test_groups:
            test_groups.add(g)
            test_count += g_size
        if test_count >= target_test:
            break

    is_test = df[group_col].isin(test_groups)
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)


def scaffold_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by Bemis-Murcko scaffold to evaluate generalization to unseen substrates."""
    return group_split(df, group_col="scaffold", test_size=test_size, seed=seed)


def condition_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by condition group (e.g. ligand) to evaluate generalization to unseen conditions."""
    return group_split(df, group_col="condition_group", test_size=test_size, seed=seed)


def random_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standard random split (useful as upper-bound reference alongside scaffold/condition splits)."""
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    split_idx = int(len(shuffled) * (1.0 - test_size))
    return shuffled.iloc[:split_idx].reset_index(drop=True), shuffled.iloc[split_idx:].reset_index(drop=True)
