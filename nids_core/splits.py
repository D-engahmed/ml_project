"""Leakage-aware splits.

Flows from one attack session are near-duplicates, so any split that separates them
inflates every model. We group flows into episodes and split by episode.
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def assign_episodes(
    families: pd.Series | np.ndarray,
    timestamps: pd.Series | np.ndarray,
    gap_minutes: float = 30,
    benign_block_minutes: float = 60,
    benign_label: str = "BENIGN",
) -> np.ndarray:
    """Integer episode id per row.

    Attack flows: a new episode starts when the gap to the previous flow of the same
    family exceeds gap_minutes. Benign flows: fixed time blocks.
    """
    fam = np.asarray(families)
    ts = pd.to_datetime(pd.Series(np.asarray(timestamps)), errors="coerce")
    if ts.isna().any():
        raise ValueError("timestamps contain NaT; drop or fix them before assigning episodes")
    t_ns = ts.to_numpy(dtype="datetime64[ns]")
    episode = np.full(len(fam), -1, dtype=np.int64)
    next_id = 0
    for f in pd.unique(fam):
        idx = np.flatnonzero(fam == f)
        order = np.argsort(t_ns[idx], kind="stable")
        idx, t = idx[order], t_ns[idx][order]
        if f == benign_label:
            minutes = t.astype("datetime64[m]").astype("int64")
            _, local = np.unique(minutes // int(benign_block_minutes), return_inverse=True)
        else:
            gaps = np.diff(t).astype("timedelta64[s]").astype("float64") > gap_minutes * 60
            local = np.cumsum(np.concatenate([[False], gaps]))
        episode[idx] = next_id + local
        next_id += int(local.max()) + 1
    return episode


def episode_counts(families, episodes) -> pd.Series:
    """Number of distinct episodes per family. Families with few episodes cannot be split."""
    return pd.Series(np.asarray(episodes)).groupby(np.asarray(families)).nunique().sort_values()


def grouped_kfold(families, episodes, n_splits: int = 5, seed: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Stratified-by-family K-fold in which an episode never straddles train and test."""
    from sklearn.model_selection import StratifiedGroupKFold

    fam = np.asarray(families)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    yield from sgkf.split(np.zeros(len(fam)), fam, groups=np.asarray(episodes))


def leave_one_family_out(
    families,
    episodes,
    holdout: str,
    benign_label: str = "BENIGN",
    benign_test_frac: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Train without the held-out attack family; test on it plus unseen benign episodes.

    Carve a separate benign validation set from the training indices (by episode) before
    choosing an alert threshold, or the threshold will be tuned on test data.
    """
    fam, ep = np.asarray(families), np.asarray(episodes)
    if holdout == benign_label or holdout not in set(fam):
        raise ValueError(f"cannot hold out {holdout!r}")
    benign_eps = np.unique(ep[fam == benign_label])
    k = max(1, int(round(benign_test_frac * len(benign_eps))))
    test_eps = np.random.default_rng(seed).choice(benign_eps, size=k, replace=False)
    test_benign = (fam == benign_label) & np.isin(ep, test_eps)
    held = fam == holdout
    return np.flatnonzero(~held & ~test_benign), np.flatnonzero(held | test_benign)
