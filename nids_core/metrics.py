"""Metrics that follow the project's headline: what an analyst experiences under a budget.

Credible on this lab data: false alerts per benign hour.
Optimistic on this lab data: recall on attack windows (few attacker IPs). Report both,
with cluster-bootstrap intervals, and say which is which.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def budget_threshold(benign_scores, benign_hours: float, alerts_per_hour: float) -> float:
    """Threshold t such that `score > t` raises at most alerts_per_hour * benign_hours alerts.

    Fit on a benign VALIDATION set, then apply unchanged to test data.
    """
    s = np.sort(np.asarray(benign_scores, dtype="float64"))[::-1]
    k = int(np.floor(alerts_per_hour * benign_hours))
    return -np.inf if k >= len(s) else float(s[k])


def alerts_per_hour(scores, threshold: float, hours: float) -> float:
    return float((np.asarray(scores, dtype="float64") > threshold).sum() / hours)


def recall_at_threshold(pos_scores, threshold: float) -> float:
    p = np.asarray(pos_scores, dtype="float64")
    return float("nan") if len(p) == 0 else float((p > threshold).mean())


def time_to_first_alert(
    windows: pd.DataFrame, score_col: str, threshold: float,
    episode_col: str = "episode", start_col: str = "window_start", label_col: str = "is_attack_window",
) -> pd.Series:
    """Minutes from an attack episode's first attack window to its first alert (NaN = missed)."""
    pos = windows[windows[label_col]]
    first_attack = pos.groupby(episode_col)[start_col].min()
    first_alert = pos[pos[score_col] > threshold].groupby(episode_col)[start_col].min()
    delay = (first_alert - first_attack).dt.total_seconds() / 60.0
    return delay.reindex(first_attack.index)


def expected_calibration_error(y_true, p, n_bins: int = 15) -> float:
    """Binary ECE with equal-width bins."""
    y, p = np.asarray(y_true, dtype="float64"), np.asarray(p, dtype="float64")
    edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    b = np.digitize(p, edges)
    ece = 0.0
    for i in range(n_bins):
        m = b == i
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def cluster_bootstrap_ci(values, groups=None, stat=np.mean, n_boot: int = 1000,
                         alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(estimate, low, high). With groups, resamples whole groups (episodes).

    Windows inside one attack episode are correlated, so a plain bootstrap would give
    intervals that are far too narrow.
    """
    v = np.asarray(values, dtype="float64")
    rng = np.random.default_rng(seed)
    if groups is None:
        parts = [v[[i]] for i in range(len(v))]
    else:
        g = np.asarray(groups)
        parts = [v[g == u] for u in pd.unique(g)]
    est = float(stat(v)) if len(v) else float("nan")
    if len(parts) < 2:
        return est, float("nan"), float("nan")
    boots = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(parts), len(parts))
        boots[i] = stat(np.concatenate([parts[j] for j in pick]))
    lo, hi = np.nanquantile(boots, [alpha / 2, 1 - alpha / 2])
    return est, float(lo), float(hi)
