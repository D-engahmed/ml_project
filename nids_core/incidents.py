"""Turn per-flow scores into per-(host, time window) incidents.

IP columns are used for grouping only. They must never become model features: in the
corrected CIC-IDS2017 the ground truth itself is defined by (source IP, time interval).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def noisy_or(p, floor: float = 0.0) -> float:
    """P(at least one flow is malicious) if flows were independent.

    Known weakness: it grows with flow count, so a busy benign host with thousands of
    tiny probabilities saturates towards 1. Probabilities below `floor` are ignored to
    limit that. Compare against top-k mean before trusting it.
    """
    p = np.asarray(p, dtype="float64")
    p = np.where(p >= floor, p, 0.0)
    p = np.clip(p, 0.0, 1.0 - 1e-12)
    return float(1.0 - np.exp(np.log1p(-p).sum()))


def build_windows(
    df: pd.DataFrame,
    score_col: str,
    window: str = "5min",
    key: str = "src_ip",
    threshold: float = 0.5,
    floor: float = 0.05,
    min_attack_flows: int = 3,
    min_attack_frac: float = 0.2,
    ts_col: str = "timestamp",
    dst_ip_col: str = "dst_ip",
    dst_port_col: str = "dst_port",
    attack_col: str = "is_attack",
    family_col: str = "family",
    episode_col: str | None = "episode",
) -> pd.DataFrame:
    """One row per (key, window). Vectorised: no per-group Python loops over benign data."""
    d = df[[c for c in {key, ts_col, dst_ip_col, dst_port_col, score_col, attack_col, family_col, episode_col}
            if c is not None and c in df.columns]].copy()
    d["window_start"] = pd.to_datetime(d[ts_col]).dt.floor(window)
    keys = [key, "window_start"]
    s = d[score_col].astype("float64")
    d["_flag"] = (s >= threshold).astype("int64")
    d["_log_q"] = np.log1p(-np.clip(np.where(s >= floor, s, 0.0), 0.0, 1.0 - 1e-12))
    d["_atk"] = d[attack_col].astype("int64")

    g = d.groupby(keys, sort=False)
    out = g.agg(
        n_flows=(score_col, "size"),
        mean_score=(score_col, "mean"),
        max_score=(score_col, "max"),
        n_flagged=("_flag", "sum"),
        n_attack=("_atk", "sum"),
        log_q=("_log_q", "sum"),
        unique_dst_ips=(dst_ip_col, "nunique"),
        unique_dst_ports=(dst_port_col, "nunique"),
    )
    out["noisy_or"] = 1.0 - np.exp(out.pop("log_q"))
    out["frac_flagged"] = out["n_flagged"] / out["n_flows"]

    top3 = (d.sort_values(score_col, ascending=False).groupby(keys, sort=False).head(3)
            .groupby(keys, sort=False)[score_col].mean())
    out["top3_mean"] = top3

    pc = d.groupby(keys + [dst_port_col], sort=False).size().rename("c").reset_index()
    pc["p"] = pc["c"] / pc.groupby(keys, sort=False)["c"].transform("sum")
    pc["h"] = -pc["p"] * np.log2(pc["p"])
    out["port_entropy"] = pc.groupby(keys, sort=False)["h"].sum()

    out["is_attack_window"] = (out["n_attack"] >= min_attack_flows) & (
        out["n_attack"] / out["n_flows"] >= min_attack_frac)

    atk = d[d["_atk"] == 1]
    if len(atk):
        out["family"] = atk.groupby(keys, sort=False)[family_col].agg(lambda x: x.mode().iat[0])
        if episode_col and episode_col in atk.columns:
            out["episode"] = atk.groupby(keys, sort=False)[episode_col].first()
    return out.reset_index()
