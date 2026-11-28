"""Input drift checks: PSI and a two-sample KS test per feature, rolled up per feature group."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .features import feature_groups


def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index. Rule of thumb: <0.1 stable, 0.1-0.25 shifting, >0.25 drifted."""
    e = np.asarray(expected, dtype="float64")
    a = np.asarray(actual, dtype="float64")
    e, a = e[np.isfinite(e)], a[np.isfinite(a)]
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e) + eps
    pa = np.histogram(a, edges)[0] / len(a) + eps
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, feats: list[str],
                 psi_alert: float = 0.25, ks_alpha: float = 0.001, max_rows: int = 50_000) -> dict:
    """Per-feature table plus a summary. KS on large samples flags tiny shifts, so PSI drives the alert."""
    ref = reference[feats].sample(min(len(reference), max_rows), random_state=0)
    cur = current[feats].sample(min(len(current), max_rows), random_state=0)
    rows = []
    for f in feats:
        r, c = ref[f].to_numpy(dtype="float64"), cur[f].to_numpy(dtype="float64")
        rf, cf = r[np.isfinite(r)], c[np.isfinite(c)]
        p = ks_2samp(rf, cf).pvalue if len(rf) > 1 and len(cf) > 1 else float("nan")
        rows.append({"feature": f, "psi": psi(r, c), "ks_p": p})
    table = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    groups = feature_groups(feats)
    by_group = {g: float(table.loc[table["feature"].isin(cols), "psi"].max()) for g, cols in groups.items()}
    drifted = table.loc[table["psi"] > psi_alert, "feature"].tolist()
    return {"table": table, "max_psi_by_group": by_group, "drifted_features": drifted,
            "alert": bool(drifted), "psi_alert": psi_alert}
