"""Feature groups and preprocessing.

Groups exist so explanations are readable ("timing behaviour pushed this to attack") and
so SHAP is less unstable on correlated columns.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

DEFAULT_GROUP_RULES = {  # ordered, first match wins; unmatched columns land in 'volume'
    "flags": r"flag",
    "window": r"init_win",
    "ports_protocol": r"dst_port|^protocol$|destination_port",
    "timing": r"duration|iat|active|idle|_s$",
    "volume": r".*",
}


def feature_groups(feats: list[str], rules: dict[str, str] | None = None) -> dict[str, list[str]]:
    rules = rules or DEFAULT_GROUP_RULES
    groups: dict[str, list[str]] = {g: [] for g in rules}
    for f in feats:
        for g, pat in rules.items():
            if re.search(pat, f):
                groups[g].append(f)
                break
    return {g: cols for g, cols in groups.items() if cols}


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


class Preprocessor:
    """Median-impute everywhere; optionally signed-log1p and standardise (for LR and MLPs).

    Fit on training rows only. Trees get raw values, linear and neural models get 'linear'.
    """

    def __init__(self, feats: list[str], mode: str = "tree"):
        if mode not in ("tree", "linear"):
            raise ValueError(mode)
        self.feats, self.mode = list(feats), mode

    def _prep(self, df: pd.DataFrame) -> np.ndarray:
        x = np.array(df[self.feats].to_numpy(dtype="float64", na_value=np.nan), dtype="float64", copy=True)
        x[~np.isfinite(x)] = np.nan
        return x

    def fit(self, df: pd.DataFrame) -> Preprocessor:
        x = self._prep(df)
        self.median_ = np.nan_to_num(np.nanmedian(x, axis=0), nan=0.0)
        if self.mode == "linear":
            z = signed_log1p(np.where(np.isnan(x), self.median_, x))
            self.mean_, self.std_ = z.mean(axis=0), z.std(axis=0)
            self.std_[self.std_ < 1e-9] = 1.0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x = self._prep(df)
        x = np.where(np.isnan(x), self.median_, x)
        if self.mode == "linear":
            x = (signed_log1p(x) - self.mean_) / self.std_
        return x.astype("float32")
