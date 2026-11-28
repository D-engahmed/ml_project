"""Feature grouping and mixed numeric/categorical preprocessing.

Preprocessing is fitted on training rows only. Numeric columns are median-imputed;
categorical columns are one-hot encoded with unknown categories safely ignored.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

DEFAULT_GROUP_RULES = {
    "flags": r"flag",
    "window": r"init_win",
    "ports_protocol": r"dst_port|^protocol$|destination_port|^proto$|^state$|^service$",
    "timing": r"duration|iat|active|idle|_s$",
    "volume": r".*",
}


def feature_groups(feats: list[str], rules: dict[str, str] | None = None) -> dict[str, list[str]]:
    rules = rules or DEFAULT_GROUP_RULES
    groups: dict[str, list[str]] = {group: [] for group in rules}
    for feature in feats:
        for group, pattern in rules.items():
            if re.search(pattern, feature):
                groups[group].append(feature)
                break
    return {group: columns for group, columns in groups.items() if columns}


def signed_log1p(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


class Preprocessor:
    """Fit imputation, scaling and categorical encoding on training data only."""

    def __init__(self, feats: list[str], mode: str = "tree"):
        if mode not in ("tree", "linear"):
            raise ValueError(mode)
        if not feats:
            raise ValueError("At least one model feature is required.")
        self.feats = list(feats)
        self.mode = mode

    def _validate_columns(self, df: pd.DataFrame) -> None:
        missing = [column for column in self.feats if column not in df.columns]
        if missing:
            raise ValueError(f"preprocessing input is missing model features: {missing}")

    def _numeric_frame(self, df: pd.DataFrame) -> np.ndarray:
        if not self.numeric_feats_:
            return np.empty((len(df), 0), dtype="float64")
        # Make an explicit writable copy; pandas 3 may expose read-only backing arrays.
        values = np.array(
            df[self.numeric_feats_].to_numpy(dtype="float64", na_value=np.nan),
            dtype="float64",
            copy=True,
        )
        values[~np.isfinite(values)] = np.nan
        return values

    def _categorical_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.categorical_feats_:
            return pd.DataFrame(index=df.index)
        return (
            df[self.categorical_feats_]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

    def fit(self, df: pd.DataFrame) -> Preprocessor:
        self._validate_columns(df)
        self.numeric_feats_ = [
            column for column in self.feats
            if pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column])
        ]
        self.categorical_feats_ = [column for column in self.feats if column not in self.numeric_feats_]

        x = self._numeric_frame(df)
        self.median_ = np.nan_to_num(np.nanmedian(x, axis=0), nan=0.0) if x.shape[1] else np.empty(0)
        if self.mode == "linear" and x.shape[1]:
            z = signed_log1p(np.where(np.isnan(x), self.median_, x))
            self.mean_, self.std_ = z.mean(axis=0), z.std(axis=0)
            self.std_[self.std_ < 1e-9] = 1.0

        self.encoder_ = None
        if self.categorical_feats_:
            self.encoder_ = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32,
            )
            self.encoder_.fit(self._categorical_frame(df))
        self.feature_names_out_ = list(self.numeric_feats_)
        if self.encoder_ is not None:
            self.feature_names_out_.extend(
                self.encoder_.get_feature_names_out(self.categorical_feats_).tolist()
            )
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        self._validate_columns(df)
        x = self._numeric_frame(df)
        if x.shape[1]:
            x = np.where(np.isnan(x), self.median_, x)
            if self.mode == "linear":
                x = (signed_log1p(x) - self.mean_) / self.std_

        parts = []
        if x.shape[1]:
            parts.append(x.astype("float32"))
        if self.encoder_ is not None:
            encoded = self.encoder_.transform(self._categorical_frame(df))
            parts.append(np.asarray(encoded, dtype="float32"))
        if not parts:
            raise ValueError("No numeric or categorical model features were available.")
        return np.concatenate(parts, axis=1)
