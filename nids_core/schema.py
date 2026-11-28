"""Column normalisation, label parsing and feature selection.

Dataset adapters map source headers into canonical metadata. Numeric and categorical
model inputs are selected explicitly from each dataset profile.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

META = {
    "flow_id", "src_ip", "dst_ip", "src_port", "timestamp", "end_timestamp",
    "label", "raw_label", "source_binary_label", "dataset_id", "attack_category",
    "attempted_category", "label_conflict",
}

ALIASES = {
    "flow id": "flow_id",
    "src ip": "src_ip",
    "source ip": "src_ip",
    "dst ip": "dst_ip",
    "destination ip": "dst_ip",
    "src port": "src_port",
    "source port": "src_port",
    "dst port": "dst_port",
    "destination port": "dst_port",
    "timestamp": "timestamp",
    "label": "label",
    "attempted category": "attempted_category",
}

_ATTEMPTED = re.compile(r"\s*-\s*attempted\s*$", re.IGNORECASE)
UNMAPPED = "UNMAPPED"


def snake(name: str) -> str:
    key = str(name).strip().lower()
    if key in ALIASES:
        return ALIASES[key]
    return re.sub(r"[^a-z0-9]+", "_", key).strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with snake_case columns; duplicates get a numeric suffix."""
    out = df.copy()
    seen: dict[str, int] = {}
    names = []
    for column in out.columns:
        normalized = snake(column)
        if normalized in seen:
            seen[normalized] += 1
            normalized = f"{normalized}_{seen[normalized]}"
        else:
            seen[normalized] = 0
        names.append(normalized)
    out.columns = names
    return out


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def parse_label(raw: object) -> tuple[str, bool]:
    """Split 'DoS Hulk - Attempted' into ('DoS Hulk', True)."""
    value = str(raw).strip()
    attempted = bool(_ATTEMPTED.search(value))
    return _ATTEMPTED.sub("", value).strip(), attempted


def label_to_family(base: str, rules: dict[str, list[str]]) -> str:
    low = base.strip().lower()
    for family, prefixes in rules.items():
        if any(low.startswith(prefix) for prefix in prefixes):
            return family
    return UNMAPPED


def add_label_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add base_label, attempted, family, is_attack. Applies attempted policy."""
    label_config = cfg["labels"]
    out = df.copy()
    unique_labels = pd.unique(out["label"].astype(str))
    mapping = {}
    for raw_label in unique_labels:
        base, attempted = parse_label(raw_label)
        mapping[raw_label] = (base, attempted, label_to_family(base, label_config["families"]))
    raw = out["label"].astype(str)
    out["base_label"] = raw.map(lambda value: mapping[value][0])
    out["attempted"] = raw.map(lambda value: mapping[value][1]).astype(bool)
    out["family"] = raw.map(lambda value: mapping[value][2])

    policy = label_config.get("attempted_policy", "drop")
    if policy == "drop":
        out = out.loc[~out["attempted"]].reset_index(drop=True)
    elif policy == "benign":
        out.loc[out["attempted"], "family"] = label_config["benign_label"]
    elif policy != "keep":
        raise ValueError(f"unknown attempted_policy: {policy}")

    # UNSW-NB15 has an independent binary target. Preserve its meaning even
    # when attack_cat is missing or unknown and the multiclass family is UNMAPPED.
    if "source_binary_label" in out.columns:
        binary = pd.to_numeric(out["source_binary_label"], errors="coerce")
        if binary.isna().any() or not binary.isin([0, 1]).all():
            raise ValueError("source_binary_label must contain only 0/1 values.")
        out["is_attack"] = binary.eq(1)
    else:
        out["is_attack"] = ~out["family"].isin([label_config["benign_label"], UNMAPPED])
    return out


def numeric_feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Numeric model inputs excluding identifiers, labels and derived metadata."""
    excluded = set(META) | set(cfg["columns"].get("exclude_features", []))
    excluded |= {"base_label", "attempted", "family", "is_attack", "episode", "is_duplicate"}
    return [
        column for column in df.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_bool_dtype(df[column])
    ]


def categorical_feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Categorical model inputs explicitly declared by the dataset profile."""
    configured = cfg.get("features", {}).get("categorical", [])
    excluded = set(META) | set(cfg["columns"].get("exclude_features", []))
    return [
        column for column in configured
        if column in df.columns and column not in excluded
        and not pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_bool_dtype(df[column])
    ]


def feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Return model inputs in deterministic order: numeric fields then categoricals."""
    return numeric_feature_columns(df, cfg) + categorical_feature_columns(df, cfg)


def coerce_numeric(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Convert text columns that are mostly numbers (e.g. 'Infinity' strings) to numeric."""
    excluded = set(META) | set(cfg["columns"].get("exclude_features", []))
    categorical = set(cfg.get("features", {}).get("categorical", []))
    out = df.copy()
    converted = []
    for column in out.columns:
        if column in excluded or column in categorical or pd.api.types.is_numeric_dtype(out[column]):
            continue
        numeric = pd.to_numeric(out[column], errors="coerce")
        if numeric.notna().mean() > 0.5:
            out[column] = numeric
            converted.append(column)
    return out, converted


def clean_features(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Numeric float32 frame with +/-inf replaced by NaN."""
    x = df[feats].astype("float32")
    return x.replace([np.inf, -np.inf], np.nan)
