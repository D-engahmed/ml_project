"""Column normalisation, label parsing and family mapping.

The corrected CIC-IDS2017 CSVs use 'Src IP' / 'Dst IP' / 'Flow ID' / 'Timestamp' /
'Label' / 'Attempted Category'. The original CSVs use ' Source IP' /
' Destination IP' with leading spaces. Dataset-specific adapters map source
headers into this canonical metadata vocabulary before model preprocessing.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

META = {
    "flow_id", "src_ip", "dst_ip", "src_port", "timestamp", "end_timestamp",
    "label", "raw_label", "dataset_id", "attack_category", "attempted_category",
    "label_conflict",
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
    for c in out.columns:
        s = snake(c)
        if s in seen:
            seen[s] += 1
            s = f"{s}_{seen[s]}"
        else:
            seen[s] = 0
        names.append(s)
    out.columns = names
    return out


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def parse_label(raw: object) -> tuple[str, bool]:
    """Split 'DoS Hulk - Attempted' into ('DoS Hulk', True)."""
    s = str(raw).strip()
    attempted = bool(_ATTEMPTED.search(s))
    return _ATTEMPTED.sub("", s).strip(), attempted


def label_to_family(base: str, rules: dict[str, list[str]]) -> str:
    low = base.strip().lower()
    for family, prefixes in rules.items():
        if any(low.startswith(p) for p in prefixes):
            return family
    return UNMAPPED


def add_label_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add base_label, attempted, family, is_attack. Applies the attempted policy.

    Works on unique raw labels, so it stays fast on millions of rows.
    """
    lab = cfg["labels"]
    out = df.copy()
    uniq = pd.unique(out["label"].astype(str))
    table = {}
    for raw in uniq:
        base, attempted = parse_label(raw)
        table[raw] = (base, attempted, label_to_family(base, lab["families"]))
    raw = out["label"].astype(str)
    out["base_label"] = raw.map(lambda r: table[r][0])
    out["attempted"] = raw.map(lambda r: table[r][1]).astype(bool)
    out["family"] = raw.map(lambda r: table[r][2])

    policy = lab.get("attempted_policy", "drop")
    if policy == "drop":
        out = out.loc[~out["attempted"]].reset_index(drop=True)
    elif policy == "benign":
        out.loc[out["attempted"], "family"] = lab["benign_label"]
    elif policy != "keep":
        raise ValueError(f"unknown attempted_policy: {policy}")

    out["is_attack"] = ~out["family"].isin([lab["benign_label"], UNMAPPED])
    return out


def feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Numeric model inputs, excluding identifiers, labels and derived metadata."""
    skip = set(META) | set(cfg["columns"].get("exclude_features", []))
    skip |= {"base_label", "attempted", "family", "is_attack", "episode", "is_duplicate"}
    return [
        c for c in df.columns
        if c not in skip and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]


def categorical_feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Categorical model inputs explicitly declared by the dataset profile."""
    configured = cfg.get("features", {}).get("categorical", [])
    excluded = set(META) | set(cfg["columns"].get("exclude_features", []))
    return [
        c for c in configured
        if c in df.columns and c not in excluded and not pd.api.types.is_numeric_dtype(df[c])
    ]


def coerce_numeric(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Convert text columns that are mostly numbers (e.g. 'Infinity' strings) to numeric.

    Without this, such columns would be silently dropped from the feature list.
    Returns the new frame and the list of columns that were converted.
    """
    skip = set(META) | set(cfg["columns"].get("exclude_features", []))
    out = df.copy()
    converted = []
    for c in out.columns:
        if c in skip or pd.api.types.is_numeric_dtype(out[c]):
            continue
        conv = pd.to_numeric(out[c], errors="coerce")
        if conv.notna().mean() > 0.5:
            out[c] = conv
            converted.append(c)
    return out, converted


def clean_features(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """float32 matrix with +/-inf replaced by NaN. Imputation is left to the model stage."""
    x = df[feats].astype("float32")
    return x.replace([np.inf, -np.inf], np.nan)
