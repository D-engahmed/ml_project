"""Data loader: source CSVs -> canonical, labelled, episode-tagged Parquet."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import get_dataset_adapter, load_dataset_config, supported_datasets
from .datasets.records import fully_empty_record_mask
from .datasets.timestamp_rule import TimestampRule, TimestampRuleError, parse_timestamp_rule
from .datasets.timestamps import analyse_timestamps
from .schema import (
    UNMAPPED,
    add_label_columns,
    categorical_feature_columns,
    coerce_numeric,
    feature_columns,
    load_config,
    normalize_columns,
    numeric_feature_columns,
)
from .splits import assign_episodes


def apply_timestamp_rule(values: pd.Series, rule: TimestampRule) -> pd.Series:
    """Parse CIC timestamp text using an explicit, canary-tested dataset rule.

    For the original CIC export, pm_before_hour=8 means source hour tokens 1..7
    represent afternoon times and receive +12 hours; tokens 8..12 remain unchanged.
    """
    if not isinstance(rule, TimestampRule):
        raise TypeError("rule must be a parsed TimestampRule")

    raw = pd.Series(values, copy=False).astype("string").str.strip()
    analysed = analyse_timestamps(raw)
    blank = analysed["kind"].eq("blank")
    invalid = ~analysed["valid"] & ~blank
    if invalid.any():
        examples = raw.loc[invalid].head(5).tolist()
        raise TimestampRuleError(
            f"{int(invalid.sum())} invalid timestamp value(s); examples={examples}"
        )

    kinds = set(analysed.loc[~blank, "kind"].unique())
    if "slash" in kinds and rule.dayfirst is None:
        raise TimestampRuleError("slash-style timestamps require dayfirst=True or dayfirst=False")
    unsupported = kinds - {"iso", "slash"}
    if unsupported:
        raise TimestampRuleError(f"unsupported timestamp kinds: {sorted(unsupported)}")

    parsed = pd.to_datetime(
        raw,
        format="mixed",
        dayfirst=bool(rule.dayfirst),
        errors="coerce",
    )
    failed = ~blank & parsed.isna()
    if failed.any():
        examples = raw.loc[failed].head(5).tolist()
        raise TimestampRuleError(
            f"{int(failed.sum())} timestamp value(s) could not be parsed; examples={examples}"
        )

    if rule.clock == "12h_repair":
        if kinds != {"slash"}:
            raise TimestampRuleError("12h_repair is valid only for the original slash-style CIC timestamp format")
        hours = analysed["hour"]
        outside = ~blank & ((hours < 1) | (hours > 12))
        if outside.any():
            examples = raw.loc[outside].head(5).tolist()
            raise TimestampRuleError(
                f"12h_repair accepts source hour tokens 1-12 only; examples outside that range={examples}"
            )
        pm = ~blank & hours.between(1, rule.pm_before_hour - 1)
        parsed.loc[pm] = parsed.loc[pm] + pd.Timedelta(hours=12)

    return parsed


def clean_frame(raw: pd.DataFrame, cfg: dict, adapter=None) -> pd.DataFrame:
    """Normalize one source frame, apply labels, and prepare numeric features.

    Categorical features are preserved in the canonical frame and encoded by
    the train-fitted OneHotEncoder inside Preprocessor.
    """
    empty_mask = fully_empty_record_mask(raw)
    empty_count = int(empty_mask.sum())
    raw = raw.loc[~empty_mask].copy()
    df = adapter.normalize(raw) if adapter is not None else normalize_columns(raw)
    missing = [c for c in cfg["columns"]["required_meta"] if c not in df.columns]
    if missing:
        raise ValueError(f"required columns missing: {missing}")
    df, _ = coerce_numeric(df, cfg)
    timestamp_rule_config = cfg.get("dataset", {}).get("timestamp")
    if timestamp_rule_config is not None:
        rule = parse_timestamp_rule(timestamp_rule_config)
        df["timestamp"] = apply_timestamp_rule(df["timestamp"], rule)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    missing_timestamps = df["timestamp"].isna()
    if missing_timestamps.any():
        raise ValueError(
            f"{int(missing_timestamps.sum())} non-empty row(s) have blank or invalid timestamps; "
            "default allowed timestamp row loss is zero. Inspect and quarantine these rows explicitly."
        )
    df = add_label_columns(df, cfg)
    if (df["family"] == UNMAPPED).any():
        bad = sorted(df.loc[df["family"] == UNMAPPED, "base_label"].unique())
        raise ValueError(f"unmapped labels, add them to labels.families: {bad}")
    numeric_feats = numeric_feature_columns(df, cfg)
    df[numeric_feats] = df[numeric_feats].astype("float32").replace([np.inf, -np.inf], np.nan)
    duplicate_features = feature_columns(df, cfg)
    key = pd.util.hash_pandas_object(df[duplicate_features + ["family"]], index=False)
    df["is_duplicate"] = key.duplicated().to_numpy()
    df.attrs["empty_records_excluded"] = empty_count
    return df


def read_csvs(paths: list[str], cfg: dict, nrows: int | None = None, adapter=None) -> pd.DataFrame:
    """Read CSV files one at a time, normalize them, then concatenate.

    This currently concatenates complete cleaned frames in memory. Chunked
    Parquet ingestion is planned separately; this is not yet a bounded-memory loader.
    """
    frames = []
    empty_records_by_file = {}
    for path in paths:
        raw = pd.read_csv(path, nrows=nrows, low_memory=False, skipinitialspace=True)
        frame = clean_frame(raw, cfg, adapter=adapter)
        frames.append(frame)
        empty_records_by_file[Path(path).name] = int(frame.attrs.get("empty_records_excluded", 0))
    if not frames:
        raise ValueError("No CSV files were supplied.")
    df = pd.concat(frames, ignore_index=True)
    # Duplicates must be judged across files, so recompute on the full frame.
    duplicate_features = feature_columns(df, cfg)
    df["is_duplicate"] = pd.util.hash_pandas_object(df[duplicate_features + ["family"]], index=False).duplicated().to_numpy()
    result = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    result.attrs["empty_records_excluded_by_file"] = empty_records_by_file
    return result


def add_episodes(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["splits"]
    out = df.copy()
    out["episode"] = assign_episodes(
        out["family"],
        out["timestamp"],
        s["attack_episode_gap_minutes"],
        s["benign_block_minutes"],
        cfg["labels"]["benign_label"],
    )
    return out


def build_dataset(
    paths: list[str],
    out_dir: str | Path,
    cfg: dict,
    nrows: int | None = None,
    adapter=None,
) -> pd.DataFrame:
    source_df = read_csvs(paths, cfg, nrows, adapter=adapter)
    empty_records_by_file = dict(source_df.attrs.get("empty_records_excluded_by_file", {}))
    df = add_episodes(source_df, cfg)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "flows.parquet", index=False)
    manifest = {
        "dataset_id": cfg.get("dataset", {}).get("id", "cic_ids2017"),
        "rows": int(len(df)),
        "structurally_empty_records_excluded": {
            "total": int(sum(empty_records_by_file.values())),
            "by_file": empty_records_by_file,
            "definition": "all fields null or whitespace; not a flow and not counted as timestamp loss",
        },
        "duplicate_rows": int(df["is_duplicate"].sum()),
        "family_counts": df["family"].value_counts().to_dict(),
        "episodes": int(df["episode"].nunique()),
        "features": feature_columns(df, cfg),
        "categorical_features": categorical_feature_columns(df, cfg),
        "time_min": str(df["timestamp"].min()),
        "time_max": str(df["timestamp"].max()),
        "inputs": {Path(p).name: Path(p).stat().st_size for p in paths if Path(p).exists()},
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return df


def load_dataset(out_dir: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(out_dir) / "flows.parquet")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--dataset", choices=supported_datasets(), default="cic_ids2017")
    ap.add_argument("--config", default=None, help="Explicit config overrides the selected dataset profile.")
    args = ap.parse_args(argv)
    files = sorted({file for pattern in args.paths for file in glob.glob(pattern)})
    if not files:
        print("no files matched")
        return 2

    cfg = load_config(args.config) if args.config else load_dataset_config(args.dataset)
    adapter = get_dataset_adapter(args.dataset)
    df = build_dataset(files, args.out, cfg, args.nrows, adapter=adapter)
    print(f"wrote {len(df):,} rows to {args.out}/flows.parquet")
    print(df["family"].value_counts().to_string())
    cats = categorical_feature_columns(df, cfg)
    if cats:
        print(f"Categorical model inputs (train-fitted one-hot encoding): {', '.join(cats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
