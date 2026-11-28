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
from .schema import (
    UNMAPPED,
    add_label_columns,
    categorical_feature_columns,
    coerce_numeric,
    feature_columns,
    load_config,
    normalize_columns,
)
from .splits import assign_episodes


def clean_frame(raw: pd.DataFrame, cfg: dict, adapter=None) -> pd.DataFrame:
    """Normalize one source frame, apply labels, and prepare numeric features.

    Categorical features are preserved in the canonical frame and recorded in
    the manifest. The current model preprocessor is numeric-only; categorical
    encoding is a separate, explicit follow-up refactor.
    """
    df = adapter.normalize(raw) if adapter is not None else normalize_columns(raw)
    missing = [c for c in cfg["columns"]["required_meta"] if c not in df.columns]
    if missing:
        raise ValueError(f"required columns missing: {missing}")
    df, _ = coerce_numeric(df, cfg)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.loc[df["timestamp"].notna()].reset_index(drop=True)
    df = add_label_columns(df, cfg)
    if (df["family"] == UNMAPPED).any():
        bad = sorted(df.loc[df["family"] == UNMAPPED, "base_label"].unique())
        raise ValueError(f"unmapped labels, add them to labels.families: {bad}")
    feats = feature_columns(df, cfg)
    categorical = categorical_feature_columns(df, cfg)
    df[feats] = df[feats].astype("float32").replace([np.inf, -np.inf], np.nan)
    duplicate_features = feats + categorical
    key = pd.util.hash_pandas_object(df[duplicate_features + ["family"]], index=False)
    df["is_duplicate"] = key.duplicated().to_numpy()
    return df


def read_csvs(paths: list[str], cfg: dict, nrows: int | None = None, adapter=None) -> pd.DataFrame:
    """Read CSV files one at a time, normalize them, then concatenate.

    This currently concatenates complete cleaned frames in memory. Chunked
    Parquet ingestion is planned separately; this is not yet a bounded-memory loader.
    """
    frames = []
    for path in paths:
        raw = pd.read_csv(path, nrows=nrows, low_memory=False, skipinitialspace=True)
        frames.append(clean_frame(raw, cfg, adapter=adapter))
    if not frames:
        raise ValueError("No CSV files were supplied.")
    df = pd.concat(frames, ignore_index=True)
    # Duplicates must be judged across files, so recompute on the full frame.
    duplicate_features = feature_columns(df, cfg) + categorical_feature_columns(df, cfg)
    df["is_duplicate"] = pd.util.hash_pandas_object(df[duplicate_features + ["family"]], index=False).duplicated().to_numpy()
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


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
    df = add_episodes(read_csvs(paths, cfg, nrows, adapter=adapter), cfg)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "flows.parquet", index=False)
    manifest = {
        "dataset_id": cfg.get("dataset", {}).get("id", "cic_ids2017"),
        "rows": int(len(df)),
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
        print(f"Preserved categorical fields (not yet model-encoded): {', '.join(cats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
