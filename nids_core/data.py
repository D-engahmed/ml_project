"""Data loader: raw CSVs -> one clean, labelled, episode-tagged frame (parquet + manifest).

    python -m nids_core.data build "data/raw/*.csv" --out data/processed

Design choices (each is configurable in configs/default.yaml):
  * Exact duplicates are FLAGGED (is_duplicate), not deleted. Flow-level training and
    scoring use the de-duplicated rows to avoid leakage. The incident layer needs true
    flow counts per window, so it uses every row.
  * 'Attempted' flows follow labels.attempted_policy.
  * Episodes are assigned after cleaning, so every split can be grouped by episode.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import UNMAPPED, add_label_columns, coerce_numeric, feature_columns, load_config, normalize_columns
from .splits import assign_episodes


def clean_frame(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One raw frame -> labelled frame with parsed time, float32 features, duplicate flag."""
    df = normalize_columns(raw)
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
    df[feats] = df[feats].astype("float32").replace([np.inf, -np.inf], np.nan)
    key = pd.util.hash_pandas_object(df[feats + ["family"]], index=False)
    df["is_duplicate"] = key.duplicated().to_numpy()
    return df


def read_csvs(paths: list[str], cfg: dict, nrows: int | None = None) -> pd.DataFrame:
    frames = []
    for p in paths:
        raw = pd.read_csv(p, nrows=nrows, low_memory=False, skipinitialspace=True)
        frames.append(clean_frame(raw, cfg))
    df = pd.concat(frames, ignore_index=True)
    # duplicates must be judged across files, so recompute on the full frame
    feats = feature_columns(df, cfg)
    df["is_duplicate"] = pd.util.hash_pandas_object(df[feats + ["family"]], index=False).duplicated().to_numpy()
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def add_episodes(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["splits"]
    out = df.copy()
    out["episode"] = assign_episodes(out["family"], out["timestamp"], s["attack_episode_gap_minutes"],
                                     s["benign_block_minutes"], cfg["labels"]["benign_label"])
    return out


def build_dataset(paths: list[str], out_dir: str | Path, cfg: dict, nrows: int | None = None) -> pd.DataFrame:
    df = add_episodes(read_csvs(paths, cfg, nrows), cfg)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "flows.parquet", index=False)
    manifest = {
        "rows": int(len(df)),
        "duplicate_rows": int(df["is_duplicate"].sum()),
        "family_counts": df["family"].value_counts().to_dict(),
        "episodes": int(df["episode"].nunique()),
        "features": feature_columns(df, cfg),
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
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    files = sorted({f for p in a.paths for f in glob.glob(p)})
    if not files:
        print("no files matched")
        return 2
    df = build_dataset(files, a.out, load_config(a.config), a.nrows)
    print(f"wrote {len(df):,} rows to {a.out}/flows.parquet")
    print(df["family"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
