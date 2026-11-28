"""Gate script. Run this on the real CSVs before building anything else.

    python -m nids_core.audit "data/*.csv" --out reports

It answers: are the columns we need present, how are labels spread, how many distinct
attacker source IPs exist (this bounds how meaningful incident-level results can be),
how many flows are exact duplicates, and what is broken (inf, NaN, constant columns).
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import UNMAPPED, add_label_columns, coerce_numeric, feature_columns, load_config, normalize_columns


def audit_frame(raw: pd.DataFrame, cfg: dict, state: dict) -> dict:
    """Audit one file and fold its counts into the shared state."""
    df = normalize_columns(raw)
    required = cfg["columns"]["required_meta"]
    missing = [c for c in required if c not in df.columns]
    info: dict = {"rows": int(len(df)), "missing_required": missing}
    if "label" not in df.columns:
        return info

    df, converted = coerce_numeric(df, cfg)
    info["coerced_to_numeric"] = converted
    state["coerced"].update(converted)

    lab_cfg = dict(cfg)
    lab_cfg["labels"] = {**cfg["labels"], "attempted_policy": "keep"}
    df = add_label_columns(df, lab_cfg)
    state["labels"].update(df["base_label"].value_counts().to_dict())
    state["attempted"] += int(df["attempted"].sum())
    state["rows"] += len(df)
    state["unmapped"].update(df.loc[df["family"] == UNMAPPED, "base_label"].unique().tolist())

    if "src_ip" in df.columns:
        for fam, sub in df.groupby("family"):
            state["src_by_family"][fam].update(sub["src_ip"].astype(str).value_counts().to_dict())

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        info["timestamp_unparsed"] = int(ts.isna().sum())
        if ts.notna().any():
            info["time_min"], info["time_max"] = str(ts.min()), str(ts.max())

    feats = feature_columns(df, cfg)
    x = df[feats]
    info["n_features"] = len(feats)
    info["inf_values"] = int(np.isinf(x.to_numpy(dtype="float64", na_value=np.nan)).sum())
    info["rows_with_nan"] = int(x.isna().any(axis=1).sum())
    info["duplicate_share"] = float(pd.util.hash_pandas_object(x, index=False).duplicated().mean())
    const = {c for c in feats if x[c].nunique(dropna=True) <= 1}
    state["const"] = const if state["const"] is None else state["const"] & const
    return info


def audit_files(paths: list[str], cfg: dict, nrows: int | None = None) -> dict:
    state = {
        "labels": Counter(),
        "attempted": 0,
        "rows": 0,
        "unmapped": set(),
        "src_by_family": defaultdict(Counter),
        "const": None,
        "coerced": set(),
    }
    files = {}
    for p in paths:
        raw = pd.read_csv(p, nrows=nrows, low_memory=False, skipinitialspace=True)
        files[Path(p).name] = audit_frame(raw, cfg, state)

    benign = cfg["labels"]["benign_label"]
    attackers = {
        fam: {"distinct_src_ips": len(c), "top_src_ips": c.most_common(3)}
        for fam, c in state["src_by_family"].items()
        if fam not in (benign, UNMAPPED)
    }
    all_attacker_ips = set()
    for fam, c in state["src_by_family"].items():
        if fam not in (benign, UNMAPPED):
            all_attacker_ips |= set(c)

    missing_any = sorted({m for f in files.values() for m in f.get("missing_required", [])})
    warnings = []
    if missing_any:
        warnings.append(f"GATE FAIL: required columns missing in some files: {missing_any}")
    if state["unmapped"]:
        warnings.append(f"Unmapped labels (add to labels.families): {sorted(state['unmapped'])}")
    if 0 < len(all_attacker_ips) < 10:
        warnings.append(
            f"Only {len(all_attacker_ips)} distinct attacker source IPs. Incident-level recall will be "
            "optimistic; report false alerts per benign hour as the credible incident metric."
        )
    if state["rows"] and state["attempted"] / state["rows"] > 0.01:
        warnings.append(
            f"{state['attempted']} flows ({state['attempted'] / state['rows']:.1%}) are 'Attempted'. "
            f"Policy: {cfg['labels']['attempted_policy']}."
        )
    dup = [f.get("duplicate_share", 0) for f in files.values()]
    if dup and max(dup) > 0.05:
        warnings.append(f"Duplicate flows up to {max(dup):.1%} in a file. Deduplicate before splitting.")

    return {
        "gate_columns_ok": not missing_any,
        "total_rows": state["rows"],
        "label_counts": dict(state["labels"].most_common()),
        "attackers_by_family": attackers,
        "distinct_attacker_ips": len(all_attacker_ips),
        "constant_columns_in_all_files": sorted(state["const"] or []),
        "text_columns_coerced_to_numeric": sorted(state["coerced"]),
        "files": files,
        "warnings": warnings,
    }


def format_report(rep: dict) -> str:
    out = [f"GATE columns ok: {rep['gate_columns_ok']}   rows: {rep['total_rows']:,}", "", "Labels:"]
    out += [f"  {k:40s} {v:>10,}" for k, v in rep["label_counts"].items()]
    out += ["", f"Distinct attacker source IPs: {rep['distinct_attacker_ips']}"]
    for fam, a in rep["attackers_by_family"].items():
        out.append(f"  {fam:14s} ips={a['distinct_src_ips']:3d} top={a['top_src_ips']}")
    out += ["", "Per file:"]
    for name, f in rep["files"].items():
        out.append(f"  {name}: rows={f['rows']:,} dup={f.get('duplicate_share', 0):.1%} "
                   f"inf={f.get('inf_values', 0)} nan_rows={f.get('rows_with_nan', 0)} "
                   f"span={f.get('time_min', '?')} .. {f.get('time_max', '?')}")
    out += ["", "Warnings:"] + [f"  - {w}" for w in rep["warnings"]] if rep["warnings"] else ["", "No warnings."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="CSV paths or globs")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--nrows", type=int, default=None, help="read only the first N rows per file")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    files = sorted({f for p in a.paths for f in glob.glob(p)})
    if not files:
        print("no files matched")
        return 2
    cfg = load_config(a.config)
    rep = audit_files(files, cfg, a.nrows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "audit.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(format_report(rep))
    return 0 if rep["gate_columns_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
