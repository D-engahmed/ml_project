"""Dataset quality gate for CIC-IDS2017 and UNSW-NB15 CSV exports.

    python -m nids_core.audit "data/raw/*.csv" --dataset cic_ids2017 --out reports
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import get_dataset_adapter, load_dataset_config, supported_datasets
from .datasets.records import fully_empty_record_mask
from .datasets.ingest_policy import BLANK_TIMESTAMP, EMPTY_RECORD, empty_row_mask, policy_from_profile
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


def _timestamp_gate_info(column: pd.Series) -> dict:
    """`timestamp_unparsed` counts values that are not usable timestamps.

    Only a column that is ALREADY a datetime (UNSW-NB15 epochs, explicitly normalised by its adapter) is judged natively:
    values that cannot be converted are NaT and are counted. EVERYTHING else, whatever dtype pandas inferred, is judged
    as text by the same whole-string contract as scripts/inspect_cic_release.py (one shared validator): real calendar
    date, hour 0-23, minute and second 0-59, no trailing text. A CIC-IDS2017 Timestamp column of bare integers is
    therefore counted (read_csv infers int64 and pandas would read it as nanoseconds since 1970), and so is a
    date-only string. The slash-date ORDER is never decided here.
    """
    if pd.api.types.is_datetime64_any_dtype(column):
        out = {"timestamp_unparsed": int(column.isna().sum()), "timestamp_contract": "native datetime (adapter-converted)"}
        if column.notna().any():
            out["time_min"], out["time_max"] = str(column.min()), str(column.max())
        return out
    column = column.astype("string") if pd.api.types.is_numeric_dtype(column) else column
    an = analyse_timestamps(column)
    blank = an["kind"] == "blank"
    bad = ~an["valid"] & ~blank
    out = {"timestamp_unparsed": int((~an["valid"]).sum()), "timestamp_blank": int(blank.sum()),
           "timestamp_invalid": int(bad.sum()), "timestamp_contract": "whole-string text"}
    iso = an["valid"] & (an["kind"] == "iso")
    if iso.any():                                     # slash dates: order undecided, so no span is claimed
        span = pd.to_datetime(column[iso].astype("string").str.strip(), errors="coerce")
        out["time_min"], out["time_max"] = str(span.min()), str(span.max())
    return out


def audit_frame(raw: pd.DataFrame, cfg: dict, state: dict, adapter=None) -> dict:
    """Audit one file, counting structurally empty records separately from incomplete flows."""
    source_rows = len(raw)
    empty_mask = fully_empty_record_mask(raw)
    empty_records = int(empty_mask.sum())
    raw = raw.loc[~empty_mask].copy()
    df = adapter.normalize(raw) if adapter is not None else normalize_columns(raw)
    required = cfg["columns"]["required_meta"]
    missing = [column for column in required if column not in df.columns]
    info: dict = {
        "rows": int(source_rows),
        "data_rows": int(len(df)),
        "empty_records_excluded": empty_records,
        "missing_required": missing,
    }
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
    if "label_conflict" in df.columns:
        info["label_conflicts"] = int(df["label_conflict"].sum())
    if "attack_category_unmapped" in df.columns:
        info["unmapped_attack_categories"] = int(df["attack_category_unmapped"].sum())

    if "src_ip" in df.columns:
        for family, subset in df.groupby("family"):
            state["src_by_family"][family].update(subset["src_ip"].astype(str).value_counts().to_dict())

    if "timestamp" in df.columns:
        info.update(_timestamp_gate_info(df["timestamp"]))
        blank = df["timestamp"].isna() | (df["timestamp"].astype("string").str.strip() == "")
        if blank.any() and len(raw) == len(df):                    # entirely empty records vs rows that carry data
            empty = empty_row_mask(raw, blank.to_numpy())
            info["timestamp_blank_empty"] = int(empty.sum())
            info["timestamp_blank_with_data"] = int((blank.to_numpy() & ~empty).sum())

    feats = feature_columns(df, cfg)
    numeric = numeric_feature_columns(df, cfg)
    categorical = categorical_feature_columns(df, cfg)
    info["n_features"] = len(feats)
    info["n_numeric_features"] = len(numeric)
    info["n_categorical_features"] = len(categorical)
    info["categorical_features"] = categorical
    info["categorical_missing"] = {column: int(df[column].isna().sum()) for column in categorical}
    numeric_frame = df[numeric]
    info["inf_values"] = int(np.isinf(numeric_frame.to_numpy(dtype="float64", na_value=np.nan)).sum())
    info["rows_with_nan"] = int(df[feats].isna().any(axis=1).sum())
    info["duplicate_share"] = float(pd.util.hash_pandas_object(df[feats], index=False).duplicated().mean())
    constant = {column for column in feats if df[column].nunique(dropna=True) <= 1}
    state["const"] = constant if state["const"] is None else state["const"] & constant
    return info


def audit_files(paths: list[str], cfg: dict, nrows: int | None = None, adapter=None, encodings: dict[str, str] | None = None) -> dict:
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
    for path in paths:
        encoding = (encodings or {}).get(Path(path).name)
        try:
            raw = pd.read_csv(
                path, nrows=nrows, low_memory=False,
                skipinitialspace=True, encoding=encoding or "utf-8"
            )
        except UnicodeDecodeError:
            if encoding:
                raise
            raw = pd.read_csv(
                path, nrows=nrows, low_memory=False,
                skipinitialspace=True, encoding="cp1252"
            )
        files[Path(path).name] = audit_frame(raw, cfg, state, adapter=adapter)

    benign = cfg["labels"]["benign_label"]
    attackers = {
        family: {"distinct_src_ips": len(counter), "top_src_ips": counter.most_common(3)}
        for family, counter in state["src_by_family"].items()
        if family not in (benign, UNMAPPED)
    }
    all_attacker_ips = set()
    for family, counter in state["src_by_family"].items():
        if family not in (benign, UNMAPPED):
            all_attacker_ips |= set(counter)

    missing_any = sorted({column for file in files.values() for column in file.get("missing_required", [])})
    warnings = []
    if missing_any:
        warnings.append(f"GATE FAIL: required columns missing in some files: {missing_any}")
    unparsed = sum(file.get("timestamp_unparsed", 0) for file in files.values())
    policy = policy_from_profile(cfg)
    waived = 0
    for file in files.values():                                   # blank rows the profile documents as acceptable are not a gate failure
        bl, rows = file.get("timestamp_blank", 0), file.get("rows", 0)
        parts = {EMPTY_RECORD: file.get("timestamp_blank_empty", 0), BLANK_TIMESTAMP: file.get("timestamp_blank_with_data", 0)}
        if bl and sum(parts.values()) == bl and all(not n or (c in policy and policy[c].permits(n, rows)) for c, n in parts.items()):
            waived += bl
            file["timestamp_blank_waived"] = bl
    unparsed -= waived
    if unparsed:
        warnings.append(
            f"GATE FAIL: {unparsed:,} timestamp value(s) are blank or not valid timestamps (whole-string contract: real date, "
            "hour 0-23, minute and second 0-59, no trailing text; date-only values fail too). This is a gate, not a statistic: "
            "run scripts/inspect_cic_release.py for the reasons; the loader must not drop these rows silently."
        )
    if state["unmapped"]:
        warnings.append(f"Unmapped labels (review dataset profile): {sorted(state['unmapped'])}")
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
    conflict_count = sum(file.get("label_conflicts", 0) for file in files.values())
    if conflict_count:
        warnings.append(
            f"{conflict_count} UNSW rows have a conflict between the binary label and attack category; "
            "the binary label was kept authoritative. Review these records."
        )
    unmapped_category_count = sum(
        file.get("unmapped_attack_categories", 0) for file in files.values()
    )
    if unmapped_category_count:
        warnings.append(
            f"{unmapped_category_count} UNSW attack rows have missing or unknown attack_cat values; "
            "they are retained in the OtherAttack family for binary/multiclass training."
        )
    duplicates = [file.get("duplicate_share", 0) for file in files.values()]
    if duplicates and max(duplicates) > 0.05:
        warnings.append(f"Duplicate flows up to {max(duplicates):.1%} in a file. Deduplicate before splitting.")

    structural_empty_total = sum(file.get("empty_records_excluded", 0) for file in files.values())
    if structural_empty_total:
        warnings.append(
            f"{structural_empty_total:,} structurally empty record(s) excluded (all fields null/whitespace); "
            "counted separately and not treated as flows with missing timestamps."
        )

    return {
        "dataset_id": cfg.get("dataset", {}).get("id", "cic_ids2017"),
        "structural_empty_records_excluded": structural_empty_total,
        "gate_columns_ok": not missing_any,
        "gate_timestamps_ok": unparsed == 0,
        "timestamp_unparsed_total": unparsed,
        "timestamp_blank_waived_total": waived,
        "total_rows": state["rows"],
        "label_counts": dict(state["labels"].most_common()),
        "attackers_by_family": attackers,
        "distinct_attacker_ips": len(all_attacker_ips),
        "constant_columns_in_all_files": sorted(state["const"] or []),
        "text_columns_coerced_to_numeric": sorted(state["coerced"]),
        "files": files,
        "warnings": warnings,
    }


def format_report(report: dict) -> str:
    out = [
        f"Dataset: {report.get('dataset_id', 'unknown')}",
        f"GATE columns ok: {report['gate_columns_ok']}   GATE timestamps ok: {report['gate_timestamps_ok']}   rows: {report['total_rows']:,}",
        "",
        "Labels:",
    ]
    out += [f"  {key:40s} {value:>10,}" for key, value in report["label_counts"].items()]
    out += ["", f"Distinct attacker source IPs: {report['distinct_attacker_ips']}"]
    for family, details in report["attackers_by_family"].items():
        out.append(f"  {family:18s} ips={details['distinct_src_ips']:3d} top={details['top_src_ips']}")
    out += ["", "Per file:"]
    for name, details in report["files"].items():
        out.append(
            f"  {name}: rows={details['rows']:,} data_rows={details.get('data_rows', details['rows']):,} "
            f"empty_records={details.get('empty_records_excluded', 0):,} dup={details.get('duplicate_share', 0):.1%} "
            f"inf={details.get('inf_values', 0)} nan_rows={details.get('rows_with_nan', 0)} "
            f"span={details.get('time_min', '?')} .. {details.get('time_max', '?')}"
        )
    if report["warnings"]:
        out += ["", "Warnings:"] + [f"  - {warning}" for warning in report["warnings"]]
    else:
        out += ["", "No warnings."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="CSV paths or globs")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--nrows", type=int, default=None, help="read only the first N rows per file")
    ap.add_argument("--dataset", choices=supported_datasets(), default="cic_ids2017")
    ap.add_argument("--config", default=None, help="Explicit config overrides the selected dataset profile.")
    args = ap.parse_args(argv)
    files = sorted({file for pattern in args.paths for file in glob.glob(pattern)})
    if not files:
        print("no files matched")
        return 2
    cfg = load_config(args.config) if args.config else load_dataset_config(args.dataset)
    adapter = get_dataset_adapter(args.dataset)
    report = audit_files(files, cfg, args.nrows, adapter=adapter)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "audit.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(format_report(report))
    return 0 if report["gate_columns_ok"] and report["gate_timestamps_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
