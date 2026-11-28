"""Read-only inspector for CIC-IDS2017 CSVs. Needs only pandas; does not import nids_core.

    python scripts/inspect_cic_release.py data/raw/CIC-IDS2017 [--out reports/cic_release_inspection.json]

Answers four questions that decide how the loader must parse the files, BEFORE any training:
  1. Which text encoding does each file need?  (the original Thursday web-attack file is not UTF-8)
  2. Original or corrected release?            (corrected files carry an 'Attempted Category' column)
  3. Are dates day-first or month-first?       (decided from the date tokens; 7/7 alone is ambiguous)
  4. Is the clock 24-hour or 12-hour without AM/PM?  The capture ran 09:00-17:00, so a 12-hour clock
     without a marker shows no hour above 12. Compare the per-label hours with the published schedule.
Memory stays flat: files are read in chunks and only counters are kept.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ENCODINGS = ("utf-8", "cp1252", "latin-1")
CHUNK = 200_000
SLASH = re.compile(r"^\s*(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{1,2}):(\d{2})")
ISO = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})[ T](\d{1,2}):(\d{2})")
SCHEDULE = {  # published attack windows (24-hour clock), from the CIC dataset page
    "FTP-Patator": "09:20-10:20", "SSH-Patator": "14:00-15:00", "DoS slowloris": "09:47-10:10",
    "DoS Slowhttptest": "10:14-10:35", "DoS Hulk": "10:43-11:00", "DoS GoldenEye": "11:10-11:23",
    "Heartbleed": "15:12-15:32", "PortScan": "13:55-15:29", "DDoS": "15:56-16:16", "Bot": "10:02-11:02",
}


def find_column(columns, *names):
    low = {str(c).strip().lower(): c for c in columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def detect_encoding(path: Path) -> str:
    for enc in ENCODINGS:
        try:
            with open(path, encoding=enc, newline="") as fh:
                while fh.read(8 * 1024 * 1024):
                    pass
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def parts(series: pd.Series) -> pd.DataFrame:
    s = series.astype("string")
    a = s.str.extract(SLASH).astype("float")
    a.columns = ["t1", "t2", "year", "hour", "minute"]
    b = s.str.extract(ISO).astype("float")
    b.columns = ["year", "t1", "t2", "hour", "minute"]          # ISO is year-month-day
    iso = b["year"].notna()
    out = a.where(~iso, b)
    out["iso"] = iso
    return out


def inspect_file(path: Path) -> dict:
    enc = detect_encoding(path)
    with open(path, encoding=enc, newline="") as fh:
        header_line = fh.readline().rstrip("\r\n")
    header = [h.strip() for h in header_line.split(",")]
    dup_headers = sorted({h for h in header if header.count(h) > 1})
    info = {"file": path.name, "size_mb": round(path.stat().st_size / 1024**2, 1), "encoding": enc,
            "n_columns": len(header), "duplicate_header_names": dup_headers, "rows": 0}
    ts_col = label_col = None
    first_raw = last_raw = None
    labels: dict[str, dict] = defaultdict(lambda: {"n": 0, "hmin": 99, "hmax": -1})
    date_tokens: dict[str, set] = {"t1": set(), "t2": set()}
    iso_seen = slash_seen = False
    max_hour, bad_ts = -1, 0
    reader = pd.read_csv(path, encoding=enc, chunksize=CHUNK, low_memory=False, skipinitialspace=True,
                         dtype={0: "string"}, on_bad_lines="warn")
    for chunk in reader:
        if ts_col is None:
            ts_col = find_column(chunk.columns, "timestamp")
            label_col = find_column(chunk.columns, "label")
            info["has_flow_id"] = find_column(chunk.columns, "flow id") is not None
            info["has_src_ip"] = find_column(chunk.columns, "source ip", "src ip") is not None
            info["has_attempted_category"] = find_column(chunk.columns, "attempted category") is not None
            info["has_timestamp"], info["has_label"] = ts_col is not None, label_col is not None
        info["rows"] += len(chunk)
        if ts_col is None or label_col is None:
            continue
        ts = chunk[ts_col].astype("string")
        if first_raw is None and len(ts):
            first_raw = str(ts.iloc[0])
        if len(ts):
            last_raw = str(ts.iloc[-1])
        p = parts(ts)
        bad_ts += int(p["hour"].isna().sum())
        ok = p["hour"].notna()
        iso_seen |= bool(p.loc[ok, "iso"].any())
        slash_seen |= bool((~p.loc[ok, "iso"]).any())
        if ok.any():
            max_hour = max(max_hour, int(p.loc[ok, "hour"].max()))
            sl = ok & ~p["iso"]
            date_tokens["t1"] |= set(p.loc[sl, "t1"].dropna().astype(int))
            date_tokens["t2"] |= set(p.loc[sl, "t2"].dropna().astype(int))
        lab = chunk[label_col].astype("string").str.strip()
        for name, g in pd.DataFrame({"lab": lab, "h": p["hour"]}).groupby("lab", dropna=False):
            d = labels[str(name)]
            d["n"] += len(g)
            if g["h"].notna().any():
                d["hmin"], d["hmax"] = min(d["hmin"], int(g["h"].min())), max(d["hmax"], int(g["h"].max()))
    info.update({"first_timestamp_raw": first_raw, "last_timestamp_raw": last_raw, "unparsable_timestamps": bad_ts,
                 "max_hour_token": max_hour, "date_format": "iso" if iso_seen and not slash_seen else "slash" if slash_seen else "unknown",
                 "first_date_tokens": sorted(date_tokens["t1"]), "second_date_tokens": sorted(date_tokens["t2"]),
                 "labels": {k: {"n": v["n"], "hour_min": None if v["hmax"] < 0 else v["hmin"],
                                "hour_max": None if v["hmax"] < 0 else v["hmax"]} for k, v in sorted(labels.items())}})
    return info


def verdict(files: list[dict]) -> dict:
    corrected = any(f.get("has_attempted_category") for f in files)
    slash = [f for f in files if f.get("date_format") == "slash"]
    t1 = set().union(*[set(f["first_date_tokens"]) for f in slash]) if slash else set()
    t2 = set().union(*[set(f["second_date_tokens"]) for f in slash]) if slash else set()
    if not slash:
        order = "not applicable (ISO dates)" if any(f.get("date_format") == "iso" for f in files) else "unknown"
    elif t1 - {7} and not (t2 - {7}):
        order = "DAY-first (d/m/Y): pandas' default would read these as MONTH-first and give the wrong calendar dates"
    elif t2 - {7} and not (t1 - {7}):
        order = "month-first (m/d/Y)"
    else:
        order = "ambiguous (only 7/7 present): check a non-Friday file"
    mh = max((f.get("max_hour_token", -1) for f in files), default=-1)
    clock = ("12-HOUR clock without AM/PM (max hour token <= 12 although the capture ran until 17:00): afternoon "
             "rows are indistinguishable from morning rows unless repaired" if 0 <= mh <= 12
             else "24-hour clock (hour tokens above 12 exist)" if mh > 12 else "unknown")
    return {"release": "CORRECTED (has Attempted Category)" if corrected else "ORIGINAL (no Attempted Category column)",
            "date_order": order, "max_hour_token_overall": mh, "clock": clock,
            "non_utf8_files": [f["file"] for f in files if f["encoding"] != "utf-8"],
            "files_with_duplicate_header_names": [f["file"] for f in files if f["duplicate_header_names"]],
            "files_missing_required": [f["file"] for f in files if not (f.get("has_timestamp") and f.get("has_label") and f.get("has_src_ip"))],
            "total_rows": sum(f["rows"] for f in files)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    paths = sorted(Path(a.folder).rglob("*.csv"))
    if not paths:
        print(f"No CSV files under {a.folder}. Extract the ZIP first.")
        return 2
    files = []
    for p in paths:
        print(f"... {p.name}", flush=True)
        files.append(inspect_file(p))
    v = verdict(files)
    print("\n=== PER FILE ===")
    for f in files:
        print(f"{f['file']}: {f['rows']:,} rows, {f['n_columns']} cols, {f['size_mb']} MB, encoding={f['encoding']}, "
              f"dates={f.get('date_format')}, max_hour={f.get('max_hour_token')}, first_ts={f.get('first_timestamp_raw')!r}, "
              f"dup_headers={f['duplicate_header_names'] or 'none'}")
        for lab, d in f.get("labels", {}).items():
            sched = next((s for k, s in SCHEDULE.items() if lab.lower().startswith(k.lower())), "")
            print(f"    {lab!r:34} n={d['n']:>9,}  hours in file {d['hour_min']}-{d['hour_max']}   published {sched}")
    print("\n=== VERDICT ===")
    for k, val in v.items():
        print(f"{k}: {val}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"verdict": v, "files": files}, indent=2, default=str), encoding="utf-8")
        print(f"\nwritten: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
