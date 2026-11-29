"""Read-only inspector for CIC-IDS2017 CSVs. Needs only pandas; does not import nids_core.

    python scripts/inspect_cic_release.py data/raw/CIC-IDS2017 [--out reports/cic_release_inspection.json] [--lenient]

Questions it answers BEFORE any training, from the files themselves:
  1. Encoding per file (the original Thursday web-attack file is not UTF-8).
  2. Release per file: ORIGINAL / CORRECTED / INCONSISTENT / UNKNOWN, with the evidence for each call.
     Folder verdict adds MIXED. A folder with an UNKNOWN, MIXED or INCONSISTENT file is NOT clean.
     These classes are an INFERRED SIGNATURE (header style, 'Attempted Category', date style). They have not been
     verified against downloaded release files or their provenance (checksums, source URL).
  3. Day-first or month-first dates (only the field that varies across days can be the day).
  4. 24-hour or 12-hour clock without AM/PM, judged with afternoon-scheduled attack labels.
Structure checks: adapter-contract columns (incl. destination IP), parsed rows reconciled for EXACT equality
against an independent logical-record count (over- and under-counts both fail), blank vs unparsable timestamps.
Encoding: UTF-8 then CP1252 only. If neither decodes the file, detection FAILS (the file is UNKNOWN and not
clean); Latin-1 decodes every byte string and would hide invalid input, so it is used only through the explicit
--encoding override.

STRICT (default): the first malformed record stops that file (classification UNKNOWN). Records pandas did not
return are reported as `records_not_returned_by_pandas`. Pandas fails a whole chunk, so this count can include
valid records before the malformed one; it is not a count of malformed records (`malformed_records` is).
--lenient: records with more fields than the header are skipped and COUNTED so the other evidence is still shown;
the exit code is still non-zero. Nothing is ever skipped silently.

Exit codes: 0 release verdict clean | 2 no CSV files | 3 completed but NOT clean.
Exit 0 means the release classification is unambiguous and the files parse; it does not mean timestamps
are valid. The published schedule is a plausibility reference only (no time zone, mixed AM/PM notation).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ENCODINGS = ("utf-8", "cp1252")      # automatic detection; latin-1 only as an explicit override
CHUNK = 200_000
SLASH = re.compile(r"^\s*(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{1,2}):(\d{2})")
ISO = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})[ T](\d{1,2}):(\d{2})")
DEFAULT_SCHEDULE = Path(__file__).resolve().parents[1] / "configs" / "datasets" / "cic_ids2017_schedule.json"

ORIGINAL_IP_HEADERS = {"source ip", "destination ip"}
CORRECTED_IP_HEADERS = {"src ip", "dst ip"}
AFTERNOON_FROM_HOUR = 13.0

# Header normalisation: the adapter's own normalizer when nids_core is importable (single source of truth);
# otherwise a verbatim local copy, which tests/test_inspect_cic_release.py keeps equal to the real one.
_ALIASES_COPY = {"flow id": "flow_id", "src ip": "src_ip", "source ip": "src_ip", "dst ip": "dst_ip",
                 "destination ip": "dst_ip", "src port": "src_port", "source port": "src_port", "dst port": "dst_port",
                 "destination port": "dst_port", "timestamp": "timestamp", "label": "label",
                 "attempted category": "attempted_category"}


def _snake_local(name: str) -> str:
    key = str(name).strip().lower()
    if key in _ALIASES_COPY:
        return _ALIASES_COPY[key]
    return re.sub(r"[^a-z0-9]+", "_", key).strip("_")


def _load_normalizer():
    try:
        import sys
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        from nids_core.schema import snake
        return snake, "nids_core.schema.snake"
    except Exception:  # script copied out of the repo, or dependencies missing
        return _snake_local, "local copy of nids_core.schema.snake"


canonical_header, NORMALIZER = _load_normalizer()
REQUIRED = ("timestamp", "label", "src_ip", "dst_ip")     # == CICIDS2017Adapter.required_columns (tested)


def normalize_label(label: str) -> str:
    """Case- and punctuation-insensitive label key: 'Web Attack \u2013 XSS', 'Web Attack - XSS' and 'Web Attack \ufffd XSS'
    all become 'web attack xss'. Mirrored by nids_core.datasets.schedule.normalize_label (tested equal)."""
    return re.sub(r"[^a-z0-9]+", " ", str(label).lower()).strip()


def find_column(columns, *names):
    low = {str(c).strip().lower(): c for c in columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


class EncodingDetectionError(ValueError):
    pass


def detect_encoding(path: Path, candidates=ENCODINGS) -> str:
    """First of UTF-8, CP1252 that decodes the WHOLE file (read in 8 MB blocks, memory stays flat).
    No silent fallback: if none decodes it, raise. Latin-1 maps every byte, so it would accept any input;
    pass --encoding latin-1 explicitly if you decide that is correct for a file."""
    for enc in candidates:
        try:
            with open(path, encoding=enc, newline="") as fh:
                while fh.read(8 * 1024 * 1024):
                    pass
            return enc
        except UnicodeDecodeError:
            continue
    raise EncodingDetectionError(f"{Path(path).name}: not valid {' or '.join(candidates)}; "
                                 "refusing to guess (use --encoding to override explicitly)")


def load_schedule(path: Path | None = None) -> dict | None:
    p = Path(path) if path else DEFAULT_SCHEDULE
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _hours(hhmm: str) -> float:
    h, m = hhmm.split(":")
    return int(h) + int(m) / 60.0


def label_matches(label: str, prefix: str) -> bool:
    """Whole-word prefix match on normalised keys: 'bot' matches 'Bot' but not 'Bottle'."""
    key, pre = normalize_label(label), normalize_label(prefix)
    return key == pre or key.startswith(pre + " ")


def schedule_for_label(label: str, schedule: dict | None) -> list[dict]:
    if not schedule:
        return []
    return [a for a in schedule["attacks"] if label_matches(label, a["dataset_label_prefix"])]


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


def reconcile_records(path: Path, enc: str) -> dict:
    """Independent logical-record count with the csv module (same quoting and skipinitialspace as the pandas read).
    Blank and whitespace-only lines are counted apart. `overlong` records have more fields than the header: pandas
    refuses them (strict) or skips them (lenient). `short` records are padded by pandas, so they are only reported."""
    header: list[str] = []
    out = {"records": 0, "blank_lines": 0, "short_records": 0, "overlong_records": 0, "first_overlong_line": None,
           "count_error": None}
    try:
        with open(path, encoding=enc, newline="") as fh:
            reader = csv.reader(fh, skipinitialspace=True)
            prev_line = 0
            for i, rec in enumerate(reader):
                start_line = prev_line + 1
                prev_line = reader.line_num
                if i == 0:
                    header = rec
                    continue
                if not rec or (len(rec) == 1 and not rec[0].strip()):
                    out["blank_lines"] += 1
                    continue
                out["records"] += 1
                if len(rec) > len(header):
                    out["overlong_records"] += 1
                    if out["first_overlong_line"] is None:
                        out["first_overlong_line"] = start_line
                elif len(rec) < len(header):
                    out["short_records"] += 1
    except csv.Error as exc:
        out["count_error"] = str(exc)[:200]
    out["header"] = [h.strip() for h in header]
    return out


def classify_release(info: dict) -> dict:
    """ORIGINAL / CORRECTED / INCONSISTENT / UNKNOWN from positive signals only.
    Absence of 'Attempted Category' alone is not a signal: other CIC exports lack it too."""
    original, corrected = [], []
    style = info.get("ip_header_style")
    if style == "original":
        original.append("IP headers 'Source IP'/'Destination IP'")
    elif style == "corrected":
        corrected.append("IP headers 'Src IP'/'Dst IP'")
    elif style == "mixed":
        original.append("IP header 'Source IP'/'Destination IP' (one of them)")
        corrected.append("IP header 'Src IP'/'Dst IP' (one of them)")
    if info.get("has_attempted_category"):
        corrected.append("'Attempted Category' column")
    fmt = info.get("date_format")
    if fmt == "slash":
        original.append("slash-style dates (d/m/Y or m/d/Y)")
    elif fmt == "iso":
        corrected.append("ISO dates")
    elif fmt == "mixed":
        original.append("slash-style dates in part of the file")
        corrected.append("ISO dates in part of the file")
    conflicts = []
    if original and corrected:
        conflicts = [f"original-style: {original}", f"corrected-style: {corrected}"]
    if info.get("encoding_error"):
        cls, why = "UNKNOWN", f"encoding could not be determined: {info['encoding_error']}"
    elif info.get("parse_error"):
        cls, why = "UNKNOWN", f"file did not parse in strict mode: {info['parse_error']}"
    elif conflicts:
        cls, why = "INCONSISTENT", "signals of both releases in one file"
    elif original:
        cls, why = "ORIGINAL", "only original-release signals (inferred signature, not verified): " + "; ".join(original)
    elif corrected:
        cls, why = "CORRECTED", "only corrected-release signals (inferred signature, not verified): " + "; ".join(corrected)
    else:
        cls, why = "UNKNOWN", "no positive signal for either release (e.g. no IP/timestamp columns)"
    return {"classification": cls, "reason": why, "signals_original": original, "signals_corrected": corrected,
            "conflicts": conflicts}


def inspect_file(path: Path, strict: bool = True, encoding: str | None = None) -> dict:
    """`encoding` is the explicit override (e.g. 'latin-1'); None means automatic UTF-8/CP1252 detection."""
    info = {"file": path.name, "size_mb": round(path.stat().st_size / 1024**2, 1), "encoding": None,
            "encoding_source": "override" if encoding else "detected", "encoding_error": None,
            "n_columns": 0, "header_columns": [], "duplicate_header_names": [], "records_total": 0, "blank_lines": 0,
            "short_records": 0, "ragged_records": 0, "ip_header_style": "none", "has_flow_id": False,
            "has_attempted_category": False, "has_timestamp": False, "has_label": False, "has_src_ip": False,
            "has_dst_ip": False, "missing_required": list(REQUIRED), "rows": 0, "parse_error": None,
            "count_error": None, "malformed_records": 0, "first_malformed_line": None, "records_not_returned_by_pandas": 0,
            "skipped_records": 0, "record_count_delta": 0, "reconciled": False, "first_timestamp_raw": None,
            "last_timestamp_raw": None, "blank_timestamps": 0, "unparsable_timestamps": 0, "max_hour_token": -1,
            "date_format": "unknown", "first_date_tokens": [], "second_date_tokens": [], "labels": {}}
    try:
        enc = encoding or detect_encoding(path)
        info["encoding"] = enc
        with open(path, encoding=enc, newline="") as fh:
            fh.read(1024)                                  # an explicit override that cannot decode is an error too
    except (EncodingDetectionError, UnicodeDecodeError, LookupError) as exc:
        info["encoding_error"] = str(exc)[:300]
        info["release_evidence"] = classify_release(info)
        return info
    rec = reconcile_records(path, enc)
    header = rec["header"]
    low = {h.lower() for h in header}
    canon = {canonical_header(h) for h in header}
    orig_ip, corr_ip = bool(low & ORIGINAL_IP_HEADERS), bool(low & CORRECTED_IP_HEADERS)
    info.update({"n_columns": len(header), "header_columns": header,
                 "duplicate_header_names": sorted({h for h in header if header.count(h) > 1}),
                 "records_total": rec["records"], "blank_lines": rec["blank_lines"], "short_records": rec["short_records"],
                 "ragged_records": rec["short_records"] + rec["overlong_records"], "count_error": rec["count_error"],
                 "malformed_records": rec["overlong_records"], "first_malformed_line": rec["first_overlong_line"],
                 "ip_header_style": "mixed" if orig_ip and corr_ip else "original" if orig_ip else "corrected" if corr_ip else "none",
                 "has_flow_id": "flow_id" in canon, "has_attempted_category": "attempted_category" in canon,
                 "has_timestamp": "timestamp" in canon, "has_label": "label" in canon,
                 "has_src_ip": "src_ip" in canon, "has_dst_ip": "dst_ip" in canon,
                 "missing_required": [k for k in REQUIRED if k not in canon]})
    ts_col = label_col = None
    first_raw = last_raw = None
    labels: dict[str, dict] = defaultdict(lambda: {"n": 0, "hmin": 99, "hmax": -1})
    date_tokens: dict[str, set] = {"t1": set(), "t2": set()}
    iso_seen = slash_seen = False
    max_hour, blank_ts, unparsable_ts = -1, 0, 0
    try:
        reader = pd.read_csv(path, encoding=enc, chunksize=CHUNK, low_memory=False, skipinitialspace=True,
                             dtype={0: "string"}, on_bad_lines="error" if strict else "skip")
        for chunk in reader:
            if ts_col is None:
                ts_col = find_column(chunk.columns, "timestamp")
                label_col = find_column(chunk.columns, "label")
            info["rows"] += len(chunk)
            if ts_col is None or label_col is None:
                continue
            ts = chunk[ts_col].astype("string")
            if first_raw is None and len(ts):
                first_raw = str(ts.iloc[0])
            if len(ts):
                last_raw = str(ts.iloc[-1])
            p = parts(ts)
            missing = p["hour"].isna()
            blank = ts.isna() | (ts.str.strip() == "")
            blank_ts += int(blank.sum())
            unparsable_ts += int((missing & ~blank).sum())
            ok = ~missing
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
    except pd.errors.ParserError as exc:
        info["parse_error"] = str(exc).splitlines()[0][:300]
        # Strict mode stops at the first malformed record. Pandas fails the whole chunk that contains it, so the
        # records it did not return include valid ones. `malformed_records` stays the exact independent count.
        info["records_not_returned_by_pandas"] = max(info["records_total"] - info["rows"], 0)
    delta = info["rows"] - info["records_total"]
    info["record_count_delta"] = delta
    info["skipped_records"] = max(-delta, 0) if (not strict and info["parse_error"] is None) else 0
    # exact equality, nothing else counts: an over-count (parser produced MORE rows than logical records) fails too
    info["reconciled"] = delta == 0 and info["parse_error"] is None and info["count_error"] is None
    info.update({"first_timestamp_raw": first_raw, "last_timestamp_raw": last_raw, "blank_timestamps": blank_ts,
                 "unparsable_timestamps": unparsable_ts, "max_hour_token": max_hour,
                 "date_format": "mixed" if iso_seen and slash_seen else "iso" if iso_seen else "slash" if slash_seen else "unknown",
                 "first_date_tokens": sorted(date_tokens["t1"]), "second_date_tokens": sorted(date_tokens["t2"]),
                 "labels": {k: {"n": v["n"], "hour_min": None if v["hmax"] < 0 else v["hmin"],
                                "hour_max": None if v["hmax"] < 0 else v["hmax"]} for k, v in sorted(labels.items())}})
    info["release_evidence"] = classify_release(info)
    return info


def date_order(files: list[dict]) -> tuple[str, str]:
    slash = [f for f in files if f.get("date_format") in ("slash", "mixed")]
    if not slash:
        return ("NOT_APPLICABLE", "not applicable (ISO dates)") if any(f.get("date_format") == "iso" for f in files) \
            else ("UNKNOWN", "unknown (no parsable dates)")
    t1 = set().union(*[set(f["first_date_tokens"]) for f in slash])
    t2 = set().union(*[set(f["second_date_tokens"]) for f in slash])
    if any(t > 12 for t in t1) and any(t > 12 for t in t2):
        return "CONFLICT", "CONFLICT: a value above 12 appears in both date fields"
    if any(t > 12 for t in t1):
        return "DAY_FIRST", "DAY-first (d/m/Y): a first-field value above 12 exists; pandas' default would misread these"
    if any(t > 12 for t in t2):
        return "MONTH_FIRST", "month-first (m/d/Y): a second-field value above 12 exists"
    if len(t1) > 1 and len(t2) == 1:
        return "DAY_FIRST", ("DAY-first (d/m/Y) inferred: the first field varies across days "
                             f"{sorted(t1)} while the second is constant {sorted(t2)} (assumes one capture month)")
    if len(t2) > 1 and len(t1) == 1:
        return "MONTH_FIRST", ("month-first (m/d/Y) inferred: the second field varies while the first is constant "
                               "(assumes one capture month)")
    return "AMBIGUOUS", "ambiguous: both date fields vary or neither does; needs files from more than one day"


def clock_status(files: list[dict], schedule: dict | None) -> tuple[str, str, list[str]]:
    mh = max((f.get("max_hour_token", -1) for f in files), default=-1)
    afternoon = sorted({a["dataset_label_prefix"] for a in (schedule or {}).get("attacks", [])
                        if _hours(a["start"]) >= AFTERNOON_FROM_HOUR})
    seen: dict[str, tuple[int, int]] = {}   # afternoon label -> (hour_min, hour_max) over files
    for f in files:
        for lab, d in f.get("labels", {}).items():
            if d["hour_max"] is None or not any(label_matches(lab, p) for p in afternoon):
                continue
            lo, hi = seen.get(lab, (99, -1))
            seen[lab] = (min(lo, d["hour_min"]), max(hi, d["hour_max"]))
    low = sorted(lab for lab, (_, hi) in seen.items() if hi <= 12)
    if mh < 0:
        return "UNDETERMINED", "UNDETERMINED: no parsable hour tokens", []
    if mh > 12 and low:
        return "CONFLICT", f"CONFLICT: hour tokens above 12 exist but afternoon-scheduled labels {low} never exceed 12", low
    if mh > 12:
        return "24H", "24-hour clock (hour tokens above 12 exist)", []
    if low:
        return "12H_SUSPECTED", ("12-HOUR clock without AM/PM suspected: max hour token <= 12 and afternoon-scheduled labels "
                                 f"{low} never exceed 12 (plausibility only: the schedule has no time zone)"), low
    return "UNDETERMINED", ("UNDETERMINED: max hour token <= 12 but no afternoon-scheduled label is present, so a 12-hour "
                            "clock cannot be told from a morning-only folder"), []


def verdict(files: list[dict], schedule: dict | None = None) -> dict:
    per_file = {f["file"]: f["release_evidence"]["classification"] for f in files}
    kinds = set(per_file.values())
    if "INCONSISTENT" in kinds:
        release, why = "INCONSISTENT", "at least one file carries signals of both releases"
    elif "UNKNOWN" in kinds:
        release, why = "UNKNOWN", "at least one file lacks evidence or failed to parse"
    elif kinds == {"ORIGINAL", "CORRECTED"}:
        release, why = "MIXED", "folder contains both original and corrected files"
    elif kinds == {"ORIGINAL"}:
        release, why = "ORIGINAL", "all files show only original-release signals"
    elif kinds == {"CORRECTED"}:
        release, why = "CORRECTED", "all files show only corrected-release signals"
    else:
        release, why = "UNKNOWN", "no files"
    order_status, order_text = date_order(files)
    clk_status, clk_text, clk_labels = clock_status(files, schedule)
    problems = []
    if release not in ("ORIGINAL", "CORRECTED"):
        problems.append(f"release verdict is {release}")
    for f in files:
        if f["encoding_error"]:
            problems.append(f"{f['file']}: encoding not determined ({f['encoding_error']})")
            continue
        if f["missing_required"]:
            problems.append(f"{f['file']}: missing adapter-required columns {f['missing_required']}")
        if f["parse_error"]:
            problems.append(f"{f['file']}: strict parse stopped at the first malformed record (line {f['first_malformed_line']}); "
                            f"pandas returned {f['rows']} of {f['records_total']} records before failing; "
                            f"{f['records_not_returned_by_pandas']} record(s) were not returned or evaluated, which can include valid "
                            f"records in the failing chunk (not all malformed; {f['malformed_records']} confirmed malformed)")
        if f["malformed_records"] and not f["parse_error"]:
            problems.append(f"{f['file']}: {f['malformed_records']} record(s) with more fields than the header "
                            f"(first at line {f['first_malformed_line']}); {f['skipped_records']} skipped by the lenient parse")
        if f["short_records"]:
            problems.append(f"{f['file']}: {f['short_records']} record(s) with fewer fields than the header")
        if f["record_count_delta"] > 0:
            problems.append(f"{f['file']}: parser produced {f['record_count_delta']} MORE row(s) than the independent record count (not reconciled)")
        if f["record_count_delta"] < 0 and not f["parse_error"] and not f["malformed_records"]:
            problems.append(f"{f['file']}: parser produced {-f['record_count_delta']} FEWER row(s) than the independent record count, unexplained by over-long records")
        if f["count_error"]:
            problems.append(f"{f['file']}: independent record count failed ({f['count_error']})")
        if f["unparsable_timestamps"]:
            problems.append(f"{f['file']}: {f['unparsable_timestamps']} non-blank timestamp(s) match neither known format")
    open_questions = []
    if order_status in ("AMBIGUOUS", "CONFLICT", "UNKNOWN"):
        open_questions.append(f"date order {order_status}")
    if clk_status in ("UNDETERMINED", "CONFLICT", "12H_SUSPECTED"):
        open_questions.append(f"clock {clk_status}")
    return {"release": release, "release_reason": why, "per_file_release": per_file,
            "date_order_status": order_status, "date_order": order_text,
            "clock_status": clk_status, "clock": clk_text, "clock_evidence_labels": clk_labels,
            "max_hour_token_overall": max((f.get("max_hour_token", -1) for f in files), default=-1),
            "release_basis": "inferred signature (header style, Attempted Category, date style); not verified against downloaded files or provenance",
            "header_normalizer": NORMALIZER,
            "undecodable_files": [f["file"] for f in files if f["encoding_error"]],
            "non_utf8_files": [f["file"] for f in files if f["encoding"] not in ("utf-8", None)],
            "files_with_duplicate_header_names": [f["file"] for f in files if f["duplicate_header_names"]],
            "files_missing_required": [f["file"] for f in files if f["missing_required"]],
            "total_rows": sum(f["rows"] for f in files), "total_records": sum(f["records_total"] for f in files),
            "clean": not problems, "problems": problems, "open_questions_for_loader": open_questions}


def plausibility(label: str, d: dict, schedule: dict | None) -> str:
    entries = schedule_for_label(label, schedule)
    if not entries or d["hour_min"] is None:
        return ""
    lo, hi = min(_hours(a["start"]) for a in entries), max(_hours(a["end"]) for a in entries)
    ok = d["hour_min"] >= int(lo) and d["hour_max"] <= int(hi)
    kind = "envelope" if any(a["kind"] == "envelope" for a in entries) or len(entries) > 1 else "window"
    return f"published {kind} {int(lo):02d}:{int((lo % 1) * 60 + 0.5):02d}-{int(hi):02d}:{int((hi % 1) * 60 + 0.5):02d}: " \
           + ("within (plausibility only)" if ok else "OUTSIDE (look at date order, clock and time zone; not proof either way)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lenient", action="store_true", help="skip and count malformed records instead of stopping at the first (exit code stays non-zero)")
    ap.add_argument("--encoding", default=None, help="explicit encoding for every file (e.g. latin-1); default is UTF-8 then CP1252, failing if neither decodes")
    ap.add_argument("--schedule", default=None, help="schedule JSON (default configs/datasets/cic_ids2017_schedule.json)")
    a = ap.parse_args(argv)
    paths = sorted(Path(a.folder).rglob("*.csv"))
    if not paths:
        print(f"No CSV files under {a.folder}. Extract the ZIP first.")
        return 2
    schedule = load_schedule(a.schedule)
    if schedule is None:
        print("note: schedule JSON not found; clock evidence will be UNDETERMINED")
    files = []
    for p in paths:
        print(f"... {p.name}", flush=True)
        files.append(inspect_file(p, strict=not a.lenient, encoding=a.encoding))
    v = verdict(files, schedule)
    print("\n=== PER FILE ===")
    for f in files:
        ev = f["release_evidence"]
        print(f"{f['file']}: {f['rows']:,} rows of {f['records_total']:,} records, {f['n_columns']} cols, {f['size_mb']} MB, "
              f"encoding={f['encoding']} ({f['encoding_source']})")
        print(f"    header: ip_style={f['ip_header_style']}, attempted_category={f['has_attempted_category']}, "
              f"flow_id={f['has_flow_id']}, missing_required={f['missing_required'] or 'none'}, "
              f"dup_headers={f['duplicate_header_names'] or 'none'}")
        print(f"    dates: format={f['date_format']}, max_hour={f['max_hour_token']}, first_ts={f['first_timestamp_raw']!r}, "
              f"blank_ts={f['blank_timestamps']}, unparsable_ts={f['unparsable_timestamps']}")
        print(f"    integrity: records={f['records_total']:,} parsed={f['rows']:,} delta={f['record_count_delta']:+d} reconciled={f['reconciled']}, "
              f"overlong={f['malformed_records']} (first line {f['first_malformed_line']}), short={f['short_records']}, "
              f"not_returned_by_pandas={f['records_not_returned_by_pandas']}, blank_lines={f['blank_lines']}, parse_error={f['parse_error'] or 'none'}")
        if f["encoding_error"]:
            print(f"    ENCODING ERROR: {f['encoding_error']}")
        print(f"    release: {ev['classification']} ({ev['reason']})")
        for lab, d in f.get("labels", {}).items():
            print(f"      {lab!r:34} n={d['n']:>9,}  hours in file {d['hour_min']}-{d['hour_max']}   {plausibility(lab, d, schedule)}")
    print("\n=== VERDICT ===")
    for k, val in v.items():
        print(f"{k}: {val}")
    print("\nExit 0 means the release classification is unambiguous and the files parse. It does NOT mean timestamps are valid.")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"verdict": v, "files": files, "lenient": a.lenient}, indent=2, default=str), encoding="utf-8")
        print(f"\nwritten: {a.out}")
    return 0 if v["clean"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
