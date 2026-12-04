"""Read-only inspector for CIC-IDS2017 CSVs. Needs only pandas; does not import nids_core.

    python scripts/inspect_cic_release.py data/raw/CIC-IDS2017 [--out reports/cic_release_inspection.json] [--lenient]

Questions it answers BEFORE any training, from the files themselves:
  1. Encoding per file (the original Thursday web-attack file is not UTF-8).
  2. Release per file: ORIGINAL / CORRECTED / INCONSISTENT / UNKNOWN, with the evidence for each call.
     Folder verdict adds MIXED. A folder with an UNKNOWN, MIXED or INCONSISTENT file is NOT clean.
     These classes are an INFERRED SIGNATURE (header style, 'Attempted Category', date style). They have not been
     verified against downloaded release files or their provenance (checksums, source URL).
  3. Timestamp validity: every value is validated as a WHOLE string (hour 0-23, minute and second 0-59, real calendar
     dates including leap days, no trailing text). ISO dates get the same clock checks as slash dates.
  4. Day-first or month-first slash dates. Only a value that is a real date in ONE reading is evidence; otherwise
     the order is AMBIGUOUS (with a clearly labelled hint) and an explicit rule must settle it. Never guessed.
  5. Clock EVIDENCE: 24H_PLAUSIBLE needs an afternoon-scheduled label whose rows sit inside its own published weekday
     and minute-level window, with nothing contradicting it. Mixed low/high-hour representations within a label,
     contradictions and invalid timestamps give CONFLICT / 12H_SUSPECTED / INVALID. Even 24H_PLAUSIBLE is only
     plausibility: the schedule is approximate, unverified and has no time zone, so the clock CONVENTION is never
     established here; it needs an explicit, documented timestamp rule (see nids_core.datasets.timestamp_rule).
Structure checks: adapter-contract columns (incl. destination IP), parsed rows reconciled for EXACT equality
against an independent logical-record count (over- and under-counts both fail), blank vs invalid timestamps.
Encoding: UTF-8 then CP1252 only. If neither decodes the file, detection FAILS (the file is UNKNOWN and not
clean); Latin-1 decodes every byte string and would hide invalid input, so it is used only through the explicit
--encoding override.

STRICT (default): the first malformed record stops that file (classification UNKNOWN). Records pandas did not
return are reported as `records_not_returned_by_pandas`. Pandas fails a whole chunk, so this count can include
valid records before the malformed one; it is not a count of malformed records (`malformed_records` is).
--lenient: records with more fields than the header are skipped and COUNTED so the other evidence is still shown;
the exit code is still non-zero. Nothing is ever skipped silently.

Exit codes: 0 release verdict clean | 2 no CSV files | 3 completed but NOT clean.
Exit 0 means: the release classification is unambiguous, the files decode and reconcile, and every timestamp passed the
whole-string component checks (no invalid or blank values). It does NOT mean the clock convention or the slash date
order is resolved; read clock_status and date_order_status in the verdict. The published schedule is a plausibility
reference only (no time zone, mixed AM/PM notation, approximate windows).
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

try:   # the ONE timestamp validator, shared with nids_core.audit; the inspector must run from a checkout of the repo
    from nids_core.datasets.records import fully_empty_record_mask

    from nids_core.datasets.ingest_policy import BLANK_TIMESTAMP, EMPTY_RECORD, empty_row_mask, parse_allowed_row_loss

    from nids_core.datasets.schedule import ScheduleError, validate_schedule
    from nids_core.datasets.timestamps import analyse_timestamps, weekday_bit
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"Run this script from a checkout of the repository (nids_core must be importable): {exc}") from exc
REQUIRED = ("timestamp", "label", "src_ip", "dst_ip")     # == CICIDS2017Adapter.required_columns (tested)


_WEEKDAY_PREFIX = re.compile(
    r"^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)-WorkingHours(?:[-.]|$)",
    re.IGNORECASE,
)


def filename_weekday(filename: str) -> str | None:
    """Read a weekday only from the canonical '<Weekday>-WorkingHours' filename prefix."""
    match = _WEEKDAY_PREFIX.match(Path(filename).name)
    return match.group(1).capitalize() if match else None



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
    """The schedule, validated by the same rules as the plots (ScheduleError on a missing/misspelled weekday etc.)."""
    p = Path(path) if path else DEFAULT_SCHEDULE
    if not p.exists():
        return None
    return checked_schedule(json.loads(p.read_text(encoding="utf-8")))


def checked_schedule(schedule: dict | None) -> dict | None:
    if schedule is not None:
        validate_schedule(schedule)
    return schedule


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


_DEFAULT_SCHEDULE = object()


def inspect_file(path: Path, strict: bool = True, encoding: str | None = None, schedule=_DEFAULT_SCHEDULE) -> dict:
    """`encoding` is the explicit override (e.g. 'latin-1'); None means automatic UTF-8/CP1252 detection.
    `schedule` selects which labels get minute-and-weekday evidence recorded (default: the repository schedule)."""
    if schedule is _DEFAULT_SCHEDULE:
        schedule = load_schedule()
    else:
        schedule = checked_schedule(schedule)
    info = {"file": path.name, "size_mb": round(path.stat().st_size / 1024**2, 1), "encoding": None,
            "encoding_source": "override" if encoding else "detected", "encoding_error": None,
            "n_columns": 0, "header_columns": [], "duplicate_header_names": [], "records_total": 0, "blank_lines": 0,
            "short_records": 0, "ragged_records": 0, "ip_header_style": "none", "has_flow_id": False,
            "has_attempted_category": False, "has_timestamp": False, "has_label": False, "has_src_ip": False,
            "has_dst_ip": False, "missing_required": list(REQUIRED), "rows": 0, "parse_error": None,
            "count_error": None, "malformed_records": 0, "first_malformed_line": None, "records_not_returned_by_pandas": 0,
            "skipped_records": 0, "record_count_delta": 0, "reconciled": False, "first_timestamp_raw": None,
            "last_timestamp_raw": None, "blank_timestamps": 0, "blank_empty_records": 0, "blank_with_data": 0,
            "blank_with_data_labels": {}, "invalid_timestamps": 0, "invalid_reasons": {},
            "timestamp_shapes": {"iso": 0, "slash": 0, "unrecognised": 0}, "valid_timestamps": 0,
            "slash_order_counts": {"dayfirst_only": 0, "monthfirst_only": 0, "both": 0}, "max_hour_token": -1,
            "date_format": "unknown", "first_date_tokens": [], "second_date_tokens": [], "labels": {}, "min_hour_token": -1}
    filename_day = filename_weekday(path.name)
    info["data_rows"] = 0
    info["empty_records"] = 0
    info["filename_weekday"] = filename_day
    info["filename_weekday_evidence"] = {
        "dayfirst_matches": 0, "dayfirst_mismatches": 0,
        "monthfirst_matches": 0, "monthfirst_mismatches": 0,
    }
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
    labels: dict[str, dict] = defaultdict(lambda: {"n": 0, "hours": defaultdict(int), "slots": defaultdict(int)})
    date_tokens: dict[str, set] = {"t1": set(), "t2": set()}
    shapes = {"iso": 0, "slash": 0, "unrecognised": 0}
    reasons = {"hour_out_of_range": 0, "minute_out_of_range": 0, "second_out_of_range": 0,
               "invalid_calendar_date": 0, "unrecognised_format": 0}
    order = {"dayfirst_only": 0, "monthfirst_only": 0, "both": 0}
    max_hour, blank_ts, invalid_ts, valid_ts = -1, 0, 0, 0
    blank_empty, blank_data = 0, 0
    blank_data_labels: dict[str, int] = defaultdict(int)
    try:
        reader = pd.read_csv(path, encoding=enc, chunksize=CHUNK, low_memory=False, skipinitialspace=True,
                             dtype={0: "string"}, on_bad_lines="error" if strict else "skip")
        for chunk in reader:
            if ts_col is None:
                ts_col = find_column(chunk.columns, "timestamp")
                label_col = find_column(chunk.columns, "label")
            info["rows"] += len(chunk)
            empty_rows = fully_empty_record_mask(chunk)
            info["empty_records"] += int(empty_rows.sum())
            data = chunk.loc[~empty_rows]
            info["data_rows"] += len(data)
            if ts_col is None or label_col is None or data.empty:
                continue
            ts = data[ts_col].astype("string")
            if first_raw is None and len(ts):
                first_raw = str(ts.iloc[0])
            if len(ts):
                last_raw = str(ts.iloc[-1])
            an = analyse_timestamps(ts)
            blank = an["kind"] == "blank"
            bad = ~an["valid"] & ~blank
            blank_ts += int(blank.sum())
            if blank.any():                                    # read-only classification: is anything else in the blank rows?
                empty = empty_row_mask(chunk, blank.to_numpy())
                blank_empty += int(empty.sum())
                with_data = blank.to_numpy() & ~empty
                blank_data += int(with_data.sum())
                for name, cnt in chunk.loc[with_data, label_col].astype("string").str.strip().value_counts(dropna=False).items():
                    blank_data_labels[str(name)] += int(cnt)
            invalid_ts += int(bad.sum())
            valid_ts += int(an["valid"].sum())
            for k in shapes:
                shapes[k] += int((an["kind"] == k).sum())
            reasons["hour_out_of_range"] += int((an["r_hour"] & bad).sum())
            reasons["minute_out_of_range"] += int((an["r_minute"] & bad).sum())
            reasons["second_out_of_range"] += int((an["r_second"] & bad).sum())
            reasons["invalid_calendar_date"] += int((an["r_calendar"] & bad).sum())
            reasons["unrecognised_format"] += int((an["r_format"] & bad).sum())
            good = an["valid"]
            if good.any():
                max_hour = max(max_hour, int(an.loc[good, "hour"].max()))
                sl = good & (an["kind"] == "slash")
                df_only = sl & an["date_dayfirst"] & ~an["date_monthfirst"]
                mf_only = sl & an["date_monthfirst"] & ~an["date_dayfirst"]
                both = sl & an["date_dayfirst"] & an["date_monthfirst"]
                order["dayfirst_only"] += int(df_only.sum())
                order["monthfirst_only"] += int(mf_only.sum())
                order["both"] += int(both.sum())
                date_tokens["t1"] |= set(an.loc[both, "tok1"].astype(int))
                date_tokens["t2"] |= set(an.loc[both, "tok2"].astype(int))
            if filename_day is not None:
                ambiguous_slash = good & (an["kind"] == "slash") & an["date_dayfirst"] & an["date_monthfirst"]
                expected_weekday = weekday_bit(filename_day)
                evidence = info["filename_weekday_evidence"]
                day_match = ambiguous_slash & (an["wd_dayfirst"] == expected_weekday)
                month_match = ambiguous_slash & (an["wd_monthfirst"] == expected_weekday)
                evidence["dayfirst_matches"] += int(day_match.sum())
                evidence["dayfirst_mismatches"] += int((ambiguous_slash & ~day_match).sum())
                evidence["monthfirst_matches"] += int(month_match.sum())
                evidence["monthfirst_mismatches"] += int((ambiguous_slash & ~month_match).sum())

            lab = data[label_col].astype("string").str.strip()
            frame = pd.DataFrame({"lab": lab, "h": an["hour"].where(good), "wd": an["wd_mask"].where(good),
                                  "mod": an["minute_of_day"].where(good)})
            for name, g in frame.groupby("lab", dropna=False):
                d = labels[str(name)]
                d["n"] += len(g)
                for h, cnt in g["h"].dropna().astype(int).value_counts().items():
                    d["hours"][int(h)] += int(cnt)
                if schedule_for_label(str(name), schedule):       # minute + weekday evidence only where a schedule row exists
                    for (wd, mod_), cnt in g.dropna(subset=["wd", "mod"]).groupby(["wd", "mod"]).size().items():
                        d["slots"][f"{int(wd)}:{int(mod_)}"] += int(cnt)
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
                 "blank_empty_records": blank_empty, "blank_with_data": blank_data,
                 "blank_with_data_labels": dict(sorted(blank_data_labels.items(), key=lambda kv: -kv[1])[:20]),
                 "invalid_timestamps": invalid_ts, "invalid_reasons": {k: v for k, v in reasons.items() if v},
                 "valid_timestamps": valid_ts, "timestamp_shapes": shapes, "slash_order_counts": order,
                 "max_hour_token": max_hour,
                 "min_hour_token": min((hour for label_data in labels.values() for hour in label_data["hours"]), default=-1),
                 "date_format": ("mixed" if shapes["iso"] and shapes["slash"] else "iso" if shapes["iso"]
                                 else "slash" if shapes["slash"] else "unknown"),
                 "first_date_tokens": sorted(date_tokens["t1"]), "second_date_tokens": sorted(date_tokens["t2"]),
                 "labels": {k: {"n": v["n"], "hours": {str(h): c for h, c in sorted(v["hours"].items())},
                                "slots": dict(v["slots"]),
                                "hour_min": min(v["hours"]) if v["hours"] else None,
                                "hour_max": max(v["hours"]) if v["hours"] else None} for k, v in sorted(labels.items())}})
    info["release_evidence"] = classify_release(info)
    return info


def date_order(files: list[dict]) -> tuple[str, str, str | None]:
    """(status, text, hint). Slash dates are never resolved by an uncorroborated heuristic.

    DAY_FIRST / MONTH_FIRST require hard evidence: a value valid in only one calendar reading, or (when every
    slash date is valid both ways) complete agreement between one candidate reading and canonical
    '<Weekday>-WorkingHours' filename metadata with at least one mismatch under the alternative. Generic
    filenames, partial agreement, or contradictory evidence remain AMBIGUOUS / CONFLICT."""
    slash = [f for f in files if f["slash_order_counts"]["dayfirst_only"] + f["slash_order_counts"]["monthfirst_only"]
             + f["slash_order_counts"]["both"] > 0]
    if not slash:
        if any(f["timestamp_shapes"]["iso"] and f["valid_timestamps"] for f in files):
            return "NOT_APPLICABLE", "not applicable (ISO dates)", None
        return "UNKNOWN", "unknown (no valid slash-style dates)", None
    df = sum(f["slash_order_counts"]["dayfirst_only"] for f in slash)
    mf = sum(f["slash_order_counts"]["monthfirst_only"] for f in slash)
    if df and mf:
        return "CONFLICT", f"CONFLICT: {df} value(s) are real dates only day-first and {mf} only month-first", None
    if df:
        return "DAY_FIRST", f"DAY-first (d/m/Y): {df} value(s) are real calendar dates only when read day-first", None
    if mf:
        return "MONTH_FIRST", f"month-first (m/d/Y): {mf} value(s) are real calendar dates only when read month-first", None
    weekday_files = [f for f in slash if f.get("filename_weekday")]
    df_match = sum(f["filename_weekday_evidence"]["dayfirst_matches"] for f in weekday_files)
    df_miss = sum(f["filename_weekday_evidence"]["dayfirst_mismatches"] for f in weekday_files)
    mf_match = sum(f["filename_weekday_evidence"]["monthfirst_matches"] for f in weekday_files)
    mf_miss = sum(f["filename_weekday_evidence"]["monthfirst_mismatches"] for f in weekday_files)
    # Canonical CIC filenames encode the capture weekday. Use that independent metadata only
    # when one candidate order matches every ambiguous date and the alternative contradicts at least one.
    if df_match and df_miss == 0 and mf_miss > 0:
        return "DAY_FIRST", (
            f"DAY-first (d/m/Y): {df_match:,} ambiguous-date row(s) match their canonical WorkingHours "
            f"filename weekday; month-first has {mf_miss:,} weekday mismatch(es)"
        ), None
    if mf_match and mf_miss == 0 and df_miss > 0:
        return "MONTH_FIRST", (
            f"MONTH-first (m/d/Y): {mf_match:,} ambiguous-date row(s) match their canonical WorkingHours "
            f"filename weekday; day-first has {df_miss:,} weekday mismatch(es)"
        ), None

    t1 = set().union(*[set(f["first_date_tokens"]) for f in slash])
    t2 = set().union(*[set(f["second_date_tokens"]) for f in slash])
    hint = None
    if len(t1) > 1 and len(t2) == 1:
        hint = "DAY_FIRST"
    elif len(t2) > 1 and len(t1) == 1:
        hint = "MONTH_FIRST"
    text = ("AMBIGUOUS: every slash date is a real date read either way (first field values "
            f"{sorted(t1)}, second field values {sorted(t2)})")
    if hint:
        text += (f"; hint only: the {'first' if hint == 'DAY_FIRST' else 'second'} field varies across days while the other is "
                 "constant, which suggests " + ("day-first" if hint == "DAY_FIRST" else "month-first") +
                 " IF all files are from one month. That is not evidence; an explicit rule must decide")
    return "AMBIGUOUS", text, hint


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def label_clock_evidence(slots: dict[str, int], entry: dict) -> dict:
    """One label's rows against its OWN published row: the right weekday AND the complete interval, at minute resolution.

    slots maps 'weekday-mask:minute-of-day' to a row count. A slash date whose order is open can be two different
    weekdays; the inspector does not know the order, so such a row is NEVER positive (or 12-hour) evidence: if the
    published weekday is one of its readings it is counted as `unresolved_weekday`, neither confirming nor contradicting.
    in_window     the date can only be the published weekday AND start <= time <= end (end minute inclusive)
    shifted_12h   the date can only be the published weekday AND time + 12 h falls inside the window (12-hour clock)
    Verdicts: SHIFTED_12H needs shifted rows ONLY (no in_window, wrong_weekday, other or unresolved row beside them); shifted rows
    beside any of those are PARTIAL_SHIFTED (inconclusive, never a veto); in_window + shifted is MIXED (a genuine conflict).
    wrong_weekday the time (or time + 12 h) fits, but no reading of the date is the published weekday
    unresolved_weekday  the time fits, one reading of the date is the published weekday and another reading is not
    other         everything else (time zone offset, schedule inaccuracy, ...)
    Plausibility only: the schedule is approximate, has no time zone, and its authors' windows are reported as inaccurate."""
    day_bit = weekday_bit(entry["day"])
    lo, hi = _minutes(entry["start"]), _minutes(entry["end"])
    inside = shifted = wrong = other = unresolved = 0
    for key, c in slots.items():
        mask, minute = (int(x) for x in key.split(":"))
        fits, fits_shifted = lo <= minute <= hi, lo <= minute + 720 <= hi
        only_published_day = mask == day_bit                # one reading, or every reading gives the same weekday
        if (fits or fits_shifted) and mask & day_bit and not only_published_day:
            unresolved += c                                  # the date order decides the weekday, and it is not known here
        elif only_published_day and fits:
            inside += c
        elif only_published_day and fits_shifted:
            shifted += c
        elif fits or fits_shifted:
            wrong += c
        else:
            other += c
    if inside and shifted:
        verdict_ = "MIXED"
    elif shifted and not (inside or wrong or other or unresolved):
        verdict_ = "SHIFTED_12H"             # ONLY clean, consistent shifted evidence is a hard contradiction
    elif shifted:
        verdict_ = "PARTIAL_SHIFTED"         # shifted rows beside wrong-weekday / other / unresolved rows: inconclusive
    elif inside and not (shifted or wrong or other or unresolved):
        verdict_ = "IN_WINDOW"
    elif inside:
        verdict_ = "PARTIAL"                 # some rows right, some not: neither confirms nor contradicts
    elif unresolved and not (wrong or other):
        verdict_ = "AMBIGUOUS_WEEKDAY"       # only rows whose weekday depends on the unknown date order
    elif wrong:
        verdict_ = "WRONG_WEEKDAY"
    elif other:
        verdict_ = "OFFSET_OR_INACCURATE"
    else:
        verdict_ = "NO_DATA"
    return {"day": entry["day"], "window": f"{entry['start']}-{entry['end']}", "in_window": inside, "shifted_12h": shifted,
            "wrong_weekday": wrong, "other": other, "unresolved_weekday": unresolved, "verdict": verdict_}


def clock_status(files: list[dict], schedule: dict | None) -> tuple[str, str, dict]:
    """What the DATA suggests about the clock. This is EVIDENCE, never the convention.

    CONTRADICTIONS block: INVALID, CONFLICT (mixed or contradictory), 12H_SUSPECTED. 24H_PLAUSIBLE means an
    afternoon-scheduled label (published start 13:00 or later) sits entirely inside its own published weekday and
    minute-level window with nothing contradicting it. It is a necessary condition only: the schedule is approximate,
    unverified and has no time zone, so it can never establish the clock by itself; the gate also needs a declared rule."""
    invalid = sum(f["invalid_timestamps"] for f in files)
    if invalid:
        return "INVALID", f"INVALID: {invalid} timestamp(s) are not valid timestamps, so the clock cannot be assessed", {}
    if max((f.get("max_hour_token", -1) for f in files), default=-1) < 0:
        return "UNDETERMINED", "UNDETERMINED: no valid hour tokens", {}
    totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for f in files:
        for lab, d in f.get("labels", {}).items():
            for key, c in d.get("slots", {}).items():
                totals[lab][key] += c
    ev = {}
    for lab, slots in totals.items():
        entries = schedule_for_label(lab, schedule)
        if len(entries) == 1 and _hours(entries[0]["start"]) >= AFTERNOON_FROM_HOUR:
            ev[lab] = label_clock_evidence(slots, entries[0])
    kinds = {e["verdict"] for e in ev.values()}
    mixed = sorted(k for k, e in ev.items() if e["verdict"] == "MIXED")
    shifted = sorted(k for k, e in ev.items() if e["verdict"] == "SHIFTED_12H")
    ok = sorted(k for k, e in ev.items() if e["verdict"] == "IN_WINDOW")
    if mixed:
        return "CONFLICT", (f"CONFLICT: label(s) {mixed} contain both rows inside their published afternoon window and rows "
                            "12 hours earlier: mixed 12-hour and 24-hour representations"), ev
    if shifted and ok:
        return "CONFLICT", (f"CONFLICT: afternoon label(s) {ok} are inside their windows but {shifted} sit 12 hours earlier: "
                            "contradictory clock evidence"), ev
    if shifted:
        return "12H_SUSPECTED", ("12-HOUR clock without AM/PM suspected: afternoon-scheduled label(s) "
                                 f"{shifted} appear 12 hours before their published window (plausibility only: the schedule has "
                                 "no time zone and its windows are approximate)"), ev
    if ok:
        return "24H_PLAUSIBLE", (f"24-hour clock plausible: afternoon-scheduled label(s) {ok} lie inside their own published "
                                 "weekday and minute window and nothing contradicts them. Plausibility only: this does NOT establish "
                                 "the clock convention; a declared timestamp rule is still required"), ev
    if not kinds:
        return "UNDETERMINED", ("UNDETERMINED: no afternoon-scheduled label is present, so a 12-hour clock cannot be told "
                                "from a 24-hour one"), ev
    return "UNDETERMINED", (f"UNDETERMINED: afternoon-scheduled label(s) {sorted(ev)} are not cleanly inside their published "
                            "weekday and window (partial, wrong weekday, offset or inaccurate schedule) and show no 12-hour shift"), ev


def verdict(files: list[dict], schedule: dict | None = None, allowed_row_loss: dict | None = None) -> dict:
    """`allowed_row_loss` is the profile's `ingestion.allowed_row_loss` (raw mapping). Default: none, so any blank timestamp
    is a problem. Only entirely empty records and blank-timestamp rows can be waived, and only as documented there."""
    policy = parse_allowed_row_loss(allowed_row_loss)
    waived: list[str] = []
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
    order_status, order_text, order_hint = date_order(files)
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
        if f["invalid_timestamps"]:
            problems.append(f"{f['file']}: {f['invalid_timestamps']} invalid timestamp(s) {f['invalid_reasons']} "
                            "(a value counts once, whole string validated)")
        if f["blank_timestamps"]:
            problems.append(f"{f['file']}: {f['blank_timestamps']} blank timestamp(s); default allowed row loss is zero")
        if f["valid_timestamps"] == 0 and f["data_rows"] and not f["missing_required"]:

            parts = {EMPTY_RECORD: f["blank_empty_records"], BLANK_TIMESTAMP: f["blank_with_data"]}
            detail = (f"{f['blank_empty_records']} entirely empty record(s), {f['blank_with_data']} row(s) with data in other fields"
                      + (f" (labels {f['blank_with_data_labels']})" if f["blank_with_data"] else ""))
            pct = f"{f['blank_timestamps'] / max(f['rows'], 1):.2%} of {f['rows']:,} rows"
            refused = [c for c, n in parts.items() if n and not (c in policy and policy[c].permits(n, f["rows"]))]
            if refused:
                problems.append(f"{f['file']}: {f['blank_timestamps']} blank timestamp(s) = {pct}: {detail}; "
                                "default allowed row loss is zero")
            else:
                waived.append(f"{f['file']}: {f['blank_timestamps']} blank timestamp(s) = {pct} ({detail}) are rejected under the "
                              "profile's documented allowance: " + "; ".join(f"{c}: {policy[c].rationale}" for c, n in parts.items() if n))
        if f["valid_timestamps"] == 0 and f["rows"] and not f["missing_required"]:
            problems.append(f"{f['file']}: no valid timestamp in any row")
    open_questions = []
    if order_status in ("AMBIGUOUS", "CONFLICT", "UNKNOWN"):
        open_questions.append(f"date order {order_status}")
    open_questions.append(f"clock {clk_status} (schedule plausibility never establishes the convention; a declared rule is required)")
    return {"release": release, "release_reason": why, "per_file_release": per_file,
            "date_order_status": order_status, "date_order": order_text, "date_order_hint": order_hint,
            "clock_status": clk_status, "clock": clk_text, "clock_evidence_by_label": clk_labels,
            "invalid_timestamps_total": sum(f["invalid_timestamps"] for f in files),
            "blank_timestamps_total": sum(f["blank_timestamps"] for f in files),
            "empty_records_total": sum(f.get("empty_records", 0) for f in files),
            "total_data_rows": sum(f.get("data_rows", f["rows"]) for f in files),
            "min_hour_token_overall": min(
                (f.get("min_hour_token", -1) for f in files if f.get("min_hour_token", -1) >= 0),
                default=-1,
            ),
            "row_loss_waived": waived,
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
    if len(entries) != 1 or not d.get("slots"):
        return ""
    e = label_clock_evidence(d["slots"], entries[0])
    shifted = f" shifted_12h={e['shifted_12h']}" if _hours(entries[0]["start"]) >= AFTERNOON_FROM_HOUR else ""
    return (f"published {e['day']} {e['window']}: in_window={e['in_window']}{shifted} wrong_weekday={e['wrong_weekday']} "
            f"unresolved_weekday={e['unresolved_weekday']} other={e['other']} -> {e['verdict']} (plausibility only, not proof either way)")


def profile_allowed_row_loss(dataset_id: str = "cic_ids2017") -> dict | None:
    """The row-loss allowance the shipped profile documents (None = none). Read-only: the inspector never edits it."""
    from nids_core.datasets import load_dataset_config
    return (load_dataset_config(dataset_id).get("ingestion") or {}).get("allowed_row_loss")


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
    try:
        schedule = load_schedule(a.schedule)
    except ScheduleError as exc:
        print(f"Schedule file is invalid: {exc}")
        return 2
    if schedule is None:
        print("note: schedule JSON not found; clock evidence will be UNDETERMINED")
    files = []
    for p in paths:
        print(f"... {p.name}", flush=True)
        files.append(inspect_file(p, strict=not a.lenient, encoding=a.encoding, schedule=schedule))
    v = verdict(files, schedule, profile_allowed_row_loss())
    print("\n=== PER FILE ===")
    for f in files:
        ev = f["release_evidence"]
        print(f"{f['file']}: {f['rows']:,} rows of {f['records_total']:,} records, {f['n_columns']} cols, {f['size_mb']} MB, "
              f"encoding={f['encoding']} ({f['encoding_source']})")
        print(f"    header: ip_style={f['ip_header_style']}, attempted_category={f['has_attempted_category']}, "
              f"flow_id={f['has_flow_id']}, missing_required={f['missing_required'] or 'none'}, "
              f"dup_headers={f['duplicate_header_names'] or 'none'}")
        print(f"    dates: format={f['date_format']}, valid={f['valid_timestamps']:,}, "
              f"hour_range={f['min_hour_token']}-{f['max_hour_token']}, "
              f"first_ts={f['first_timestamp_raw']!r}, blank_data_rows={f['blank_timestamps']}, "
              f"empty_records={f['empty_records']:,}, invalid={f['invalid_timestamps']} {f['invalid_reasons']}, "
        print(f"    dates: format={f['date_format']}, valid={f['valid_timestamps']:,}, max_hour={f['max_hour_token']}, "
              f"first_ts={f['first_timestamp_raw']!r}, blank={f['blank_timestamps']} (empty records {f['blank_empty_records']}, "
              f"with data {f['blank_with_data']} {f['blank_with_data_labels'] or ''}), invalid={f['invalid_timestamps']} {f['invalid_reasons']}, "
              f"slash_order={f['slash_order_counts']}")
        if f["filename_weekday"]:
            print(f"    filename weekday evidence: {f['filename_weekday']} {f['filename_weekday_evidence']}")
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
    print("\nExit 0 means: the release classification is unambiguous, the files decode and reconcile, and every timestamp passed the "
          "component checks.\nIt does NOT mean the clock convention or the slash date order is resolved: read clock_status and "
          "date_order_status. Schedule agreement is plausibility only.")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"verdict": v, "files": files, "lenient": a.lenient}, indent=2, default=str), encoding="utf-8")
        print(f"\nwritten: {a.out}")
    return 0 if v["clean"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
