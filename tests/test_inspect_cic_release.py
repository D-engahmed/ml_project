import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("inspect_cic_release", ROOT / "scripts" / "inspect_cic_release.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

HEAD_ORIG = "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp, Flow Duration, Fwd Header Length, Fwd Header Length, Label"
HEAD_CORR = "Flow ID,Src IP,Src Port,Dst IP,Dst Port,Timestamp,Flow Duration,Fwd Header Length,Label,Attempted Category"
SCHED = mod.load_schedule()


def write(path, rows, head=HEAD_ORIG, enc="cp1252"):
    path.write_bytes(("\n".join([head] + rows) + "\n").encode(enc))


def run(folder, strict=True):
    return mod.verdict([mod.inspect_file(p, strict=strict) for p in sorted(folder.glob("*.csv"))], SCHED)


@pytest.fixture()
def original_style(tmp_path):
    # day-first, 12-hour clock without AM/PM (afternoon DDoS shows as 3:xx), cp1252 en dash in label
    write(tmp_path / "Thursday.csv", [
        "a-1,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,10,1,1,Web Attack – Brute Force",
        "a-2,10.0.0.1,5,10.0.0.2,80,6/7/2017 10:20,10,1,1,BENIGN"])
    write(tmp_path / "Friday.csv", [
        "b-1,10.0.0.1,5,10.0.0.2,80,7/7/2017 3:56,10,1,1,DDoS",
        "b-2,10.0.0.1,5,10.0.0.2,80,7/7/2017 4:10,10,1,1,DDoS"])
    return tmp_path


# ---- encoding, evidence, release classification -------------------------------------------------
def test_detects_non_utf8_and_decodes_label_value(original_style):
    f = mod.inspect_file(original_style / "Thursday.csv")
    assert f["encoding"] == "cp1252" and f["rows"] == 2 and f["reconciled"]
    assert "Web Attack – Brute Force" in f["labels"]                  # decoded value, not just 'loads'
    assert f["duplicate_header_names"] == ["Fwd Header Length"]


def test_original_release_with_per_file_evidence(original_style):
    v = run(original_style)
    assert v["release"] == "ORIGINAL" and v["clean"] and v["non_utf8_files"] == ["Thursday.csv"]
    f = mod.inspect_file(original_style / "Friday.csv")
    ev = f["release_evidence"]
    assert ev["classification"] == "ORIGINAL" and ev["signals_original"] and not ev["signals_corrected"]
    assert f["ip_header_style"] == "original" and f["date_format"] == "slash"


def test_date_order_and_12h_clock_suspected(original_style):
    v = run(original_style)
    assert v["date_order_status"] == "DAY_FIRST" and "DAY-first" in v["date_order"]
    assert v["clock_status"] == "12H_SUSPECTED" and v["clock_evidence_labels"] == ["DDoS"]
    assert v["max_hour_token_overall"] == 10


def test_corrected_iso_24h(tmp_path):
    write(tmp_path / "x.csv", ["f,1.1.1.1,5,2.2.2.2,80,2017-07-07 15:56:00,1,1,DDoS,-1",
                               "g,1.1.1.1,5,2.2.2.2,80,2017-07-07 09:00:00,1,1,BENIGN,-1"], HEAD_CORR, "utf-8")
    v = run(tmp_path)
    assert v["release"] == "CORRECTED" and v["clock_status"] == "24H" and v["date_order_status"] == "NOT_APPLICABLE"


def test_unknown_when_no_evidence_is_not_forced_and_not_clean(tmp_path, capsys):
    # MachineLearningCSV-style: features and label only, no IPs, no timestamp
    write(tmp_path / "ml.csv", ["80,10,BENIGN", "443,12,DDoS"], "Destination Port, Flow Duration, Label", "utf-8")
    f = mod.inspect_file(tmp_path / "ml.csv")
    assert f["release_evidence"]["classification"] == "UNKNOWN"
    v = run(tmp_path)
    assert v["release"] == "UNKNOWN" and not v["clean"] and "ml.csv" in v["files_missing_required"]
    assert mod.main([str(tmp_path)]) == 3


def test_mixed_folder_is_not_clean(tmp_path):
    write(tmp_path / "a.csv", ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN"])
    write(tmp_path / "b.csv", ["f,1.1.1.1,5,2.2.2.2,80,2017-07-07 15:56:00,1,1,DDoS,-1"], HEAD_CORR, "utf-8")
    v = run(tmp_path)
    assert v["release"] == "MIXED" and not v["clean"]
    assert v["per_file_release"] == {"a.csv": "ORIGINAL", "b.csv": "CORRECTED"}


def test_inconsistent_file_reports_conflicting_signals(tmp_path):
    head = "Flow ID,Src IP,Src Port,Dst IP,Dst Port,Timestamp,Label"
    write(tmp_path / "c.csv", ["a,1.1.1.1,5,2.2.2.2,80,6/7/2017 9:15,BENIGN"], head, "utf-8")   # corrected header + slash dates
    ev = mod.inspect_file(tmp_path / "c.csv")["release_evidence"]
    assert ev["classification"] == "INCONSISTENT" and len(ev["conflicts"]) == 2
    assert run(tmp_path)["release"] == "INCONSISTENT"


# ---- clock and date-order honesty ----------------------------------------------------------------
def test_clock_undetermined_without_afternoon_evidence(tmp_path):
    write(tmp_path / "Mon.csv", ["a,10.0.0.1,5,10.0.0.2,80,3/7/2017 9:15,1,1,1,BENIGN",
                                 "b,10.0.0.1,5,10.0.0.2,80,3/7/2017 11:15,1,1,1,BENIGN"])
    v = run(tmp_path)
    assert v["clock_status"] == "UNDETERMINED" and "12-HOUR" not in v["clock"]


def test_date_order_ambiguous_from_one_day(tmp_path):
    write(tmp_path / "Mon.csv", ["a,10.0.0.1,5,10.0.0.2,80,3/7/2017 9:15,1,1,1,BENIGN"])
    assert run(tmp_path)["date_order_status"] == "AMBIGUOUS"


def test_date_order_hard_evidence_day_above_12(tmp_path):
    write(tmp_path / "Mon.csv", ["a,10.0.0.1,5,10.0.0.2,80,13/7/2017 9:15,1,1,1,BENIGN"])
    assert run(tmp_path)["date_order_status"] == "DAY_FIRST"


# ---- malformed records, reconciliation, blanks ----------------------------------------------------
BAD = ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN",
       "b,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:16,1,1,1,BENIGN,EXTRA,FIELDS",     # too many fields
       "c,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:17,1,1,1,BENIGN"]


def test_strict_mode_stops_and_marks_unknown(tmp_path):
    write(tmp_path / "bad.csv", BAD)
    f = mod.inspect_file(tmp_path / "bad.csv", strict=True)
    assert f["parse_error"] and f["release_evidence"]["classification"] == "UNKNOWN"
    assert mod.main([str(tmp_path)]) == 3


def test_lenient_mode_counts_skipped_records_and_still_fails(tmp_path):
    write(tmp_path / "bad.csv", BAD)
    f = mod.inspect_file(tmp_path / "bad.csv", strict=False)
    assert f["parse_error"] is None and f["rows"] == 2 and f["records_total"] == 3
    assert f["malformed_records"] == 1 and f["ragged_records"] == 1 and not f["reconciled"]
    assert any("malformed" in p for p in run(tmp_path, strict=False)["problems"])
    assert mod.main([str(tmp_path), "--lenient"]) == 3


def test_short_records_are_reported_not_ignored(tmp_path):
    write(tmp_path / "short.csv", ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN", "b,10.0.0.1,5"])
    f = mod.inspect_file(tmp_path / "short.csv")
    assert f["ragged_records"] == 1
    assert any("different field count" in p for p in run(tmp_path)["problems"])


def test_blank_and_unparsable_timestamps_are_separated(tmp_path):
    write(tmp_path / "t.csv", ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN",
                               "b,10.0.0.1,5,10.0.0.2,80,,1,1,1,BENIGN",
                               "c,10.0.0.1,5,10.0.0.2,80,garbage,1,1,1,BENIGN"])
    f = mod.inspect_file(tmp_path / "t.csv")
    assert f["blank_timestamps"] == 1 and f["unparsable_timestamps"] == 1
    assert not run(tmp_path)["clean"]


# ---- adapter contract parity -----------------------------------------------------------------------
def test_required_columns_match_adapter_contract():
    from nids_core.datasets import CICIDS2017Adapter
    from nids_core.schema import ALIASES
    assert set(mod.REQUIRED) == set(CICIDS2017Adapter.required_columns)
    for canonical, names in mod.REQUIRED.items():
        mapped = {k for k, v in ALIASES.items() if v == canonical}
        assert set(names) == mapped, (canonical, names, mapped)


def test_missing_destination_ip_is_not_clean(tmp_path):
    head = "Flow ID, Source IP, Source Port, Destination Port, Timestamp, Label"
    write(tmp_path / "n.csv", ["a,10.0.0.1,5,80,6/7/2017 9:15,BENIGN"], head)
    f = mod.inspect_file(tmp_path / "n.csv")
    assert f["missing_required"] == ["dst_ip"] and not run(tmp_path)["clean"]


# ---- schedule from the single JSON source ------------------------------------------------------------
def test_schedule_json_is_plausibility_only_and_keeps_source_text():
    assert SCHED["use"] == "plausibility_only" and not SCHED["source"]["verified_by_human"]
    ddos = mod.schedule_for_label("DDoS", SCHED)
    assert len(ddos) == 1 and (ddos[0]["start"], ddos[0]["end"]) == ("15:56", "16:16")
    assert "15:56" in ddos[0]["source_text"]
    assert len(mod.schedule_for_label("Web Attack – XSS", SCHED)) == 3     # prefix covers three page rows


def test_plausibility_labels_inside_and_outside(original_style):
    f = mod.inspect_file(original_style / "Friday.csv")
    msg = mod.plausibility("DDoS", f["labels"]["DDoS"], SCHED)
    assert "OUTSIDE" in msg and "not proof" in msg


# ---- CLI --------------------------------------------------------------------------------------------
def test_cli_reports_missing_folder_content(tmp_path, capsys):
    assert mod.main([str(tmp_path)]) == 2
    assert "No CSV files" in capsys.readouterr().out


def test_cli_end_to_end_writes_json(original_style, tmp_path):
    out = tmp_path / "r" / "report.json"
    assert mod.main([str(original_style), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["verdict"]["release"] == "ORIGINAL" and data["files"][0]["release_evidence"]
