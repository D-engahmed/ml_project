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


def test_latin1_is_not_an_automatic_fallback():
    assert "latin-1" not in mod.ENCODINGS and mod.ENCODINGS == ("utf-8", "cp1252")


def test_bytes_invalid_in_utf8_and_cp1252_fail_detection_instead_of_picking_latin1(tmp_path):
    bad = tmp_path / "bad_bytes.csv"
    bad.write_bytes((HEAD_ORIG + "\n").encode("utf-8") + b"a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,Web Attack \x81 XSS\n")
    with pytest.raises(UnicodeDecodeError):
        bad.read_bytes().decode("utf-8")
    with pytest.raises(UnicodeDecodeError):
        bad.read_bytes().decode("cp1252")                       # 0x81 is undefined in CP1252
    assert bad.read_bytes().decode("latin-1")                   # Latin-1 would have 'worked' and hidden it
    with pytest.raises(mod.EncodingDetectionError):
        mod.detect_encoding(bad)
    f = mod.inspect_file(bad)
    assert f["encoding"] is None and f["encoding_error"] and f["release_evidence"]["classification"] == "UNKNOWN"
    v = run(tmp_path)
    assert v["undecodable_files"] == ["bad_bytes.csv"] and not v["clean"] and v["release"] == "UNKNOWN"
    assert mod.main([str(tmp_path)]) == 3


def test_explicit_latin1_override_is_allowed_and_recorded(tmp_path):
    bad = tmp_path / "bad_bytes.csv"
    bad.write_bytes((HEAD_ORIG + "\n").encode("utf-8") + b"a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,Web Attack \x81 XSS\n")
    f = mod.inspect_file(bad, encoding="latin-1")
    assert f["encoding"] == "latin-1" and f["encoding_source"] == "override" and f["encoding_error"] is None
    assert "Web Attack \x81 XSS" in f["labels"]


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


# ---- malformed records, exact reconciliation, blanks ------------------------------------------------
BAD = ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN",
       "b,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:16,1,1,1,BENIGN,EXTRA,FIELDS",     # too many fields (physical line 3)
       "c,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:17,1,1,1,BENIGN",
       "d,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:18,1,1,1,BENIGN"]


def test_strict_mode_separates_first_malformed_record_from_unevaluated_records(tmp_path):
    write(tmp_path / "bad.csv", BAD)
    f = mod.inspect_file(tmp_path / "bad.csv", strict=True)
    assert f["parse_error"] and f["release_evidence"]["classification"] == "UNKNOWN"
    assert f["malformed_records"] == 1 and f["first_malformed_line"] == 3           # exactly one record is malformed
    assert f["records_not_returned_by_pandas"] == 4 and f["records_not_returned_by_pandas"] > f["malformed_records"]
    assert f["rows"] + f["records_not_returned_by_pandas"] == f["records_total"]
    assert not f["reconciled"]
    msg = " ".join(run(tmp_path)["problems"])
    assert "first malformed record (line 3)" in msg and "not all malformed" in msg
    assert "not returned or evaluated" in msg and "can include valid records in the failing chunk" in msg
    assert "were not evaluated" not in msg                              # the old, inaccurate wording


def test_not_returned_count_depends_on_chunking_and_includes_valid_records(tmp_path, monkeypatch):
    """Pandas fails a whole chunk. The count of records it did not return is therefore a chunk artefact that
    contains valid records, and must never be read as a count of malformed records."""
    write(tmp_path / "bad.csv", BAD)
    whole = mod.inspect_file(tmp_path / "bad.csv", strict=True)
    monkeypatch.setattr(mod, "CHUNK", 1)
    small = mod.inspect_file(tmp_path / "bad.csv", strict=True)
    assert whole["malformed_records"] == small["malformed_records"] == 1                  # the true count never changes
    assert small["rows"] >= whole["rows"] and small["records_not_returned_by_pandas"] <= whole["records_not_returned_by_pandas"]
    assert whole["records_not_returned_by_pandas"] - whole["malformed_records"] >= 3      # valid records are in the count
    assert mod.main([str(tmp_path)]) == 3


def test_lenient_mode_counts_skipped_records_and_still_fails(tmp_path):
    write(tmp_path / "bad.csv", BAD)
    f = mod.inspect_file(tmp_path / "bad.csv", strict=False)
    assert f["parse_error"] is None and f["rows"] == 3 and f["records_total"] == 4
    assert f["record_count_delta"] == -1 and f["skipped_records"] == 1 and f["malformed_records"] == 1
    assert f["ragged_records"] == 1 and not f["reconciled"]                          # skipping is never 'reconciled'
    assert f["records_not_returned_by_pandas"] == 0
    assert any("1 skipped by the lenient parse" in p for p in run(tmp_path, strict=False)["problems"])
    assert mod.main([str(tmp_path), "--lenient"]) == 3


def test_clean_file_reconciles_exactly_including_quoted_multiline_and_blank_lines(tmp_path):
    p = tmp_path / "ok.csv"
    p.write_bytes((HEAD_ORIG + '\n'
                   'a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,"Web Attack\nsplit"\n'
                   '\n   \n'
                   'b,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:16,1,1,1,BENIGN\n').encode("utf-8"))
    f = mod.inspect_file(p)
    assert f["records_total"] == 2 and f["rows"] == 2 and f["record_count_delta"] == 0
    assert f["blank_lines"] == 2 and f["reconciled"]


def test_parser_over_count_is_not_reconciled(tmp_path, monkeypatch):
    write(tmp_path / "ok.csv", ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN",
                                "b,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:16,1,1,1,BENIGN"])
    real = mod.reconcile_records
    monkeypatch.setattr(mod, "reconcile_records", lambda path, enc: {**real(path, enc), "records": 1})   # independent count says 1
    f = mod.inspect_file(tmp_path / "ok.csv")
    assert f["rows"] == 2 and f["record_count_delta"] == 1 and not f["reconciled"]
    assert any("MORE row(s)" in p for p in run(tmp_path)["problems"]) and not run(tmp_path)["clean"]


def test_parser_under_count_not_explained_by_overlong_records_is_not_reconciled(tmp_path, monkeypatch):
    write(tmp_path / "ok.csv", ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN"])
    real = mod.reconcile_records
    monkeypatch.setattr(mod, "reconcile_records", lambda path, enc: {**real(path, enc), "records": 3})
    f = mod.inspect_file(tmp_path / "ok.csv")
    assert f["record_count_delta"] == -2 and f["malformed_records"] == 0 and not f["reconciled"]
    assert any("FEWER row(s)" in p and "unexplained" in p for p in run(tmp_path)["problems"])


def test_short_records_are_reported_not_ignored(tmp_path):
    write(tmp_path / "short.csv", ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN", "b,10.0.0.1,5"])
    f = mod.inspect_file(tmp_path / "short.csv")
    assert f["ragged_records"] == 1
    assert any("fewer fields than the header" in p for p in run(tmp_path)["problems"])
    assert f["short_records"] == 1 and f["reconciled"]            # padded by pandas, so counts agree; reported separately


def test_blank_and_unparsable_timestamps_are_separated(tmp_path):
    write(tmp_path / "t.csv", ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN",
                               "b,10.0.0.1,5,10.0.0.2,80,,1,1,1,BENIGN",
                               "c,10.0.0.1,5,10.0.0.2,80,garbage,1,1,1,BENIGN"])
    f = mod.inspect_file(tmp_path / "t.csv")
    assert f["blank_timestamps"] == 1 and f["unparsable_timestamps"] == 1
    assert not run(tmp_path)["clean"]


# ---- adapter contract parity -----------------------------------------------------------------------
HEADER_CORPUS = [
    "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp, Label",          # original
    "Flow ID,Src IP,Src Port,Dst IP,Dst Port,Timestamp,Label,Attempted Category",                   # corrected
    "src_ip,dst_ip,timestamp,label",                                                                # canonical names
    "SRC_IP,DST_IP,TIMESTAMP,LABEL",
    "Source IP,Dst IP,Timestamp,Label",                                                             # mixed variants
    " SOURCE IP , destination ip ,timestamp, Label ",                                               # case and spaces
    "Source IP, Destination IP, Timestamp",                                                         # no label
    "Source IP, Destination IP, Label",                                                             # no timestamp
    "Destination IP, Timestamp, Label",                                                             # no source IP
    "Source IP, Timestamp, Label",                                                                  # no destination IP
    "Destination Port, Flow Duration, Label",                                                       # features only
]


def test_required_columns_are_the_adapter_contract_and_normalizer_is_the_real_one():
    from nids_core.datasets import CICIDS2017Adapter
    assert set(mod.REQUIRED) == set(CICIDS2017Adapter.required_columns)
    assert mod.NORMALIZER == "nids_core.schema.snake"                    # not a copied alias table


def test_local_fallback_normalizer_equals_the_real_one():
    from nids_core.schema import snake
    for h in [x.strip() for head in HEADER_CORPUS for x in head.split(",")] + ["Fwd Header Length", "Flow Bytes/s", "", "  "]:
        assert mod._snake_local(h) == snake(h), h


@pytest.mark.parametrize("head", HEADER_CORPUS)
def test_inspector_accepts_exactly_the_headers_the_adapter_accepts(head, tmp_path):
    import pandas as pd

    from nids_core.datasets import CICIDS2017Adapter, DatasetSchemaError
    cols = [h.strip() for h in head.split(",")]
    (tmp_path / "h.csv").write_bytes((head + "\n" + ",".join(["x"] * len(cols)) + "\n").encode("utf-8"))
    inspector_ok = mod.inspect_file(tmp_path / "h.csv")["missing_required"] == []
    try:
        CICIDS2017Adapter().normalize(pd.DataFrame([["x"] * len(cols)], columns=cols))
        adapter_ok = True
    except DatasetSchemaError:
        adapter_ok = False
    assert inspector_ok == adapter_ok, head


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
    assert any("not fully accurate" in u for u in SCHED["source_uncertainty"])


@pytest.mark.parametrize("label,start,end", [
    ("Web Attack – Brute Force", "09:20", "10:00"),          # CP1252 en dash
    ("Web Attack - Brute Force", "09:20", "10:00"),          # plain hyphen
    ("Web Attack \ufffd Brute Force", "09:20", "10:00"),      # damaged dash from a wrong decode
    ("Web Attack – XSS", "10:15", "10:35"),
    ("Web Attack - XSS", "10:15", "10:35"),
    ("Web Attack – Sql Injection", "10:40", "10:42"),
    ("Web Attack \ufffd Sql Injection", "10:40", "10:42"),
])
def test_each_web_attack_label_gets_exactly_its_own_interval(label, start, end):
    got = mod.schedule_for_label(label, SCHED)
    assert len(got) == 1 and (got[0]["start"], got[0]["end"]) == (start, end)


def test_every_schedule_entry_selects_only_itself():
    for a in SCHED["attacks"]:
        assert [b["page_name"] for b in mod.schedule_for_label(a["dataset_label_prefix"], SCHED)] == [a["page_name"]]


def test_label_matching_is_whole_word():
    assert mod.schedule_for_label("Bottle", SCHED) == [] and len(mod.schedule_for_label("Bot", SCHED)) == 1
    assert mod.schedule_for_label("Web Attack", SCHED) == []              # a bare family name is not a published label


def test_inspector_label_normaliser_equals_the_schedule_module():
    from nids_core.datasets import schedule as sm
    for lab in ["Web Attack – XSS", "DoS Hulk", "FTP-Patator", "Web Attack \ufffd Sql Injection", " Bot ", "PortScan"]:
        assert mod.normalize_label(lab) == sm.normalize_label(lab)
        assert [a["page_name"] for a in mod.schedule_for_label(lab, SCHED)] == [a["page_name"] for a in sm.entries_for_label(lab, SCHED)]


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
