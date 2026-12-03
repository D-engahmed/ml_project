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
    # days 6 and 7 with month 7: both readings are real dates, so the ORDER stays open; only a hint is given
    assert v["date_order_status"] == "AMBIGUOUS" and v["date_order_hint"] == "DAY_FIRST" and "hint only" in v["date_order"]
    assert v["clock_status"] == "12H_SUSPECTED" and v["clock_evidence_by_label"]["DDoS"]["verdict"] == "SHIFTED_12H"
    assert v["max_hour_token_overall"] == 10


def test_corrected_iso_24h(tmp_path):
    write(tmp_path / "x.csv", ["f,1.1.1.1,5,2.2.2.2,80,2017-07-07 15:56:00,1,1,DDoS,-1",
                               "g,1.1.1.1,5,2.2.2.2,80,2017-07-07 09:00:00,1,1,BENIGN,-1"], HEAD_CORR, "utf-8")
    v = run(tmp_path)
    assert v["release"] == "CORRECTED" and v["clock_status"] == "24H_PLAUSIBLE" and v["date_order_status"] == "NOT_APPLICABLE"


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
    v = run(tmp_path)
    assert v["date_order_status"] == "AMBIGUOUS" and v["date_order_hint"] is None


def test_slash_order_is_never_silently_chosen(tmp_path):
    rows = [f"a{i},10.0.0.1,5,10.0.0.2,80,{d}/7/2017 9:15,1,1,1,BENIGN" for i, d in enumerate([3, 4, 5, 6, 7])]
    write(tmp_path / "Week.csv", rows)
    v = run(tmp_path)
    assert v["date_order_status"] == "AMBIGUOUS"            # first field varies, second constant: only a HINT
    assert v["date_order_hint"] == "DAY_FIRST" and "not evidence" in v["date_order"]
    assert mod.inspect_file(tmp_path / "Week.csv")["slash_order_counts"] == {"dayfirst_only": 0, "monthfirst_only": 0, "both": 5}


@pytest.mark.parametrize("ts,status", [("13/7/2017 9:15", "DAY_FIRST"), ("7/13/2017 9:15", "MONTH_FIRST"),
                                       ("29/2/2016 9:15", "DAY_FIRST"), ("2/29/2016 9:15", "MONTH_FIRST")])
def test_date_order_hard_evidence_needs_a_value_that_is_real_in_one_reading_only(tmp_path, ts, status):
    write(tmp_path / "Mon.csv", [f"a,10.0.0.1,5,10.0.0.2,80,{ts},1,1,1,BENIGN"])
    assert run(tmp_path)["date_order_status"] == status


def test_hard_evidence_for_both_readings_is_a_conflict(tmp_path):
    write(tmp_path / "Mon.csv", ["a,10.0.0.1,5,10.0.0.2,80,13/7/2017 9:15,1,1,1,BENIGN",
                                 "b,10.0.0.1,5,10.0.0.2,80,7/13/2017 9:15,1,1,1,BENIGN"])
    assert run(tmp_path)["date_order_status"] == "CONFLICT"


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


def test_blank_and_invalid_timestamps_are_separated_and_both_block(tmp_path):
    write(tmp_path / "t.csv", ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,BENIGN",
                               "b,10.0.0.1,5,10.0.0.2,80,,1,1,1,BENIGN",
                               "c,10.0.0.1,5,10.0.0.2,80,garbage,1,1,1,BENIGN"])
    f = mod.inspect_file(tmp_path / "t.csv")
    assert f["blank_timestamps"] == 1 and f["invalid_timestamps"] == 1 and f["invalid_reasons"] == {"unrecognised_format": 1}
    v = run(tmp_path)
    assert not v["clean"] and any("blank timestamp" in p for p in v["problems"]) and any("invalid timestamp" in p for p in v["problems"])


def test_comma_only_records_are_counted_separately_and_not_as_missing_timestamp_flows(tmp_path):
    empty_record = ",".join([""] * len(HEAD_ORIG.split(",")))
    write(tmp_path / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv", [
        "a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,1,Web Attack – Brute Force",
        empty_record,
    ])
    f = mod.inspect_file(tmp_path / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
    assert f["rows"] == f["records_total"] == 2 and f["reconciled"]
    assert f["data_rows"] == 1 and f["empty_records"] == 1
    assert f["blank_timestamps"] == 0 and f["valid_timestamps"] == 1
    v = run(tmp_path)
    assert v["empty_records_total"] == 1
    assert not any("blank timestamp" in p for p in v["problems"])


def test_canonical_workinghours_filenames_resolve_ambiguous_slash_date_order(tmp_path):
    days = [("Monday", 3), ("Tuesday", 4), ("Wednesday", 5), ("Thursday", 6), ("Friday", 7)]
    for weekday, day in days:
        write(
            tmp_path / f"{weekday}-WorkingHours.csv",
            [f"f,10.0.0.1,5,10.0.0.2,80,{day}/7/2017 9:15,1,1,1,BENIGN"],
        )
    v = run(tmp_path)
    assert v["date_order_status"] == "DAY_FIRST"
    assert "filename weekday" in v["date_order"]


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
    assert "SHIFTED_12H" in msg and "Friday 15:56-16:16" in msg and "not proof" in msg


# ---- CLI --------------------------------------------------------------------------------------------
def test_cli_reports_missing_folder_content(tmp_path, capsys):
    assert mod.main([str(tmp_path)]) == 2
    assert "No CSV files" in capsys.readouterr().out


def test_cli_end_to_end_writes_json(original_style, tmp_path):
    out = tmp_path / "r" / "report.json"
    assert mod.main([str(original_style), "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["verdict"]["release"] == "ORIGINAL" and data["files"][0]["release_evidence"]


# ---- whole-string timestamp validation (real inspector, real files) ------------------------------------------
def iso_folder(tmp_path, rows):
    write(tmp_path / "iso.csv", [f"f{i},10.0.0.1,5,10.0.0.2,80,{ts},1,1,{lab},-1" for i, (ts, lab) in enumerate(rows)],
          HEAD_CORR, "utf-8")
    return tmp_path


GOOD_ROW = ("2017-07-07 15:56:00", "DDoS")


@pytest.mark.parametrize("ts,reasons", [
    ("2017-07-07 99:99", {"hour_out_of_range", "minute_out_of_range"}),
    ("2017-07-07 15:99", {"minute_out_of_range"}),
    ("2017-07-07 15:56:99", {"second_out_of_range"}),
    ("2017-07-07 24:00", {"hour_out_of_range"}),
    ("2017-02-30 15:56", {"invalid_calendar_date"}),
    ("2017-02-29 15:56", {"invalid_calendar_date"}),          # 2017 is not a leap year
    ("2100-02-29 15:56", {"invalid_calendar_date"}),          # century not divisible by 400
    ("2017-13-01 15:56", {"invalid_calendar_date"}),
    ("2017-00-10 15:56", {"invalid_calendar_date"}),
    ("31/4/2017 9:15", {"invalid_calendar_date"}),            # April has 30 days, and 31 is not a month
    ("32/1/2017 9:15", {"invalid_calendar_date"}),
    ("0/7/2017 9:15", {"invalid_calendar_date"}),
    ("29/2/2017 9:15", {"invalid_calendar_date"}),            # invalid in BOTH readings
    ("6/7/2017 24:00", {"hour_out_of_range"}),
    ("6/7/2017 9:60", {"minute_out_of_range"}),
    ("2017-07-07 15:56:00 PM", {"unrecognised_format"}),      # trailing text after a valid timestamp
    ("2017-07-07 15:56:00abc", {"unrecognised_format"}),
    ("2017-07-07 15:56:00Z", {"unrecognised_format"}),
    ("6/7/2017 9:15 junk", {"unrecognised_format"}),
    ("6/7/2017 9:15abc", {"unrecognised_format"}),
    ("x 2017-07-07 15:56:00", {"unrecognised_format"}),
])
def test_invalid_timestamps_are_rejected_by_the_real_inspector(tmp_path, ts, reasons):
    if "/" in ts:
        write(tmp_path / "f.csv", [f"a,10.0.0.1,5,10.0.0.2,80,{ts},1,1,1,BENIGN"])
    else:
        iso_folder(tmp_path, [GOOD_ROW, (ts, "DDoS")])
    f = mod.inspect_file(next(tmp_path.glob("*.csv")))
    assert f["invalid_timestamps"] == 1 and set(f["invalid_reasons"]) == reasons
    v = run(tmp_path)
    assert not v["clean"] and v["invalid_timestamps_total"] == 1
    assert v["clock_status"] == "INVALID" and v["clock_status"] != "24H"          # ISO or slash: invalid is never 24H
    assert any("invalid timestamp" in p for p in v["problems"])
    assert mod.main([str(tmp_path)]) == 3


@pytest.mark.parametrize("ts", ["2016-02-29 15:56", "2000-02-29 15:56", "2017-07-07 15:56:59", "2017-07-07T15:56:00",
                                "2017-07-07 00:00", "2017-07-07 23:59:59.250"])
def test_valid_iso_timestamps_incl_leap_days_are_accepted(tmp_path, ts):
    iso_folder(tmp_path, [(ts, "DDoS")])
    f = mod.inspect_file(tmp_path / "iso.csv")
    assert f["invalid_timestamps"] == 0 and f["valid_timestamps"] == 1


def test_invalid_timestamp_does_not_hide_behind_valid_rows(tmp_path):
    iso_folder(tmp_path, [GOOD_ROW] * 50 + [("2017-07-07 15:99", "DDoS")])
    f = mod.inspect_file(tmp_path / "iso.csv")
    assert f["valid_timestamps"] == 50 and f["invalid_timestamps"] == 1


def test_iso_dates_do_not_bypass_clock_validation(tmp_path):
    iso_folder(tmp_path, [GOOD_ROW, ("2017-07-07 15:56:99", "DDoS")])
    assert run(tmp_path)["clock_status"] == "INVALID"


# ---- clock classification ---------------------------------------------------------------------------------------
def test_iso_clock_24h_needs_positive_afternoon_evidence(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 15:56:00", "DDoS"), ("2017-07-07 16:05:00", "DDoS"), ("2017-07-07 09:00:00", "BENIGN")])
    v = run(tmp_path)
    assert v["clock_status"] == "24H_PLAUSIBLE" and v["clock_evidence_by_label"]["DDoS"]["verdict"] == "IN_WINDOW" and v["clean"]
    assert "does NOT establish" in v["clock"]                      # plausibility, never the convention


def test_iso_clock_12h_suspected_blocks(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 03:56:00", "DDoS"), ("2017-07-07 04:10:00", "DDoS"), ("2017-07-07 09:00:00", "BENIGN")])
    v = run(tmp_path)
    assert v["clock_status"] == "12H_SUSPECTED" and v["clock_status"] != "24H"


def test_iso_clock_undetermined_blocks(tmp_path):
    iso_folder(tmp_path, [("2017-07-04 09:30:00", "FTP-Patator"), ("2017-07-04 10:00:00", "BENIGN")])
    assert run(tmp_path)["clock_status"] == "UNDETERMINED"


def test_hours_above_12_alone_do_not_prove_a_24h_clock(tmp_path):
    """Benign traffic at 14:00 says nothing about whether attack rows were stored 12-hour: no afternoon label to test."""
    iso_folder(tmp_path, [("2017-07-07 14:00:00", "BENIGN"), ("2017-07-07 09:00:00", "BENIGN")])
    v = run(tmp_path)
    assert v["max_hour_token_overall"] == 14 and v["clock_status"] == "UNDETERMINED"


def test_mixed_low_and_high_hours_within_one_label_is_a_conflict(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 15:56:00", "DDoS"), ("2017-07-07 03:58:00", "DDoS"), ("2017-07-07 16:05:00", "DDoS")])
    v = run(tmp_path)
    assert v["max_hour_token_overall"] == 16                                      # the old max-hour rule would have said 24H
    assert v["clock_status"] == "CONFLICT" and v["clock_evidence_by_label"]["DDoS"]["verdict"] == "MIXED"
    assert "mixed 12-hour and 24-hour" in v["clock"]


def test_contradictory_labels_are_a_conflict_not_24h(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 15:56:00", "DDoS"), ("2017-07-05 03:20:00", "Heartbleed")])
    v = run(tmp_path)
    assert v["clock_status"] == "CONFLICT" and "contradictory" in v["clock"]


def test_afternoon_label_outside_its_window_without_a_12h_shift_is_undetermined_not_24h(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 18:56:00", "DDoS"), ("2017-07-07 19:05:00", "DDoS")])        # e.g. a time zone offset
    v = run(tmp_path)
    assert v["clock_evidence_by_label"]["DDoS"]["verdict"] == "OFFSET_OR_INACCURATE" and v["clock_status"] == "UNDETERMINED"


def test_partial_label_evidence_never_confirms_24h(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 15:56:00", "DDoS"), ("2017-07-07 19:05:00", "DDoS")])
    v = run(tmp_path)
    assert v["clock_evidence_by_label"]["DDoS"]["verdict"] == "PARTIAL" and v["clock_status"] == "UNDETERMINED"


def test_label_clock_evidence_unit():
    e = {"day": "Friday", "start": "15:56", "end": "16:16"}
    fri = 1 << 4
    assert mod.label_clock_evidence({f"{fri}:{15 * 60 + 56}": 3, f"{fri}:{16 * 60}": 2}, e)["verdict"] == "IN_WINDOW"
    assert mod.label_clock_evidence({f"{fri}:{3 * 60 + 56}": 3, f"{fri}:{4 * 60}": 2}, e)["verdict"] == "SHIFTED_12H"
    assert mod.label_clock_evidence({f"{fri}:{3 * 60 + 56}": 3, f"{fri}:{15 * 60 + 56}": 2}, e)["verdict"] == "MIXED"
    assert mod.label_clock_evidence({}, e)["verdict"] == "NO_DATA"


def test_clock_without_a_schedule_is_undetermined(tmp_path):
    iso_folder(tmp_path, [GOOD_ROW])
    v = mod.verdict([mod.inspect_file(tmp_path / "iso.csv")], None)
    assert v["clock_status"] == "UNDETERMINED"


# ---- minute-level precision and the published weekday ----------------------------------------------------------
def ddos_at(tmp_path, when):
    iso_folder(tmp_path, [(when, "DDoS")])
    return run(tmp_path)["clock_evidence_by_label"]["DDoS"]


@pytest.mark.parametrize("hhmmss,verdict", [
    ("15:55:59", "OFFSET_OR_INACCURATE"),      # one second before the first published minute
    ("15:56:00", "IN_WINDOW"),                 # first minute
    ("16:00:00", "IN_WINDOW"),
    ("16:16:00", "IN_WINDOW"),                 # last published minute
    ("16:16:59", "IN_WINDOW"),                 # still inside that minute
    ("16:17:00", "OFFSET_OR_INACCURATE"),
    ("15:00:00", "OFFSET_OR_INACCURATE"),      # an integer-hour rule (15 <= h <= 16) would have accepted this ...
    ("16:59:00", "OFFSET_OR_INACCURATE"),      # ... and this
    ("03:55:00", "OFFSET_OR_INACCURATE"),      # 12-hour shifted boundaries: 03:56 .. 04:16
    ("03:56:00", "SHIFTED_12H"),
    ("04:16:30", "SHIFTED_12H"),
    ("04:17:00", "OFFSET_OR_INACCURATE"),
])
def test_clock_evidence_compares_the_complete_interval_at_minute_resolution(tmp_path, hhmmss, verdict):
    assert ddos_at(tmp_path, f"2017-07-07 {hhmmss}")["verdict"] == verdict


def test_integer_hour_edges_no_longer_count_as_in_window(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 15:00:00", "DDoS"), ("2017-07-07 16:59:00", "DDoS")])
    v = run(tmp_path)
    assert v["clock_evidence_by_label"]["DDoS"]["in_window"] == 0 and v["clock_status"] == "UNDETERMINED"


def test_every_afternoon_schedule_row_matches_only_its_own_weekday_and_minutes(tmp_path):
    import datetime as dt

    from nids_core.datasets.timestamps import WEEKDAYS
    days = {"Tuesday": "2017-07-04", "Wednesday": "2017-07-05", "Thursday": "2017-07-06", "Friday": "2017-07-07"}
    for a in SCHED["attacks"]:
        if mod._hours(a["start"]) < mod.AFTERNOON_FROM_HOUR:
            continue
        label = a["page_name"].split(" (")[0]
        right = f"{days[a['day']]} {a['start']}:30"
        ev = mod.label_clock_evidence({f"{1 << WEEKDAYS.index(a['day'])}:{mod._minutes(a['start'])}": 1}, a)
        assert ev["verdict"] == "IN_WINDOW", label
        assert dt.date.fromisoformat(right[:10]).strftime("%A") == a["day"]       # the fixture dates really are that weekday


@pytest.mark.parametrize("date,weekday", [("2017-07-03", "Monday"), ("2017-07-04", "Tuesday"), ("2017-07-05", "Wednesday"),
                                          ("2017-07-06", "Thursday"), ("2017-07-08", "Saturday"), ("2017-07-09", "Sunday")])
def test_ddos_at_the_right_time_on_the_wrong_weekday_is_not_evidence(tmp_path, date, weekday):
    iso_folder(tmp_path, [(f"{date} 15:56:00", "DDoS"), (f"{date} 16:05:00", "DDoS")])
    v = run(tmp_path)
    ev = v["clock_evidence_by_label"]["DDoS"]
    assert ev["verdict"] == "WRONG_WEEKDAY" and ev["in_window"] == 0 and ev["wrong_weekday"] == 2
    assert v["clock_status"] == "UNDETERMINED" and v["clock_status"] != "24H_PLAUSIBLE"


def test_thursday_ddos_does_not_match_the_friday_schedule_but_friday_does(tmp_path):
    assert ddos_at(tmp_path, "2017-07-06 15:56:00")["verdict"] == "WRONG_WEEKDAY"
    other = tmp_path / "fri"
    other.mkdir()
    assert ddos_at(other, "2017-07-07 15:56:00")["verdict"] == "IN_WINDOW"


def test_a_12h_shift_on_the_wrong_weekday_is_not_12h_evidence(tmp_path):
    iso_folder(tmp_path, [("2017-07-06 03:56:00", "DDoS")])
    v = run(tmp_path)
    assert v["clock_evidence_by_label"]["DDoS"]["verdict"] == "WRONG_WEEKDAY" and v["clock_status"] == "UNDETERMINED"


def test_right_and_wrong_weekday_rows_together_are_only_partial(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 15:56:00", "DDoS"), ("2017-07-06 15:56:00", "DDoS")])
    v = run(tmp_path)
    assert v["clock_evidence_by_label"]["DDoS"]["verdict"] == "PARTIAL" and v["clock_status"] == "UNDETERMINED"


def test_slash_date_whose_readings_give_different_weekdays_is_never_positive_evidence(tmp_path):
    """5/7/2017 is Wednesday 5 July day-first (Heartbleed is published for Wednesday) but Sunday 7 May month-first."""
    write(tmp_path / "s.csv", ["a,10.0.0.1,5,10.0.0.2,80,5/7/2017 15:20,1,1,1,Heartbleed"])
    v = run(tmp_path)
    ev = v["clock_evidence_by_label"]["Heartbleed"]
    assert ev["verdict"] == "AMBIGUOUS_WEEKDAY" and ev["unresolved_weekday"] == 1 and ev["in_window"] == 0
    assert v["clock_status"] == "UNDETERMINED" and v["date_order_status"] == "AMBIGUOUS"


def test_slash_date_whose_readings_agree_on_the_weekday_is_ordinary_evidence(tmp_path):
    """7/7/2017 is the same day in both readings (Friday), so nothing is ambiguous."""
    write(tmp_path / "s.csv", ["a,10.0.0.1,5,10.0.0.2,80,7/7/2017 15:56,1,1,1,DDoS"])
    ev = run(tmp_path)["clock_evidence_by_label"]["DDoS"]
    assert ev["verdict"] == "IN_WINDOW" and ev["in_window"] == 1 and ev["unresolved_weekday"] == 0


@pytest.mark.parametrize("dayfirst", [True, False])
def test_declared_order_cannot_turn_ambiguous_weekday_evidence_into_a_pass(tmp_path, dayfirst):
    """Integration: only the day-first reading of 5/7/2017 matches the published Wednesday. Whichever order the profile
    declares (including month-first, which selects the Sunday), the unselected reading must not supply positive evidence."""
    import pandas as pd

    from nids_core.datasets.timestamp_rule import evaluate_timestamp_gate, time_gate_notes, time_gate_problems

    class Honest:
        def apply_timestamp_rule(self, values, rule):
            return pd.to_datetime(values, dayfirst=rule.dayfirst, format="mixed")

    write(tmp_path / "s.csv", ["a,10.0.0.1,5,10.0.0.2,80,5/7/2017 15:20,1,1,1,Heartbleed"])
    infos = [mod.inspect_file(p) for p in sorted(tmp_path.glob("*.csv"))]
    v = mod.verdict(infos, SCHED)
    gate = evaluate_timestamp_gate({"dataset": {"timestamp": {"dayfirst": dayfirst, "clock": "24h"}}}, Honest(),
                                   [f["date_format"] for f in infos])
    assert gate.is_open
    assert v["clock_status"] != "24H_PLAUSIBLE"
    assert v["clock_evidence_by_label"]["Heartbleed"]["in_window"] == 0
    assert "24-hour clock plausible" not in v["clock"]
    problems = time_gate_problems(v, gate)
    assert not any("clock is" in p for p in problems)               # inconclusive evidence is not a veto ...
    assert any("neither supports nor contradicts" in n for n in time_gate_notes(v))     # ... but it is reported, not hidden


def test_weekdays_of_the_capture_week_are_right():
    import pandas as pd

    from nids_core.datasets.timestamps import WEEKDAYS, analyse_timestamps
    an = analyse_timestamps(pd.Series([f"2017-07-0{d} 10:00" for d in range(3, 8)] + ["2016-02-29 10:00", "2000-01-01 00:00"]))
    names = [[WEEKDAYS[i] for i in range(7) if m >> i & 1] for m in an["wd_mask"]]
    assert names == [["Monday"], ["Tuesday"], ["Wednesday"], ["Thursday"], ["Friday"], ["Monday"], ["Saturday"]]


def test_exit_zero_means_components_passed_not_that_the_clock_is_resolved(original_style, capsys):
    """Docstring contract: exit 0 with an unresolved clock and an ambiguous date order."""
    assert mod.main([str(original_style)]) == 0
    out = capsys.readouterr().out
    assert "clock_status: 12H_SUSPECTED" in out and "date_order_status: AMBIGUOUS" in out
    assert "does NOT mean the clock convention or the slash date order is resolved" in out
    assert "NOT mean the clock convention or the slash date" in mod.__doc__


# ---- schedule validation reaches the inspector (ScheduleError, never KeyError/ValueError mid-inspection) -------------
def _schedule_with(**changes):
    import copy
    s = copy.deepcopy(SCHED)
    s["attacks"][0].update(changes)
    return s


@pytest.mark.parametrize("day", ["Fryday", "friday", "", None, 7])
def test_inspect_file_rejects_a_misspelled_or_wrong_type_weekday_with_schedule_error(tmp_path, day):
    from nids_core.datasets.schedule import ScheduleError
    iso_folder(tmp_path, [GOOD_ROW])
    with pytest.raises(ScheduleError):
        mod.inspect_file(next(tmp_path.glob("*.csv")), schedule=_schedule_with(day=day))


def test_inspect_file_rejects_a_missing_weekday_with_schedule_error(tmp_path):
    import copy

    from nids_core.datasets.schedule import ScheduleError
    iso_folder(tmp_path, [GOOD_ROW])
    s = copy.deepcopy(SCHED)
    del s["attacks"][0]["day"]
    with pytest.raises(ScheduleError, match="missing day"):
        mod.inspect_file(next(tmp_path.glob("*.csv")), schedule=s)


def test_cli_reports_an_invalid_schedule_file_and_uses_the_one_it_was_given(tmp_path, capsys):
    import copy
    (tmp_path / "data").mkdir()
    iso_folder(tmp_path / "data", [GOOD_ROW])
    bad = copy.deepcopy(SCHED)
    bad["attacks"][0]["day"] = "Fryday"
    path = tmp_path / "bad_schedule.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    assert mod.main([str(tmp_path / "data"), "--schedule", str(path)]) == 2
    assert "Schedule file is invalid" in capsys.readouterr().out
    # --schedule is really passed through to inspect_file: an empty-attacks-free minimal schedule changes the evidence
    good = copy.deepcopy(SCHED)
    good["attacks"] = [a for a in good["attacks"] if a["dataset_label_prefix"] != "ddos"]
    path.write_text(json.dumps(good), encoding="utf-8")
    out = tmp_path / "v.json"
    mod.main([str(tmp_path / "data"), "--schedule", str(path), "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"]["clock_status"] == "UNDETERMINED"


# ---- partial 12-hour evidence is inconclusive; only CLEAN shifted evidence is a hard contradiction -----------------
FRI, THU, SAT = 1 << 4, 1 << 3, 1 << 5
DDOS = next(a for a in SCHED["attacks"] if a["dataset_label_prefix"] == "ddos")          # Friday 15:56-16:16


def _slot(mask, hh, mm):
    return f"{mask}:{hh * 60 + mm}"


@pytest.mark.parametrize("slots,why", [
    ({_slot(FRI, 3, 56): 1, _slot(THU, 15, 56): 1}, "shifted + wrong weekday"),
    ({_slot(FRI, 3, 56): 1, _slot(FRI, 9, 0): 1}, "shifted + other (outside every published reading)"),
    ({_slot(FRI, 3, 56): 1, _slot(FRI | THU, 15, 56): 1}, "shifted + unresolved weekday"),
    ({_slot(FRI, 3, 56): 50, _slot(THU, 15, 56): 1}, "many shifted rows with one stray wrong-weekday row"),
])
def test_shifted_rows_beside_wrong_other_or_unresolved_rows_are_inconclusive(slots, why):
    ev = mod.label_clock_evidence(slots, DDOS)
    assert ev["shifted_12h"] >= 1
    assert ev["verdict"] == "PARTIAL_SHIFTED", why


def test_clean_shifted_evidence_and_genuine_mixed_conflicts_keep_their_verdicts():
    assert mod.label_clock_evidence({_slot(FRI, 3, 56): 3, _slot(FRI, 4, 0): 2}, DDOS)["verdict"] == "SHIFTED_12H"
    # in_window + shifted is MIXED whatever else is present
    assert mod.label_clock_evidence({_slot(FRI, 3, 56): 1, _slot(FRI, 15, 56): 1}, DDOS)["verdict"] == "MIXED"
    assert mod.label_clock_evidence({_slot(FRI, 3, 56): 1, _slot(FRI, 15, 56): 1, _slot(THU, 15, 56): 1}, DDOS)["verdict"] == "MIXED"


def _gate_for(tmp_path, rule):
    import pandas as pd

    from nids_core.datasets.timestamp_rule import evaluate_timestamp_gate, time_gate_problems

    class Honest:
        def apply_timestamp_rule(self, values, rule):
            return pd.to_datetime(values, dayfirst=rule.dayfirst, format="mixed")

    infos = [mod.inspect_file(p) for p in sorted(tmp_path.glob("*.csv"))]
    v = mod.verdict(infos, SCHED)
    gate = evaluate_timestamp_gate({"dataset": {"timestamp": rule}}, Honest(), [f["date_format"] for f in infos])
    return v, gate, time_gate_problems(v, gate)


def _slash_folder(tmp_path, rows):
    write(tmp_path / "sl.csv", [f"f{i},10.0.0.1,5,10.0.0.2,80,{ts},1,1,1,{lab}" for i, (ts, lab) in enumerate(rows)])   # original style


@pytest.mark.parametrize("rows,kind", [
    ([("2017-07-06 15:56:00", "DDoS"), ("2017-07-07 03:56:00", "DDoS")], "iso"),        # Thursday 15:56 + Friday 03:56
    ([("2017-07-07 09:00:00", "DDoS"), ("2017-07-07 03:56:00", "DDoS")], "iso"),        # shifted + other
    ([("6/1/2017 15:56", "DDoS"), ("7/7/2017 3:56", "DDoS")], "slash"),                # 6/1/2017: Fri 6 Jan or Thu 1 Jun; plus a Friday shifted row
])
def test_partial_12h_evidence_is_not_a_folder_level_veto_against_a_declared_24h_rule(tmp_path, rows, kind):
    (_slash_folder if kind == "slash" else iso_folder)(tmp_path, rows)
    v, gate, problems = _gate_for(tmp_path, {"dayfirst": True, "clock": "24h"} if kind == "slash" else {"clock": "24h"})
    assert v["clock_evidence_by_label"]["DDoS"]["verdict"] == "PARTIAL_SHIFTED"
    assert v["clock_status"] == "UNDETERMINED" and gate.is_open
    assert not any("12H_SUSPECTED" in p or "clock is" in p for p in problems), problems
    assert problems == []                                                                # nothing else is wrong with these files


def test_clean_12h_shift_still_blocks_a_declared_24h_rule_and_mixed_still_conflicts(tmp_path):
    iso_folder(tmp_path, [("2017-07-07 03:56:00", "DDoS"), ("2017-07-07 04:10:00", "DDoS")])
    v, gate, problems = _gate_for(tmp_path, {"clock": "24h"})
    assert v["clock_status"] == "12H_SUSPECTED" and any("clock is 12H_SUSPECTED" in p for p in problems)
    other = tmp_path / "mixed"
    other.mkdir()
    iso_folder(other, [("2017-07-07 15:56:00", "DDoS"), ("2017-07-07 03:58:00", "DDoS"), ("2017-07-06 15:56:00", "DDoS")])
    v, gate, problems = _gate_for(other, {"clock": "24h"})
    assert v["clock_status"] == "CONFLICT" and any("clock is CONFLICT" in p for p in problems)


def test_invalid_timestamps_still_block_beside_partial_shifted_evidence(tmp_path):
    iso_folder(tmp_path, [("2017-07-06 15:56:00", "DDoS"), ("2017-07-07 03:56:00", "DDoS"), ("2017-07-07 15:99:00", "DDoS")])
    v, gate, problems = _gate_for(tmp_path, {"clock": "24h"})
    assert v["clock_status"] == "INVALID" and any("invalid timestamp" in p for p in problems)
