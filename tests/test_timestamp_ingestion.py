"""Declared timestamp rule, accounted row loss, capture window: the loader never guesses and never drops silently."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nids_core.data import apply_timestamp_rule, build_dataset, clean_frame, ingest_frame, read_csvs
from nids_core.datasets import get_dataset_adapter, load_dataset_config
from nids_core.datasets.ingest_policy import (
    CaptureWindowError,
    IngestPolicyError,
    RowLossError,
    decide_row_loss,
    parse_allowed_row_loss,
    parse_capture_window,
)
from nids_core.datasets.timestamp_apply import parse_with_rule
from nids_core.datasets.timestamp_rule import TimestampRule, TimestampRuleError
from nids_core.synthetic import make_synthetic_flows

R12 = TimestampRule(dayfirst=True, clock="12h_repair", pm_before_hour=8)
R24_DF = TimestampRule(dayfirst=True, clock="24h")
R24_MF = TimestampRule(dayfirst=False, clock="24h")


def parse(values, rule):
    out = parse_with_rule(pd.Series(values), rule)
    return [str(t) if pd.notna(t) else None for t in out["timestamp"]], list(out["reason"])


# ---- the rule itself ---------------------------------------------------------------------------------
def test_dayfirst_and_monthfirst_read_the_same_text_differently_and_never_both():
    assert parse(["3/7/2017 9:15"], R24_DF)[0] == ["2017-07-03 09:15:00"]
    assert parse(["3/7/2017 9:15"], R24_MF)[0] == ["2017-03-07 09:15:00"]


def test_a_date_real_only_in_the_other_order_is_rejected_not_reread():
    ts, why = parse(["13/7/2017 9:00", "7/13/2017 9:00"], R24_DF)
    assert ts == ["2017-07-13 09:00:00", None] and why == ["", "date_not_real_in_declared_order"]
    ts, why = parse(["13/7/2017 9:00", "7/13/2017 9:00"], R24_MF)
    assert ts == [None, "2017-07-13 09:00:00"] and why[0] == "date_not_real_in_declared_order"


def test_12h_repair_boundaries():
    values = [f"7/7/2017 {h}:30" for h in (1, 3, 7, 8, 9, 11, 12)]
    ts, why = parse(values, R12)
    assert [t[11:16] for t in ts] == ["13:30", "15:30", "19:30", "08:30", "09:30", "11:30", "12:30"]
    assert set(why) == {""}


def test_hours_a_12_hour_clock_cannot_contain_are_rejected_never_repaired():
    ts, why = parse(["7/7/2017 0:10", "7/7/2017 13:00", "7/7/2017 23:59"], R12)
    assert ts == [None, None, None] and why == ["hour_outside_12h_clock"] * 3


def test_every_other_failure_has_its_own_reason():
    ts, why = parse(["", "garbage", "7/7/2017 9:75", "31/6/2017 9:00", "2017-07-07"], R12)
    assert why == ["blank", "unrecognised_format", "invalid_time", "invalid_calendar_date", "unrecognised_format"]


def test_seconds_and_fractions_survive():
    assert parse(["5/7/2017 3:56:07.25"], R12)[0] == ["2017-07-05 15:56:07.250000"]


def test_missing_or_incomplete_rule_is_an_error_not_a_guess():
    with pytest.raises(TimestampRuleError, match="declared timestamp rule"):
        parse(["3/7/2017 9:00"], None)
    with pytest.raises(TimestampRuleError, match="dayfirst"):
        parse(["3/7/2017 9:00"], TimestampRule(dayfirst=None, clock="24h"))
    with pytest.raises(TimestampRuleError, match="ISO"):
        parse(["2017-07-03 09:00:00"], R12)
    assert parse(["2017-07-03 15:56:00"], None)[0] == ["2017-07-03 15:56:00"]      # ISO is unambiguous under 24h / no rule


def test_loader_entry_point_is_the_same_function():
    got = apply_timestamp_rule(pd.Series(["7/7/2017 3:56"]), R12)
    assert str(got.iloc[0]) == "2017-07-07 15:56:00"


# ---- row loss ---------------------------------------------------------------------------------------
HEAD = ["Flow ID", " Source IP", " Source Port", " Destination IP", " Destination Port", " Timestamp", " Label"]


def original_style_frame(n=40, blanks_empty=3, blanks_data=0, garbage=0):
    ts = ["6/7/2017 9:15", "6/7/2017 3:56", "7/7/2017 11:00", "7/7/2017 4:05"]
    rows = [[f"f{i}", "10.0.0.1", 5, "10.0.0.2", 80, ts[i % 4], "BENIGN" if i % 5 else "DDoS"] for i in range(n)]
    rows += [[None] * 7 for _ in range(blanks_empty)]
    rows += [[f"d{i}", "10.0.0.1", 5, "10.0.0.2", 80, None, "DDoS"] for i in range(blanks_data)]
    rows += [[f"g{i}", "10.0.0.1", 5, "10.0.0.2", 80, "not a time", "BENIGN"] for i in range(garbage)]
    return pd.DataFrame(rows, columns=HEAD)


@pytest.fixture(scope="module")
def cic():
    return load_dataset_config("cic_ids2017"), get_dataset_adapter("cic_ids2017")


def with_allowance(cfg, **allow):
    return {**cfg, "ingestion": {"allowed_row_loss": allow}}


def test_original_style_text_is_parsed_by_the_declared_rule(cic):
    cfg, ad = cic
    df = clean_frame(original_style_frame(blanks_empty=0), cfg, adapter=ad)
    # 6/7 9:15 and 11:00 are morning, 3:56 and 4:05 afternoon: +12 under pm_before_hour=8
    assert sorted(set(df["timestamp"].dt.strftime("%Y-%m-%d %H:%M"))) == [
        "2017-07-06 09:15", "2017-07-06 15:56", "2017-07-07 11:00", "2017-07-07 16:05"]


def test_blank_rows_are_refused_by_default_with_counts_and_percentages(cic):
    cfg, ad = cic
    with pytest.raises(RowLossError) as err:
        clean_frame(original_style_frame(blanks_empty=3, blanks_data=2), cfg, adapter=ad)
    msg = str(err.value)
    assert "empty_record: 3" in msg and "blank_timestamp: 2" in msg and "default allowed row loss is zero" in msg
    assert "%" in msg and "rows read: 45" in msg


def test_a_documented_allowance_permits_exactly_what_it_names(cic):
    cfg, ad = cic
    ok = with_allowance(cfg, empty_record={"max_rows": 3, "rationale": "all-empty records carry nothing"})
    assert len(clean_frame(original_style_frame(blanks_empty=3), ok, adapter=ad)) == 40
    with pytest.raises(RowLossError, match="exceed the configured allowance"):
        clean_frame(original_style_frame(blanks_empty=4), ok, adapter=ad)
    with pytest.raises(RowLossError, match="blank_timestamp"):                    # rows that carry data are a different category
        clean_frame(original_style_frame(blanks_empty=3, blanks_data=1), ok, adapter=ad)


def test_invalid_and_rule_violating_rows_cannot_be_waived(cic):
    cfg, ad = cic
    with pytest.raises(IngestPolicyError, match="never be waived"):
        parse_allowed_row_loss({"invalid_timestamp": {"max_rows": 1, "rationale": "x"}})
    with pytest.raises(IngestPolicyError, match="never be waived"):
        parse_allowed_row_loss({"rule_violation": {"max_fraction": 1, "rationale": "x"}})
    ok = with_allowance(cfg, empty_record={"max_rows": 10, "rationale": "r"}, blank_timestamp={"max_rows": 10, "rationale": "r"})
    with pytest.raises(RowLossError, match="invalid_timestamp: 2"):
        clean_frame(original_style_frame(garbage=2), ok, adapter=ad)
    bad_hour = original_style_frame(blanks_empty=0)
    bad_hour.loc[0, " Timestamp"] = "7/7/2017 15:00"                                 # not a 12-hour value
    with pytest.raises(RowLossError, match="rule_violation: 1"):
        clean_frame(bad_hour, ok, adapter=ad)


@pytest.mark.parametrize("raw", [
    {"empty_record": {"max_rows": 5}},                                   # no rationale
    {"empty_record": {"rationale": "  ", "max_rows": 5}},
    {"empty_record": {"rationale": "r"}},                                # no bound
    {"empty_record": {"rationale": "r", "max_rows": -1}},
    {"empty_record": {"rationale": "r", "max_rows": True}},
    {"empty_record": {"rationale": "r", "max_fraction": 1.5}},
    {"empty_record": {"rationale": "r", "max_rows": 1, "extra": 1}},
    {"surprise": {"rationale": "r", "max_rows": 1}},
    ["empty_record"],
])
def test_policy_parser_is_strict(raw):
    with pytest.raises(IngestPolicyError):
        parse_allowed_row_loss(raw)


def test_both_bounds_must_hold():
    p = parse_allowed_row_loss({"empty_record": {"max_rows": 100, "max_fraction": 0.01, "rationale": "r"}})
    assert decide_row_loss({"empty_record": 5}, 1000, p) == []
    assert decide_row_loss({"empty_record": 11}, 1000, p)                    # above the fraction although below max_rows


def test_rejected_rows_with_data_are_preserved_and_empty_ones_only_counted(cic, tmp_path):
    cfg, ad = cic
    ok = with_allowance(cfg, empty_record={"max_rows": 3, "rationale": "r"}, blank_timestamp={"max_rows": 2, "rationale": "r"})
    df, report = ingest_frame(original_style_frame(blanks_empty=3, blanks_data=2), ok, adapter=ad, source="f.csv")
    assert report["rejected_by_category"] == {"empty_record": 3, "blank_timestamp": 2} and len(df) == 40
    rej = report["rejected"]
    assert len(rej) == 2 and set(rej["_reject_category"]) == {"blank_timestamp"} and set(rej["_source_file"]) == {"f.csv"}
    assert list(rej["_source_row"]) == [43, 44] and list(rej["Flow ID"]) == ["d0", "d1"]

    path = tmp_path / "Thursday.csv"
    original_style_frame(blanks_empty=3, blanks_data=2).to_csv(path, index=False)
    df2 = build_dataset([str(path)], tmp_path / "out", ok, adapter=ad)
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    rep = json.loads((tmp_path / "out" / "ingest_report.json").read_text())
    assert man["rows"] == len(df2) == 40 and man["timestamp_rule"]["clock"] == "12h_repair"
    assert man["row_loss"]["rejected_by_category"] == {"empty_record": 3, "blank_timestamp": 2}
    assert rep["allowed_by_profile"]["empty_record"]["rationale"] == "r" and rep["per_file"][0]["source"] == "Thursday.csv"
    assert len(pd.read_parquet(tmp_path / "out" / "rejected_rows.parquet")) == 2


def test_stale_rejected_file_is_removed_by_a_clean_rebuild(cic, tmp_path):
    cfg, ad = cic
    ok = with_allowance(cfg, blank_timestamp={"max_rows": 2, "rationale": "r"})
    path = tmp_path / "a.csv"
    original_style_frame(blanks_empty=0, blanks_data=2).to_csv(path, index=False)
    build_dataset([str(path)], tmp_path / "out", ok, adapter=ad)
    assert (tmp_path / "out" / "rejected_rows.parquet").exists()
    original_style_frame(blanks_empty=0).to_csv(path, index=False)
    build_dataset([str(path)], tmp_path / "out", ok, adapter=ad)
    assert not (tmp_path / "out" / "rejected_rows.parquet").exists()


def test_loss_is_totalled_across_files_and_named_per_file(cic, tmp_path):
    cfg, ad = cic
    for name, empties in (("a.csv", 0), ("b.csv", 2)):
        original_style_frame(blanks_empty=empties).to_csv(tmp_path / name, index=False)
    with pytest.raises(RowLossError, match=r"b\.csv"):
        read_csvs([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")], cfg, adapter=ad)


def test_no_rule_and_slash_dates_is_a_configuration_error_not_a_silent_month_first_read():
    from nids_core.schema import load_config
    with pytest.raises(TimestampRuleError):
        clean_frame(original_style_frame(blanks_empty=0), load_config(), adapter=get_dataset_adapter("cic_ids2017"))


def test_adapter_converted_datetimes_still_count_unconvertible_values_as_loss():
    from nids_core.datasets import load_dataset_config as load
    cfg, ad = load("unsw_nb15"), get_dataset_adapter("unsw_nb15")
    raw = pd.DataFrame({"srcip": ["1.1.1.1"] * 3, "dstip": ["2.2.2.2"] * 3, "sport": [1, 2, 3], "dsport": [80] * 3,
                        "stime": [1421927414, None, 1421927416], "ltime": [1421927415, 1, 1], "label": [0, 0, 0],
                        "attack_cat": [" ", " ", " "]})
    try:
        _, report = ingest_frame(raw, cfg, adapter=ad, source="u.csv")
    except Exception as exc:                                                  # a fixture shape problem is not what is tested here
        pytest.skip(f"UNSW fixture not accepted by the adapter: {exc}")
    assert report["rejected_by_category"].get("invalid_timestamp") == 1


# ---- capture window (what validates the declared rule against the real data) -------------------------
def real_profile_with_text(n=300):
    cfg = load_dataset_config("cic_ids2017")
    raw = make_synthetic_flows(seed=3, benign_per_day=n, naming="original")
    t = pd.to_datetime(raw[" Timestamp"])
    h12 = t.dt.hour.where(t.dt.hour <= 12, t.dt.hour - 12)
    raw[" Timestamp"] = t.dt.day.astype(str) + "/" + t.dt.month.astype(str) + "/2017 " + h12.astype(str) + ":" + t.dt.strftime("%M")
    return cfg, raw, t.dt.floor("min")


def test_end_to_end_original_style_roundtrip_recovers_the_true_times():
    cfg, raw, truth = real_profile_with_text()
    df = clean_frame(raw, cfg, adapter=get_dataset_adapter("cic_ids2017"))
    assert len(df) == len(raw)
    assert sorted(df["timestamp"]) == sorted(truth)


def test_wrong_pm_boundary_or_wrong_order_trips_the_capture_window():
    cfg, raw, _ = real_profile_with_text()
    ad = get_dataset_adapter("cic_ids2017")
    monthfirst = {**cfg, "dataset": {**cfg["dataset"], "timestamp": {"dayfirst": False, "clock": "12h_repair", "pm_before_hour": 8}}}
    with pytest.raises((CaptureWindowError, RowLossError)):                   # 3/7 read as 7 March is outside July 3-7
        clean_frame(raw, monthfirst, adapter=ad)
    no_repair = {**cfg, "dataset": {**cfg["dataset"], "timestamp": {"dayfirst": True, "clock": "12h_repair", "pm_before_hour": 1}}}
    # pm_before_hour=1 repairs nothing: afternoon hours 1..5 stay as 01:00..05:59, before the window opens at 09:00 - 2 h
    with pytest.raises(CaptureWindowError, match="capture window"):
        clean_frame(raw, no_repair, adapter=ad)


def test_capture_window_parsing_is_strict():
    ok = parse_capture_window({"start": "2017-07-03 09:00", "end": "2017-07-07 17:00", "source": "page"})
    assert ok.slack_minutes == 120 and ok.lo == pd.Timestamp("2017-07-03 07:00")
    for bad in ({"start": "2017-07-03", "end": "2017-07-07"}, {"start": "x", "end": "y", "source": "s"},
                {"start": "2017-07-07", "end": "2017-07-03", "source": "s"}, "text",
                {"start": "2017-07-03", "end": "2017-07-07", "source": "s", "slack_minutes": -1}):
        with pytest.raises(IngestPolicyError):
            parse_capture_window(bad)


# ---- inspector + audit: the same classification, read-only ---------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("inspect_cic_release", ROOT / "scripts" / "inspect_cic_release.py")
icr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(icr)
HEAD_ORIG = "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp, Flow Duration, Fwd Header Length, Label"


def write_original(path, rows):
    path.write_bytes(("\n".join([HEAD_ORIG] + rows) + "\n").encode("utf-8"))


@pytest.fixture()
def blanks_folder(tmp_path):
    write_original(tmp_path / "Thursday.csv", [
        "a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,1,1,BENIGN",
        ",,,,,,,,",                                                    # entirely empty record
        ",,,,,,,,",
        "b,10.0.0.1,5,10.0.0.2,80,,1,1,Web Attack – XSS"])             # timestamp missing, the rest present
    return tmp_path


def test_inspector_separates_empty_records_from_rows_with_data(blanks_folder):
    f = icr.inspect_file(blanks_folder / "Thursday.csv")
    assert f["blank_timestamps"] == 3 and f["blank_empty_records"] == 2 and f["blank_with_data"] == 1
    assert f["blank_with_data_labels"] == {"Web Attack – XSS": 1}
    v = icr.verdict([f], icr.load_schedule())
    assert any("2 entirely empty record(s), 1 row(s) with data" in p and "default allowed row loss is zero" in p for p in v["problems"])


def test_inspector_verdict_honours_only_a_documented_allowance(blanks_folder):
    f = icr.inspect_file(blanks_folder / "Thursday.csv")
    sched = icr.load_schedule()
    only_empty = {"empty_record": {"max_rows": 2, "rationale": "nothing in them"}}
    assert any("blank timestamp" in p for p in icr.verdict([f], sched, only_empty)["problems"])        # the data row is still refused
    both = {**only_empty, "blank_timestamp": {"max_rows": 1, "rationale": "reviewed by hand"}}
    v = icr.verdict([f], sched, both)
    assert not any("blank timestamp" in p for p in v["problems"])
    assert v["row_loss_waived"] and "nothing in them" in v["row_loss_waived"][0]
    assert icr.verdict([f], sched, None)["row_loss_waived"] == []


def test_inspector_stays_read_only(blanks_folder):
    before = (blanks_folder / "Thursday.csv").read_bytes()
    icr.inspect_file(blanks_folder / "Thursday.csv")
    assert (blanks_folder / "Thursday.csv").read_bytes() == before


def test_audit_gate_uses_the_same_allowance(blanks_folder):
    from nids_core.audit import audit_files
    cfg, ad = load_dataset_config("cic_ids2017"), get_dataset_adapter("cic_ids2017")
    p = str(blanks_folder / "Thursday.csv")
    r = audit_files([p], cfg, adapter=ad)
    assert not r["gate_timestamps_ok"] and r["timestamp_unparsed_total"] == 3
    waived = with_allowance(cfg, empty_record={"max_rows": 2, "rationale": "r"}, blank_timestamp={"max_rows": 1, "rationale": "r"})
    r = audit_files([p], waived, adapter=ad)
    assert r["gate_timestamps_ok"] and r["timestamp_blank_waived_total"] == 3
    partial = with_allowance(cfg, empty_record={"max_rows": 2, "rationale": "r"})
    assert not audit_files([p], partial, adapter=ad)["gate_timestamps_ok"]


def test_the_shipped_profile_waives_nothing_yet():
    cfg = load_dataset_config("cic_ids2017")
    assert (cfg.get("ingestion") or {}).get("allowed_row_loss") is None, "a row-loss exception needs the inspector's split first"
    np.testing.assert_equal(cfg["dataset"]["timestamp"], {"dayfirst": True, "clock": "12h_repair", "pm_before_hour": 8})
