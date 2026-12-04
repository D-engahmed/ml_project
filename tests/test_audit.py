import json

import pandas as pd

from nids_core.audit import audit_files, format_report, main


def _write(tmp_path, raw, name, style):
    df = raw.copy()
    if style == "original":      # original CSV naming, with the leading spaces
        df = df.rename(columns={"Src IP": " Source IP", "Dst IP": " Destination IP", "Label": " Label"})
    path = tmp_path / name
    df.to_csv(path, index=False)
    return str(path)


def test_audit_passes_on_both_naming_styles(tmp_path, raw_flows, cfg):
    for style in ("corrected", "original"):
        rep = audit_files([_write(tmp_path, raw_flows, f"{style}.csv", style)], cfg)
        assert rep["gate_columns_ok"], rep["warnings"]
        assert rep["attackers_by_family"]["DoS"]["distinct_src_ips"] == 1
        assert rep["distinct_attacker_ips"] == 1
        assert any("distinct attacker source IPs" in w for w in rep["warnings"])


def test_audit_fails_when_columns_missing(tmp_path, raw_flows, cfg):
    path = _write(tmp_path, raw_flows.drop(columns=["Timestamp"]), "bad.csv", "corrected")
    rep = audit_files([path], cfg)
    assert not rep["gate_columns_ok"]
    assert any("timestamp" in w for w in rep["warnings"])


def test_audit_flags_unmapped_labels_duplicates_and_attempted(tmp_path, raw_flows, cfg):
    raw = pd.concat([raw_flows, raw_flows.iloc[:300]], ignore_index=True)    # exact duplicates
    raw.loc[raw.index[:60], "Label"] = "Totally New Attack"
    raw.loc[raw.index[100:160], "Label"] = "DoS Hulk - Attempted"
    rep = audit_files([_write(tmp_path, raw, "x.csv", "corrected")], cfg)
    text = " ".join(rep["warnings"])
    assert "Totally New Attack" in text and "Attempted" in text and "Duplicate" in text


def test_cli_writes_report(tmp_path, raw_flows, capsys):
    path = _write(tmp_path, raw_flows, "c.csv", "corrected")
    assert main([path, "--out", str(tmp_path / "out")]) == 0
    assert json.loads((tmp_path / "out" / "audit.json").read_text())["gate_columns_ok"]
    assert "GATE columns ok: True" in capsys.readouterr().out


def test_format_report_runs(tmp_path, raw_flows, cfg):
    rep = audit_files([_write(tmp_path, raw_flows, "c.csv", "corrected")], cfg)
    assert "Labels:" in format_report(rep)


def test_unparsed_timestamps_are_a_gate_not_a_statistic(tmp_path, raw_flows, cfg, capsys):
    raw = raw_flows.copy()
    raw["Timestamp"] = raw["Timestamp"].astype("string")
    raw.loc[raw.index[:3], "Timestamp"] = "2017-07-07 15:99"          # invalid minute
    raw.loc[raw.index[3], "Timestamp"] = None                         # blank
    path = _write(tmp_path, raw, "t.csv", "corrected")
    rep = audit_files([path], cfg)
    assert rep["gate_columns_ok"] and not rep["gate_timestamps_ok"] and rep["timestamp_unparsed_total"] == 4
    assert any(w.startswith("GATE FAIL") and "timestamp" in w for w in rep["warnings"])
    assert main([path, "--out", str(tmp_path / "out")]) == 1          # the CLI exits non-zero
    assert "GATE timestamps ok: False" in capsys.readouterr().out


def test_clean_timestamps_keep_the_gate_open(tmp_path, raw_flows, cfg):
    rep = audit_files([_write(tmp_path, raw_flows, "c.csv", "corrected")], cfg)
    assert rep["gate_timestamps_ok"] and rep["timestamp_unparsed_total"] == 0


def test_audit_separates_structurally_empty_records_from_flows(tmp_path, raw_flows, cfg):
    raw = raw_flows.iloc[:1].copy()
    empty = pd.DataFrame([{column: None for column in raw.columns}])
    path = _write(tmp_path, pd.concat([raw, empty], ignore_index=True), "empty.csv", "corrected")
    rep = audit_files([path], cfg)
    file_report = rep["files"]["empty.csv"]
    assert file_report["rows"] == 2 and file_report["data_rows"] == 1
    assert file_report["empty_records_excluded"] == 1
    assert rep["structural_empty_records_excluded"] == 1
    assert rep["gate_timestamps_ok"] and rep["timestamp_unparsed_total"] == 0


def test_audit_still_blocks_a_nonempty_row_with_a_blank_timestamp(tmp_path, raw_flows, cfg):
    raw = raw_flows.iloc[:1].copy()
    raw["Timestamp"] = None
    path = _write(tmp_path, raw, "blank_timestamp.csv", "corrected")
    rep = audit_files([path], cfg)
    assert not rep["gate_timestamps_ok"] and rep["timestamp_unparsed_total"] == 1
    assert rep["files"]["blank_timestamp.csv"]["empty_records_excluded"] == 0


def test_date_only_value_is_rejected_even_though_pandas_parses_it(tmp_path, raw_flows, cfg):
    """pandas.to_datetime accepts '2017-07-07'; the shared whole-string contract (a time component is required) does not."""
    import pandas as pd
    assert not pd.isna(pd.to_datetime("2017-07-07"))                  # the premise: pandas is more lenient
    raw = raw_flows.copy()
    raw["Timestamp"] = raw["Timestamp"].astype("string")
    raw.loc[raw.index[:2], "Timestamp"] = "2017-07-07"
    rep = audit_files([_write(tmp_path, raw, "d.csv", "corrected")], cfg)
    assert not rep["gate_timestamps_ok"] and rep["timestamp_unparsed_total"] == 2


def test_audit_and_inspector_agree_on_the_same_values(tmp_path, raw_flows, cfg):
    from nids_core.datasets.timestamps import analyse_timestamps
    values = ["2017-07-07 15:56:00", "2017-07-07", "2017-07-07 15:99", "2017-07-07 15:56:00 PM", "2017-02-29 10:00:00", "2016-02-29 10:00:00"]
    bad = int((~analyse_timestamps(pd.Series(values, dtype="string"))["valid"]).sum())
    raw = raw_flows.iloc[: len(values)].copy()
    raw["Timestamp"] = pd.Series(values, index=raw.index, dtype="string")
    rep = audit_files([_write(tmp_path, raw, "p.csv", "corrected")], cfg)
    assert rep["timestamp_unparsed_total"] == bad == 4


def test_all_numeric_cic_timestamp_column_uses_the_text_contract_and_matches_the_inspector(tmp_path, raw_flows, cfg):
    """read_csv infers int64 for a bare-integer Timestamp column and pandas would read it as nanoseconds since 1970;
    the CIC adapter leaves the column unchanged, so the audit must judge it as text exactly like the inspector does."""
    import importlib.util
    from pathlib import Path

    import pandas as pd

    raw = raw_flows.copy()
    raw["Timestamp"] = [20170707155600 + i for i in range(len(raw))]          # integers, e.g. a stripped YYYYMMDDhhmmss
    path = _write(tmp_path, raw, "n.csv", "corrected")
    assert pd.api.types.is_integer_dtype(pd.read_csv(path)["Timestamp"])        # the premise: pandas infers int64 ...
    assert pd.to_datetime(pd.read_csv(path)["Timestamp"], errors="coerce").notna().all()    # ... and would accept it

    rep = audit_files([path], cfg)
    assert not rep["gate_timestamps_ok"] and rep["timestamp_unparsed_total"] == len(raw)
    assert main([path, "--out", str(tmp_path / "out")]) == 1

    spec = importlib.util.spec_from_file_location("inspect_cic_release", Path(__file__).resolve().parents[1] / "scripts" / "inspect_cic_release.py")
    insp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(insp)
    info = insp.inspect_file(Path(path))
    assert info["invalid_timestamps"] == rep["timestamp_unparsed_total"]        # parity: same count from the same file


def test_adapter_converted_datetime_column_keeps_native_handling(tmp_path):
    """UNSW epochs are normalised to datetimes by the adapter; unconvertible ones become NaT and are counted."""
    import pandas as pd

    from nids_core.audit import _timestamp_gate_info
    col = pd.to_datetime(pd.Series([1421927414, None, 1421927416]), unit="s", utc=True, errors="coerce")
    info = _timestamp_gate_info(col)
    assert info["timestamp_unparsed"] == 1 and "native datetime" in info["timestamp_contract"]
    assert _timestamp_gate_info(pd.Series([1421927414, 1421927415]))["timestamp_unparsed"] == 2      # bare numbers: text contract
