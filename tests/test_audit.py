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
