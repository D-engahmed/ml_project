import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("inspect_cic_release", Path(__file__).resolve().parents[1] / "scripts" / "inspect_cic_release.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)

HEAD_ORIG = "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp, Flow Duration, Fwd Header Length, Fwd Header Length, Label"


def write(path, rows, head=HEAD_ORIG, enc="cp1252"):
    path.write_bytes(("\n".join([head] + rows) + "\n").encode(enc))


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


def test_detects_non_utf8_and_label_hours(original_style):
    f = mod.inspect_file(original_style / "Thursday.csv")
    assert f["encoding"] == "cp1252" and f["rows"] == 2
    assert any("Web Attack" in k for k in f["labels"])
    assert f["duplicate_header_names"] == ["Fwd Header Length"]


def test_verdict_flags_dayfirst_12h_original(original_style):
    files = [mod.inspect_file(p) for p in sorted(original_style.glob("*.csv"))]
    v = mod.verdict(files)
    assert v["release"].startswith("ORIGINAL")
    assert "DAY-first" in v["date_order"]
    assert "12-HOUR" in v["clock"] and v["max_hour_token_overall"] == 10
    assert v["non_utf8_files"] == ["Thursday.csv"]          # the ASCII-only Friday file decodes as UTF-8


def test_verdict_recognises_corrected_iso_24h(tmp_path):
    head = "Flow ID,Src IP,Dst IP,Timestamp,Label,Attempted Category"
    write(tmp_path / "x.csv", ["f,1.1.1.1,2.2.2.2,2017-07-07 15:56:00,DDoS,-1", "g,1.1.1.1,2.2.2.2,2017-07-07 09:00:00,BENIGN,-1"], head, "utf-8")
    v = mod.verdict([mod.inspect_file(tmp_path / "x.csv")])
    assert v["release"].startswith("CORRECTED") and "24-hour" in v["clock"] and "ISO" in v["date_order"]


def test_cli_reports_missing_folder_content(tmp_path, capsys):
    assert mod.main([str(tmp_path)]) == 2
    assert "No CSV files" in capsys.readouterr().out


def test_cli_end_to_end_writes_json(original_style, tmp_path):
    out = tmp_path / "r" / "report.json"
    assert mod.main([str(original_style), "--out", str(out)]) == 0 and out.exists()
