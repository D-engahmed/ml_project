"""Run notebook 01 end to end in demo mode (synthetic data). Guards against notebook rot:
a notebook that parses but fails at run time is worse than no notebook."""
import os
from pathlib import Path

import nbformat
import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "01_dataset_audit_and_eda.ipynb"


def test_notebook_01_runs_in_demo_mode_and_produces_figures(monkeypatch):
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("SENTINELX_MODE", "demo")
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    nb = nbformat.read(NB, as_version=4)
    nbclient.NotebookClient(nb, timeout=420, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}}).execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    assert not errors
    images = sum("image/png" in o.get("data", {}) for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert images >= 9, f"expected the EDA figures, got {images}"
    text = "".join(str(o.get("text", "")) for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "MODE = demo" in text and "DEMO MODE" in "".join(str(o.get("data", {})) for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert os.environ.get("SENTINELX_MODE") == "demo"


def test_real_mode_gate_passes_on_original_cic_with_proven_12h_rule(tmp_path, monkeypatch):
    """Canonical filename weekday plus the production loader canary prove the original CIC rule."""
    head = "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp, Flow Duration, Label"
    thursday_rows = [
        head,
        "a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,10,Web Attack – Brute Force",
    ]
    friday_rows = [
        head,
        "b,10.0.0.1,5,10.0.0.2,80,7/7/2017 3:56,10,DDoS",
        "c,10.0.0.9,5,10.0.0.2,80,7/7/2017 4:10,10,BENIGN",
    ]
    (tmp_path / "Thursday-WorkingHours.csv").write_bytes(("\n".join(thursday_rows) + "\n").encode("cp1252"))
    (tmp_path / "Friday-WorkingHours.csv").write_text("\n".join(friday_rows) + "\n", encoding="utf-8")
    nbclient, nb, client = _run_through_gate(
        tmp_path, monkeypatch, rule={"dayfirst": True, "clock": "12h_repair", "pm_before_hour": 8}
    )
    client.execute()
    output = "".join(str(o.get("text", "")) for cell in nb.cells for o in cell.outputs)
    assert "Gate passed." in output
ORIGINAL_ROWS = ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,10,Web Attack – Brute Force",
                 "b,10.0.0.1,5,10.0.0.2,80,7/7/2017 3:56,10,DDoS", "c,10.0.0.9,5,10.0.0.2,80,7/7/2017 4:10,10,BENIGN"]
ORIGINAL_HEAD = "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp, Flow Duration, Label"


def _original_folder(tmp_path, rows=ORIGINAL_ROWS):
    (tmp_path / "Thursday-WorkingHours.csv").write_bytes(("\n".join([ORIGINAL_HEAD, *rows]) + "\n").encode("cp1252"))


def test_real_mode_gate_stops_on_original_release_formats_when_no_rule_is_declared(tmp_path, monkeypatch):
    """The gate exists to refuse day-first / 12-hour / non-UTF-8 files. Prove it actually refuses without a declaration."""
    _original_folder(tmp_path)
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch, rule=None)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    msg = str(exc.value)
    assert "TIME / FORMAT GATE FAILED" in msg
    assert "explicit timestamp rule" in msg                                       # the rule reason, not just a flag
    assert "clock is 12H_SUSPECTED" in msg                                        # evidence against a declared 24h, or none


def test_shipped_profile_declares_the_original_releases_rule_and_the_gate_accepts_it(tmp_path, monkeypatch):
    """The user's real failure: slash dates, 12-hour clock. The shipped profile now declares what the loader applies."""
    _original_folder(tmp_path)
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch, rule=SHIPPED)
    client.execute()
    out = "".join(str(o.get("text", "")) for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "Gate passed." in out and "cannot confirm that boundary" in out        # opens, and says what it could not confirm


def test_shipped_rule_still_refuses_files_that_contradict_it(tmp_path, monkeypatch):
    _original_folder(tmp_path, ["a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,10,BENIGN",
                                "b,10.0.0.1,5,10.0.0.2,80,7/7/2017 15:56,10,DDoS",       # hour 15 cannot be on a 12-hour clock
                                "c,10.0.0.1,5,10.0.0.2,80,7/7/2017 16:05,10,DDoS"])
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch, rule=SHIPPED)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    assert "TIME / FORMAT GATE FAILED" in str(exc.value) and "repairs a 12-hour clock" in str(exc.value)


def test_blank_timestamp_rows_stop_the_gate_with_their_split(tmp_path, monkeypatch):
    _original_folder(tmp_path, [*ORIGINAL_ROWS, ",,,,,,,", "d,10.0.0.1,5,10.0.0.2,80,,10,DDoS"])
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch, rule=SHIPPED)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    msg = str(exc.value)
    assert "2 blank timestamp(s)" in msg and "1 entirely empty record(s), 1 row(s) with data" in msg and "default allowed row loss is zero" in msg


def test_real_mode_with_no_csv_in_raw_dir_refuses_instead_of_falling_back(tmp_path, monkeypatch):
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("SENTINELX_MODE", "real")
    monkeypatch.setenv("SENTINELX_RAW_DIR", str(tmp_path))                          # empty folder
    nb = nbformat.read(NB, as_version=4)
    client = nbclient.NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}})
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    assert "no CSV files" in str(exc.value)


def test_real_mode_gate_stops_on_unknown_release(tmp_path, monkeypatch):
    nbclient = pytest.importorskip("nbclient")
    (tmp_path / "ml.csv").write_text("Destination Port, Flow Duration, Label\n80,10,BENIGN\n443,12,DDoS\n", encoding="utf-8")
    monkeypatch.setenv("SENTINELX_MODE", "real")
    monkeypatch.setenv("SENTINELX_RAW_DIR", str(tmp_path))
    nb = nbformat.read(NB, as_version=4)
    client = nbclient.NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}})
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    assert "TIME / FORMAT GATE FAILED" in str(exc.value) and "UNKNOWN" in str(exc.value)


# ---- ISO dates must not bypass the clock gate -----------------------------------------------------------------
ISO_HEAD = "Flow ID,Src IP,Src Port,Dst IP,Dst Port,Timestamp,Flow Duration,Label,Attempted Category"


def _iso_folder(tmp_path, rows):
    lines = [ISO_HEAD] + [f"f{i},10.0.0.1,5,10.0.0.2,80,{ts},10,{lab},-1" for i, (ts, lab) in enumerate(rows)]
    (tmp_path / "iso.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


SHIPPED = "shipped"


def _run_through_gate(tmp_path, monkeypatch, rule=None):
    """Execute notebook 01 up to and including the time gate cell only.
    `rule` simulates the team's DECLARED timestamp rule (dataset.timestamp in the profile): it is injected into the
    in-memory notebook just before the gate. With no rule, the helper removes the profile rule to test the negative path."""

 
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("SENTINELX_MODE", "real")
    monkeypatch.setenv("SENTINELX_RAW_DIR", str(tmp_path))
    nb = nbformat.read(NB, as_version=4)
    last = max(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and "TIME / FORMAT GATE FAILED" in c.source)
    nb.cells = nb.cells[: last + 1]
    if rule is None:
        nb.cells.insert(last, nbformat.v4.new_code_cell('CFG.setdefault("dataset", {}).pop("timestamp", None)'))
    else:

        nb.cells.insert(last, nbformat.v4.new_code_cell('CFG["dataset"].pop("timestamp", None)'))
    elif rule != SHIPPED:
        nb.cells.insert(last, nbformat.v4.new_code_cell(f'CFG.setdefault("dataset", {{}})["timestamp"] = {rule!r}'))
    client = nbclient.NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}})
    return nbclient, nb, client


def test_iso_dates_with_12h_suspected_clock_stop_the_gate(tmp_path, monkeypatch):
    _iso_folder(tmp_path, [("2017-07-07 03:56:00", "DDoS"), ("2017-07-07 04:10:00", "DDoS"),
                           ("2017-07-07 09:00:00", "BENIGN"), ("2017-07-07 10:00:00", "BENIGN")])
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    assert "TIME / FORMAT GATE FAILED" in str(exc.value) and "clock is 12H_SUSPECTED" in str(exc.value)


def test_iso_dates_with_undetermined_clock_and_no_declaration_stop_the_gate(tmp_path, monkeypatch):
    _iso_folder(tmp_path, [("2017-07-04 09:30:00", "FTP-Patator"), ("2017-07-04 10:00:00", "BENIGN"),
                           ("2017-07-04 11:00:00", "BENIGN")])
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    assert "TIME / FORMAT GATE FAILED" in str(exc.value) and "clock convention is not established" in str(exc.value)


DECLARED_24H = {"clock": "24h"}
FRIDAY_DDOS = [("2017-07-07 15:56:00", "DDoS"), ("2017-07-07 16:05:00", "DDoS"), ("2017-07-07 09:00:00", "BENIGN"),
               ("2017-07-07 14:00:00", "BENIGN")]


def test_iso_24h_evidence_without_a_declared_rule_does_not_open_the_gate(tmp_path, monkeypatch):
    """The schedule match is plausible, but the schedule is approximate and names no time zone: not a convention."""
    _iso_folder(tmp_path, FRIDAY_DDOS)
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    msg = str(exc.value)
    assert "TIME / FORMAT GATE FAILED" in msg and "clock convention is not established" in msg
    assert "clock is 24H_PLAUSIBLE" not in msg                       # the evidence itself is not the complaint


def test_iso_24h_evidence_plus_a_declared_rule_passes_the_clock_gate(tmp_path, monkeypatch):
    _iso_folder(tmp_path, FRIDAY_DDOS)
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch, rule=DECLARED_24H)
    client.execute()
    assert "Gate passed." in "".join(str(o.get("text", "")) for c in nb.cells if c.cell_type == "code" for o in c.outputs)


@pytest.mark.parametrize("rows,fragment", [
    ([("2017-07-07 03:56:00", "DDoS"), ("2017-07-07 04:10:00", "DDoS")], "clock is 12H_SUSPECTED"),
    ([("2017-07-07 15:56:00", "DDoS"), ("2017-07-07 03:58:00", "DDoS")], "clock is CONFLICT"),
])
def test_a_declared_rule_does_not_override_contradicting_evidence(tmp_path, monkeypatch, rows, fragment):
    _iso_folder(tmp_path, rows)
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch, rule=DECLARED_24H)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    assert "TIME / FORMAT GATE FAILED" in str(exc.value) and fragment in str(exc.value)


@pytest.mark.parametrize("rows", [
    [("2017-07-04 09:30:00", "FTP-Patator"), ("2017-07-04 10:00:00", "BENIGN")],               # no afternoon label at all
    [("2017-07-06 15:56:00", "DDoS"), ("2017-07-06 16:05:00", "DDoS")],                        # right time, wrong weekday
    [("2017-07-07 15:00:00", "DDoS"), ("2017-07-07 16:59:00", "DDoS")],                        # outside the published minutes
])
def test_inconclusive_schedule_evidence_does_not_veto_a_declared_24h_clock_but_is_reported(tmp_path, monkeypatch, rows):
    _iso_folder(tmp_path, rows)
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch, rule=DECLARED_24H)
    client.execute()
    out = "".join(str(o.get("text", "")) for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "Gate passed." in out and "neither supports nor contradicts" in out


@pytest.mark.parametrize("ts,fragment", [
    ("2017-07-07 99:99", "invalid timestamp"), ("2017-07-07 15:99", "invalid timestamp"),
    ("2017-07-07 15:56:99", "invalid timestamp"), ("2017-02-30 15:56", "invalid timestamp"),
    ("2017-02-29 15:56", "invalid timestamp"), ("2017-07-07 15:56:00 PM", "invalid timestamp"),
])
def test_invalid_iso_timestamps_stop_the_notebook_gate(tmp_path, monkeypatch, ts, fragment):
    _iso_folder(tmp_path, [("2017-07-07 15:56:00", "DDoS"), ("2017-07-07 16:05:00", "DDoS"), (ts, "DDoS")])
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    msg = str(exc.value)
    assert "TIME / FORMAT GATE FAILED" in msg and fragment in msg and "clock is INVALID" in msg


def test_leap_day_iso_timestamp_is_valid(tmp_path, monkeypatch):
    """2016-02-29 is a real date (a Monday: the schedule evidence is inconclusive, which is a note and not a veto)."""
    _iso_folder(tmp_path, [("2016-02-29 15:56:00", "DDoS"), ("2016-02-29 16:05:00", "DDoS")])
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch, rule=DECLARED_24H)
    client.execute()
    assert "Gate passed." in "".join(str(o.get("text", "")) for c in nb.cells if c.cell_type == "code" for o in c.outputs)


def test_mixed_hours_within_one_label_stop_the_gate_even_with_iso_dates(tmp_path, monkeypatch):
    _iso_folder(tmp_path, [("2017-07-07 15:56:00", "DDoS"), ("2017-07-07 03:58:00", "DDoS"), ("2017-07-07 16:05:00", "DDoS")])
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    assert "clock is CONFLICT" in str(exc.value)


def test_ambiguous_slash_dates_stop_the_notebook_gate(tmp_path, monkeypatch):
    head = "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp, Flow Duration, Label"
    rows = [f"f{i},10.0.0.1,5,10.0.0.2,80,{d}/7/2017 {h}:15,10,{lab}" for i, (d, h, lab) in
            enumerate([(7, 15, "DDoS"), (6, 9, "BENIGN")])]
    (tmp_path / "orig.csv").write_text("\n".join([head] + rows) + "\n", encoding="utf-8")
    nbclient, nb, client = _run_through_gate(tmp_path, monkeypatch)
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    assert "date order is AMBIGUOUS" in str(exc.value) and "explicit timestamp rule" in str(exc.value)
