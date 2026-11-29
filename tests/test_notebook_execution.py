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


def test_real_mode_gate_stops_on_original_release_formats(tmp_path, monkeypatch):
    """The gate exists to refuse day-first / 12-hour / non-UTF-8 files. Prove it actually refuses."""
    nbclient = pytest.importorskip("nbclient")
    head = "Flow ID, Source IP, Source Port, Destination IP, Destination Port, Timestamp, Flow Duration, Label"
    rows = [head,
            "a,10.0.0.1,5,10.0.0.2,80,6/7/2017 9:15,10,Web Attack – Brute Force",
            "b,10.0.0.1,5,10.0.0.2,80,7/7/2017 3:56,10,DDoS", "c,10.0.0.9,5,10.0.0.2,80,7/7/2017 4:10,10,BENIGN"]
    (tmp_path / "Thursday-WorkingHours.csv").write_bytes(("\n".join(rows) + "\n").encode("cp1252"))
    monkeypatch.setenv("SENTINELX_MODE", "real")
    monkeypatch.setenv("SENTINELX_RAW_DIR", str(tmp_path))
    nb = nbformat.read(NB, as_version=4)
    client = nbclient.NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(NB.parent)}})
    with pytest.raises(nbclient.exceptions.CellExecutionError) as exc:
        client.execute()
    msg = str(exc.value)
    assert "TIME / FORMAT GATE FAILED" in msg
    assert "apply_timestamp_rule" in msg or "explicit timestamp rule" in msg      # the rule/loader reason, not just a flag
    assert "clock is" in msg                                                      # 12H/undetermined clock reported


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
