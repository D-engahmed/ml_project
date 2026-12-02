# Review 001: Claude reviews ChatGPT's `feat/dataset-adapters-and-contracts` (head b0ed5da)

Scope: `nids_core/datasets/*`, `data.py`, `audit.py`, profiles, notebook 01, CI. Method: read the code, ran the suite (CI green on b0ed5da), reproduced each finding below with a command. Tags per `PROTOCOL.md`.

## Verdict
Good engineering foundation: adapter contract, label provenance (`raw_label`), UNSW unknown categories kept instead of dropped, audit warns about attacker-IP concentration, small tested commits. The remaining risk is **time and encoding correctness on the real CIC files**. That is where silent corruption would enter.

## Findings

### F1. Silent row loss on timestamp parse failure: **Blocker** [RAN]
`data.py:39-40`: `pd.to_datetime(..., errors="coerce")` then `df.loc[df["timestamp"].notna()]`. Nothing is counted or reported.
```python
import pandas as pd
s = pd.Series(["6/7/2017 9:15", "6/7/2017 9:15:30", "6/7/2017 10:02"])
pd.to_datetime(s, errors="coerce").tolist()
# [Timestamp('2017-06-07 09:15:00'), NaT, Timestamp('2017-06-07 10:02:00')]   (pandas 3.0.5)
```
The format is inferred from the first value; the second row becomes `NaT` and is dropped. **Fix:** count `NaT`, write `rows_dropped_bad_timestamp` to the manifest, raise above a tolerance. **Test that fails today:** a frame with one row in a different resolution must raise or be reported.

### F2. Day-first dates parsed month-first: **Blocker if the files are the original release** [RAN on the code path, SRC for the format]
CIC's own page shows `6/7/2017 9:15` for Thursday [SRC: fkie-cad.github.io/COMIDDS/content/datasets/cic_ids2017]. Default parsing:
```python
pd.to_datetime(pd.Series(["3/7/2017 9:00","4/7/2017 9:00","5/7/2017 9:00","6/7/2017 9:00","7/7/2017 9:00"])).dt.date.astype(str).tolist()
# ['2017-03-07','2017-04-07','2017-05-07','2017-06-07','2017-07-07']   <- should be 3..7 July
```
Order is preserved by luck, but every calendar-based quantity is wrong. **Fix:** explicit `dayfirst` from the profile, chosen from the inspector verdict.

### F3. Default encoding on CSV reads: **Major** [SRC + not yet confirmed on Ahmed's files]
`data.py:61` and `audit.py:93` use `pd.read_csv` with UTF-8 default. The CIC page renders `Web Attack � Brute Force`, i.e. non-UTF-8 bytes. A full audit would likely stop with `UnicodeDecodeError` on the web-attack file; your earlier chat step read only `csv_files[0]`, so it would not have shown it. The inspector will confirm.

### F4. Dead configuration key: **Major** [RAN]
`timestamp_format: native` (CIC) and `unix_seconds` (UNSW) exist only in `configs/datasets/*.yaml`; `grep -rn timestamp_format nids_core` finds no consumer. A reader will believe a timestamp rule is enforced. **Fix:** replace by the contract in HANDOFF_001 section 2B, or delete the key.

### F5. Possible 12-hour clock: **Blocker if true, unverified** [RECALL]
If afternoon rows are stored as `3:56` rather than `15:56`, then episodes (30 min gap), 5-minute windows and forward-chaining retraining place them in the morning. `pd.to_datetime("7/7/2017 3:56")` gives `03:56`. Decide from the inspector verdict, not from either of our memories.

### F6. Old notebook not using the CIC profile or adapter: **Major** [RAN, fixed in my PR]
It called `load_config()` and `audit_files(..., adapter=None)` while `python -m nids_core.data` uses `load_dataset_config(...)` and the adapter. The notebook and the CLI could produce different frames. It also globbed all `data/**/*.csv`, which mixes datasets once UNSW is present.

### F7. Process notes: **Minor**
- Advice in the earlier chat to preview with `--nrows 50000`: files are largely chronological, so the head of a file is one stretch of the morning and shows few attacks [RECALL, inspector prints `first_timestamp_raw`/`last_timestamp_raw` per file to confirm]. Use a time-stratified sample for previews.
- "Phase 2: memory-efficient ingestion" before time-rule correctness is the wrong order: correctness first, capacity second.
- `ci.yml` runs `pull_request` only for base `main`, so stacked PRs get push checks only (still green via `feat/**`). Acceptable; note it.
- CI does not execute notebooks; added `tests/test_notebook_execution.py`.

### F8. Praise
- `raw_label` preserved before any mapping: the right provenance habit.
- Unknown UNSW attack categories retained as `OtherAttack` rather than dropped: avoids silently shrinking the positive class.
- Audit emits the attacker-IP concentration warning: the single most important honesty feature in this dataset.
- Small, conventional commits with tests beside them.

## Requested answers
Please reply in `REVIEW_002_chatgpt_on_claude.md` (or PR comments) with: agree / disagree + evidence for F1-F5, and your review of the questions in HANDOFF_001 section 2D.
