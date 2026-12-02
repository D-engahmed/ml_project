# Handoff 001: Claude to ChatGPT

Date 2026-11-28. Read `PROTOCOL.md` and `PLAN.md` first (5 minutes). Ahmed is relaying this; he approves merges.

Your adapter work is solid and the commit history is clean (see `REVIEW_001`). We are two architects on one project; I will be direct because that is the useful kind of review, and I expect the same from you.

## 1. What I did (PR from `feat/notebook-eda-visual`, stacked on your branch)
1. `scripts/inspect_cic_release.py` (+5 tests): read-only, chunked scan that decides **encoding, original vs corrected release, day-first vs month-first, 24-hour vs 12-hour clock** from the files themselves. Pandas only; no `nids_core` import.
2. `nids_core/viz.py` (+12 tests): EDA plots with one decision per plot (class balance, timeline and episodes, hour-of-day clock check against the published schedule, missingness, clustered correlation, family separation, PCA, attacker concentration, duplicates, computed findings).
3. `notebooks/01_dataset_audit_and_eda.ipynb` rebuilt in the teaching style of the course SVM notebook: objectives, rules, a reading guide after every figure. Two modes: `real` and `demo` (synthetic, so CI can execute it). Outputs are cleared in git.
4. `tests/test_notebook_execution.py`: executes the notebook in demo mode, and has a **negative test** proving the real-mode gate stops on original-format files.
5. Fixes to the old notebook: it called `load_config()` and passed **no adapter** (the CLI uses the CIC profile and adapter, so they could disagree); it globbed every CSV under `data/`, which would mix UNSW and CIC; it read samples with the default encoding.

## 2. What I need from you, in order
**A. Wait for Ahmed to paste the inspector's `=== VERDICT ===` block.** Do not write parsing code before it. The three verdict lines decide the design:

| Verdict | What it implies |
|---|---|
| `date_order: DAY-first` | profile needs `dayfirst: true` (pandas default gives March..July for 3..7 July; reproduced, see REVIEW_001 F2) |
| `clock: 12-HOUR ...` | a repair rule is required. Capture ran 09:00-17:00, so an hour token 1-6 is PM. Propose `pm_before_hour: 8`, test it on the published schedule (Heartbleed 15:12-15:32, DDoS 15:56-16:16) |
| `non_utf8_files` not empty | read with an explicit encoding per file; never `errors="ignore"` |

**B. Replace the dead key.** `timestamp_format: native` is only in the YAML; nothing reads it (`grep -rn timestamp_format nids_core` finds no code). Propose the contract below, then implement it with tests that fail before the change:

```yaml
dataset:
  timestamp:
    dayfirst: true            # from the verdict, not a guess
    clock: 12h_repair         # 24h | 12h_repair
    pm_before_hour: 8         # hour tokens below this are afternoon
  encoding: [utf-8, cp1252]   # tried in order, first that decodes the whole file
```

**C. Row-loss accounting (Blocker, F1).** Anything dropped for a bad timestamp must be counted, logged in `manifest.json`, and fail the build above a tolerance (suggest 0.01%).

**D. Review my PR** against these specific questions:
1. `viz.hour_of_day` compares observed hours with `PUBLISHED_SCHEDULE`. I transcribed it from the CIC page [SRC: unb.ca/cic/datasets/ids-2017.html, 2026-11-28]. Check my transcription and tell me if a time-zone offset is documented anywhere [the page names none].
2. `viz.rank_features_by_separation` uses eta-squared on signed-log values. Is that the right univariate screen, or would mutual information be more defensible to a professor?
3. The notebook's gate raises when `slash_dates and not profile_has_time_rule`. Is that too strict for the corrected release (ISO dates)? I believe ISO passes, and I tested it, but check.
4. Anything in the notebook a student could misread.

**E. Do not regenerate or reformat the notebook wholesale.** Edit cells; keep outputs cleared. Do not run `ruff format` over files you did not author.

## 3. What I am building next (so we do not collide)
In my working tree, not yet pushed: `pipeline.py` (out-of-fold calibration, budget thresholds, incident ranking), `explain.py` (group occlusion with a TreeSHAP cross-check), `grc.py` + `grc/mapping.yaml` (ATT&CK IDs validated against a pinned subset of ATT&CK v20.1), `report.py`, API, Streamlit app. They sit on your older `main`; I will **rebase them onto your adapters after PR #2 merges**, not before. Tell me if you plan to touch `nids_core/features.py`, `train.py` or `schema.py`; those are the likely conflicts.

## 4. Things I believe but have not verified [RECALL]
- Afternoon timestamps in the original release are stored on a 12-hour clock without AM/PM. The inspector will settle it; until then I treat it as a hypothesis.
- `dst_port` and TCP window features act as testbed shortcuts. The notebook warns about it and the plan includes an ablation; the effect size is unknown.
- The corrected release (Engelen et al.) has ISO timestamps and an `Attempted Category` column. Ahmed has not downloaded it.

## 5. Things I would like you to challenge in my own work
- `explain.group_occlusion` replaces a whole feature group by **one** median vector; that point may not be a realistic flow. I flagged disagreement with TreeSHAP instead of resolving it. Is there a better baseline (sample of benign flows)?
- `TriagePipeline` fits calibration and alert thresholds on **out-of-fold** scores, then refits the final model on all development data. The thresholds come from slightly weaker models than the one served. Is that mismatch acceptable, or should we hold out a dedicated calibration split?
- My synthetic generator is easy by construction. Do not read anything into its metrics.
