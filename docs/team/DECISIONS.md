# Decision log

One entry per decision that changes what we build or what we may claim. Format: context, decision, alternatives rejected, who agreed, evidence.

## D-001 Headline incident metric: false alerts per benign hour (2026-11-28)
Context: labels in CIC-IDS2017 are defined by (time interval, attacker IPs); only a few attacker IPs exist. Decision: headline = false alerts per benign hour at fixed alert budgets; attack-window recall is reported with cluster-bootstrap CIs and labelled optimistic. Rejected: accuracy, ROC-AUC (hide the budget). Evidence: `viz.attacker_sources`, audit warning.

## D-002 Explanations: group occlusion primary, TreeSHAP cross-check (2026-11-28)
Context: on synthetic data TreeSHAP and occlusion disagreed on the top feature group for some families (LightGBM PortScan 2% agreement; interventional vs path-dependent SHAP made no difference). The deletion test cannot arbitrate because occlusion passes it by construction. Decision: show occlusion at group level with a `consistent / disputed` flag from the cross-check. Re-check on real data. Status: **proposed, needs ChatGPT's review.**

## D-003 Duplicates flagged, not deleted (2026-11-28)
Training and evaluation use de-duplicated rows; incident windows keep all rows because flow count per window is an input to the incident score.

## D-004 Do not write timestamp parsing until the inspector verdict arrives (2026-11-28)
Context: day-first, 12-hour and encoding questions have a decisive empirical test on Ahmed's files. Decision: wait for the verdict; then implement the profile contract in HANDOFF_001 2B.

## D-005 Release classification has an UNKNOWN class; folder verdict can be MIXED (2026-11-29)
Context: not every file carries evidence (MachineLearningCSV has no IPs or timestamps; the absence of `Attempted Category` is not evidence either). Decision: per file `ORIGINAL | CORRECTED | INCONSISTENT | UNKNOWN` from positive signals only (IP header style, `Attempted Category`, date style), each with its evidence and conflicts listed; folder adds `MIXED`. Only ORIGINAL or CORRECTED with no structural problems is `clean` (exit 0); anything else exits 3. Exit 0 does not mean timestamps are valid. Review: Ahmed's conditions A and the final approval list. Evidence: `tests/test_inspect_cic_release.py`.

## D-006 The timestamp gate proves consumption, not a flag (2026-11-29)
Context: a mutable Boolean saying "timestamps are handled" can go stale. Decision: `nids_core/datasets/timestamp_rule.py` validates the rule strictly (an empty mapping is invalid) and hands the loader canary strings with unambiguous calendar meaning; the gate opens only if the loader exposes `apply_timestamp_rule` and returns the right datetimes. `12h_repair` has no canary until its semantics are decided after the inspector verdict. No real loader consumes a rule yet, so every slash-date gate stays closed (phase D is blocked). Rejected: module-level `TIMESTAMP_RULE_CONSUMED`.

## D-007 One schedule file; it is a plausibility reference (2026-11-29)
Decision: `configs/datasets/cic_ids2017_schedule.json` is the single source for the inspector and plots. It keeps the page's wording (`source_text`) apart from the normalised 24-hour `start`/`end`, marks entries `window` or `envelope`, records that the page names no time zone, mixes a.m./p.m. with 24-hour notation, and was extracted by a fetch tool (`verified_by_human: false`). Families come from the profile's own label rules; unmapped entries are reported, never guessed. This fixes the DDoS end time (16:16, not 16:20). Agreement with the schedule is never evidence that parsing is correct.

## D-008 Two separation statistics, defined, exact (2026-11-29)
Decision: `eta2_natural` (conventional, observed class mix) and `eta2_balanced` (equal class weights, benign counted as one class: B/(B+W) with B the variance of class means and W the mean of class variances, always within 0 to 1; constant feature = 0). Both are exact over every row, with per-family counts and `low_n` flags (below 30); no family is hidden. The correlation heatmap uses a separate per-family-capped sample. Balanced eta-squared is a diagnostic ranking, not evidence of generalisation. Regression test: 200,000 benign + 20 Heartbleed rows.

## D-009 Scope split between PR #3 and PR #4 (2026-11-29)
PR #3 stays independently testable: inspector, schedule, rule contract, viz, notebook. Shared ingestion (incremental-decoder encoding validation checking the decoded value, row-loss accounting with a configurable, justified threshold, manifest v2 provenance) goes into PR #4, stacked on PR #3, and replaces the readers in `data.py` and `audit.py`. Phase D stays blocked until Ahmed supplies the inspector verdict.
