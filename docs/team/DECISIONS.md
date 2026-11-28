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
