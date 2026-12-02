# SentinelX — Engineering To-Do

This file is the source of truth for implementation status. Check an item only when its acceptance condition is met and evidence is committed.

## Status legend
- [x] Implemented in the repository and covered by code/tests.
- [ ] Not implemented or not yet validated on the real dataset.

## Phase 0 — Repository and engineering foundation
- [x] Python package structure and central YAML configuration.
- [x] Git ignore rules for datasets, reports, model artifacts, and local environments.
- [x] Unit tests built around synthetic CIC-style flows.
- [x] Regression test for read-only NumPy arrays returned by pandas 3 / copy-on-write paths.
- [ ] CI run green on GitHub Actions.
- [ ] Document exact supported Python/dependency versions after a clean environment build.

**Done when:** a fresh clone can be installed, linted, and tested with documented commands.

## Phase 1 — Real dataset gate and EDA
- [x] Column normalisation for corrected and original-style CIC CSV headers.
- [x] Label parsing, attempted-label policy, and configurable family mapping.
- [x] Audit command for required columns, label inventory, numeric coercion, NaN/Inf, duplicates, and attacker source-IP counts.
- [x] Data build command producing Parquet and a manifest.
- [x] Starter dataset audit and EDA notebook.
- [x] Dataset adapter contract and separate CIC-IDS2017 / UNSW-NB15 profiles.
- [x] UNSW binary-label preservation, attack-category conflict flags, and explicit OtherAttack fallback.
- [x] Train-fitted categorical one-hot preprocessing for configured nominal fields.
- [ ] Add bounded-memory chunked CSV-to-Parquet ingestion.
- [ ] Identify exact dataset release and record source, date, hashes, and usage terms.
- [ ] Run full audit on actual local CIC and UNSW CSVs and commit sanitized audit summaries (no raw IP addresses).
- [ ] Resolve every unmapped label intentionally; document every label merge/drop.
- [ ] Verify source IP, destination IP, timestamp, flow ID, and attempted-label fields on the chosen release.
- [ ] Inspect duplicate rates per file and across files.
- [ ] Generate EDA insights: class distribution, time, duration, packet/byte volume, protocol/ports, missingness, duplicates, and correlations.
- [ ] Confirm sufficient attack episodes per family for grouped evaluation; merge/exclude tiny families only with rationale.

**Done when:** reports/audit.json passes the column gate, warnings are reviewed, and data/processed/manifest.json is reproducible.

## Phase 2 — Flow model baselines and calibration
- [x] Logistic Regression adapter.
- [x] Random Forest adapter.
- [x] LightGBM adapter.
- [x] MLP adapter (PyTorch with a scikit-learn fallback).
- [x] Episode-grouped, family-stratified cross-validation.
- [x] Exclude exact duplicates from model fitting and flow metric calculation.
- [x] Collect out-of-fold attack probabilities.
- [x] Isotonic calibration utility and ECE/reliability table.
- [x] Fit-time, inference-time, model-size, macro-F1, PR-AUC, ROC-AUC, and ECE reporting.
- [ ] Run comparison on real data using a frozen feature list and folds.
- [ ] Add confidence intervals for per-class and aggregate results.
- [ ] Compare class-weighting strategies and record the chosen approach.
- [ ] Produce model cards for selected real-data models.
- [ ] Add a fifth supervised model only if it answers a clear question and can be compared fairly.

**Done when:** real-data model selection is justified by performance, calibration, latency, and size—not accuracy alone.

## Phase 3 — Unseen attack-family evaluation
- [x] Leave-one-family-out split helper.
- [x] Supervised probability and uncertainty baselines.
- [x] Isolation Forest trained on benign data.
- [x] Benign-only Autoencoder with per-feature reconstruction errors.
- [x] Thresholds selected on benign validation data, not test data.
- [x] Episode-cluster bootstrap confidence intervals.
- [ ] Run on real data and report skipped families with insufficient episodes.
- [ ] Plot recall-at-FPR curves and per-family results.
- [ ] Compare alert budgets (for example 0.1%, 0.5%, and 1% benign FPR).
- [ ] State explicitly that this is held-out-family evaluation in a known testbed, not true zero-day validation.

**Done when:** every method uses the same holdout protocol and benign-validation alert budget, with limitations reported.

## Phase 4 — Incident aggregation and analyst workload
- [x] Group flow scores into host/time-window incidents.
- [x] Noisy-OR and top-3 mean aggregation.
- [x] Window features: flow count, unique destinations/ports, port entropy, flagged count, and attack fraction.
- [x] Alert-budget threshold, recall, false-alert rate, time-to-first-alert, and cluster bootstrap utilities.
- [ ] Audit whether source-IP grouping is partly circular due to dataset ground-truth construction.
- [ ] Compare 1-, 5-, and 15-minute windows.
- [ ] Compare noisy-OR, top-k mean, and a fixed-rule baseline.
- [ ] Implement a second-stage incident model only if there are enough independent attack episodes; train it on out-of-fold flow scores.
- [ ] Report false alerts per benign hour as the more credible incident metric for this testbed.
- [ ] Do not describe a host-window row as a verified real-world incident.

**Done when:** the aggregator is evaluated at the same alert budgets and its limitations are documented.

## Phase 5 — Explainability
- [ ] Add TreeSHAP for the selected LightGBM model.
- [ ] Aggregate explanations into analyst-readable feature groups (timing, volume, flags, ports/protocol).
- [ ] Add permutation importance as a global cross-check.
- [ ] Add Autoencoder per-feature reconstruction-error explanation.
- [ ] Evaluate explanation stability using bootstrap rank correlation.
- [ ] Evaluate faithfulness by perturbing top-ranked feature groups and measuring score changes.
- [ ] Use deterministic templates for incident narratives; no LLM-generated factual claims.

**Done when:** both supervised and anomaly paths have explanations, supported by stability/faithfulness evidence.

## Phase 6 — GRC mapping and triage priority
- [ ] Add versioned YAML mapping from dataset attack family to candidate MITRE ATT&CK technique(s).
- [ ] Store mapping rationale, confidence, source reference, and applicability caveats.
- [ ] Add NIST CSF 2.0 outcome references.
- [ ] Add ISO/IEC 27001 Annex A mapping only from a properly licensed reference source.
- [ ] Describe controls as relevant to detection/response/mitigation—not as controls "affected" by an attack.
- [ ] Calibrate probabilities before using them for ranking.
- [ ] Aggregate flows before ranking; avoid one risk row per flow.
- [ ] Name the output "triage priority" unless a validated risk methodology is implemented.
- [ ] Add mapping validation tests and ATT&CK data-version metadata.

**Done when:** each mapping is traceable to a reference and shown as analyst decision support.

## Phase 7 — Backend and application
- [ ] Extract stable application-facing service functions from nids_core.
- [ ] FastAPI schemas and typed request/response models.
- [ ] Upload validation: file size, row count, required columns, numeric coercion, and safe error messages.
- [ ] Streamlit UI: upload, summary, predictions, incidents, explanations, GRC references, and report download.
- [ ] PDF report with dataset/version, model card, evaluation caveats, and evidence.
- [ ] Do not run model training inside a normal prediction request.
- [ ] Do not deserialize uploaded model files.
- [ ] Add API tests, app smoke tests, and an end-to-end demo fixture.

**Done when:** a clean installation can start the API and UI and complete the demo workflow using a safe sample dataset.

## Phase 8 — Deployment, documentation, and submission
- [ ] Dockerfile and health endpoint.
- [ ] Deploy a CPU-friendly inference build; keep training offline.
- [ ] Add reproducible setup and deployment instructions.
- [ ] Record dependency versions and model/data hashes.
- [ ] Capture a screen recording of the working application (not a generated mockup).
- [ ] Final report: provenance, EDA insights, methods, split protocol, results, complexity, generalization, retraining, limitations, and deployment.
- [ ] Prepare slides and demo script.
- [ ] Final security review of upload handling, logs, and report contents.

**Done when:** the app is deployed and the demo video shows the real workflow with actual model outputs.

## Working rules
1. Use a short-lived feature branch for each coherent change.
2. Run targeted tests, then the full test suite before opening a PR.
3. Never commit raw datasets, private reports, credentials, model binaries, or local environment folders.
4. Every metric must state its unit (flow, episode, incident/window) and split protocol.
5. Keep synthetic-data tests clearly separated from real-dataset results.
6. Do not merge a PR based only on a successful import or notebook execution.


## Dataset adapter milestone (branch: feat/dataset-adapters-and-contracts)

Implemented in code and covered by synthetic adapter tests:
- CIC-IDS2017 and UNSW-NB15 adapter interfaces and dataset profiles.
- Dataset-specific audit/build CLI selection via --dataset.
- UNSW source binary label preservation and category conflict/unmapped flags.
- Explicit OtherAttack fallback for positive UNSW records with unknown/missing attack categories.
- Mixed numeric/categorical preprocessing with training-only one-hot fitting.

Not yet implemented or validated:
- Real local CIC/UNSW dataset provenance, schema validation, and audit results.
- Bounded-memory chunked ingestion; current CSV builder is still full-frame.
- Cross-dataset semantic feature contract and CIC↔UNSW transfer experiments.
- SVM (RBF), XGBoost, Precision metric in benchmark output.
- Final training/export/registry/reload prediction parity.
- The full master ML development notebook.
