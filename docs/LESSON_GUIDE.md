# SentinelX — Visual Engineering Course

A teacher-led companion to the 15 board images. This guide follows the current `main` branch of `D-engahmed/ml_project` as inspected on 28 November 2026. It deliberately distinguishes implemented code from future product work.

## How to study each board

For every board, use the same five questions:

1. **Input:** What data or state enters this step?
2. **Transformation:** What exactly does the code do?
3. **Output:** What artifact or decision leaves this step?
4. **Ownership:** Which source file is responsible?
5. **Evidence:** Which test or experiment validates the behavior?

Do not move to the next board until you can explain those five points without reading the board aloud.

## The important repository status

The core research package exists: `nids_core/` contains audit, schema, data build, split, feature, model, training, unseen-family, incident, metric, calibration, retraining and drift modules. There are synthetic-data tests, a starter EDA notebook and a passing Python 3.11 GitHub Actions workflow.

The project has **not yet completed its real-data validation**. The code and tests do not establish a result on the local five CSV files. Also not implemented yet: SHAP explanations, GRC mapping engine, FastAPI routes, Streamlit UI, PDF incident report and deployment configuration. Those appear as planned work in `TODO.md`.

## Board 00 — Whole project architecture

Think of SentinelX as four connected layers:

- **Data foundation:** raw flows are checked, normalized, labeled and stored.
- **Learning and detection:** a supervised branch classifies known attack families; a separate anomaly branch tests unfamiliar families.
- **Incident intelligence:** flow scores are calibrated (the utility exists), then grouped into source-host/time-window triage units and measured under alert budgets.
- **Analyst product:** explanations, GRC mappings and web/report delivery are planned, not yet coded.

The key distinction is flow vs incident. A flow is one row-level network conversation record. An incident here is an aggregate row for a source host within a time window. The project is intentionally trying to reduce noisy flow alerts into a smaller analyst-facing list.

**Check yourself:** Which parts currently run as Python code, and which boxes are only a design target?

## Board 01 — Repository map

Open files in this order:

1. `README.md` for the system promise and run commands.
2. `configs/default.yaml` for tunable decisions: required metadata, excluded features, attempted-label policy, family rules, episode gaps, incident window and alert budgets.
3. `nids_core/schema.py` to see how column names and labels become canonical.
4. `nids_core/data.py` to see how the cleaned dataset is assembled.
5. `nids_core/train.py` and `nids_core/models.py` for learning.
6. `nids_core/incidents.py` and `nids_core/metrics.py` for analyst-level output.
7. Matching tests under `tests/` to verify each contract.

`data/`, `reports/`, local virtual environments and generated model artefacts should remain out of Git. The EDA notebook is `notebooks/01_dataset_audit_and_eda.ipynb`.

**Check yourself:** If the project changes the attempted-label policy, which configuration and tests should you inspect?

## Board 02 — Provenance and audit

The audit is a gate, not a chart generator. `nids_core/audit.py` inspects required columns, raw label counts, attempted records, source-IP diversity, numeric coercions, non-finite values, duplicate share and constant columns. It writes a report under `reports/` when run.

Run it against the files that actually exist under `data/`. Do not infer the dataset release from filenames alone. Record provider/source, version, download date and file hashes. If the release cannot be proven to be the corrected one, describe it accurately as the release you actually have.

**Check yourself:** Why should an unmapped label stop the data build rather than silently become benign?

## Board 03 — Schema and labels

`nids_core/schema.py` canonicalizes aliases such as `Src IP` / `Source IP`, strips whitespace and converts names into snake_case. It converts text columns that are mostly numeric, parses strings ending in `- Attempted`, maps base labels to configured attack families, and creates `family` / `is_attack` columns.

The current configuration sets `attempted_policy: drop`. That means attempted records are removed from the modeling frame. The alternatives `benign` and `keep` change the target semantics and must be justified. Unknown families become `UNMAPPED`; `nids_core/data.py` rejects them.

**Check yourself:** Why is the `label` column not an input feature? What type of leakage would that create?

## Board 04 — Clean and persist

`nids_core/data.py` reads each full CSV, normalizes and cleans it, combines frames, recomputes duplicate hashes across files, sorts by timestamp, assigns episodes, writes `flows.parquet`, and writes `manifest.json`.

Duplicates are marked, not physically removed. Later model fitting and flow metrics exclude them; incident aggregation needs the original flow counts, so duplicates remain in the stored dataset.

**Important limitation:** the current builder loads each CSV into memory and concatenates the frames. It is not yet a chunked loader. Check available RAM before turning `RUN_FULL_BUILD` on in the notebook.

**Check yourself:** Why keep `is_duplicate` as a flag rather than deleting every duplicate at data-build time?

## Board 05 — Leakage-safe splitting and preprocessing

`nids_core/splits.py` assigns attack episodes by a time gap within each family; the configured gap is 30 minutes. Benign flows are assigned to fixed 60-minute blocks. `grouped_kfold()` uses `StratifiedGroupKFold` with the family as the label and episode as the group.

`nids_core/schema.py::feature_columns()` excludes metadata, labels and derived target/group fields. `configs/default.yaml` additionally excludes `src_port` and `flow_id`. IPs and timestamps are grouping metadata, never model features.

`nids_core/features.py::Preprocessor` replaces infinities with missing values, learns medians on the training rows, and for linear/MLP models applies signed `log1p` and standardization. Tree models use imputed raw values. Fit the preprocessor on the training fold only; transform validation/test with those saved statistics.

**Check yourself:** What happens if an attack episode appears in both train and test? Why is fitting a scaler on all rows leakage?

## Board 06 — Model layer

The current supervised adapters in `nids_core/models.py` are:

- Logistic Regression (`logreg`)
- Random Forest (`rf`)
- LightGBM (`lgbm`)
- MLP (`mlp`), using PyTorch if available or scikit-learn fallback

The adapters share a fixed global class space and expose `fit`, `update`, and `predict_proba`. Softened class weights reduce the effect of severe class imbalance without using full inverse-frequency weights.

Do not count the Autoencoder as a fifth supervised multi-class classifier. It is a separate anomaly method in `nids_core/unseen.py`; Isolation Forest is another anomaly method. The course requirement asks for at least five models in comparative implementation. A fifth supervised classifier (for example XGBoost or SVM) still needs to be added and evaluated on the same grouped folds if the instructor expects five classifiers in one model-selection table.

**Check yourself:** Which models are supervised classifiers, and which are anomaly scorers? Why are their outputs not automatically comparable?

## Board 07 — Model evaluation

`nids_core/train.py::cross_validate()` creates episode-grouped folds. It fits each model on the training fold, predicts the held-out fold, stores out-of-fold attack probabilities, and calculates metrics on non-duplicate rows. Duplicate rows still receive OOF scores because the incident stage may need all observed flows.

Current flow metrics include macro-F1, binary attack PR-AUC, ROC-AUC, ECE and per-class recall. Runtime fields include fit seconds, inference milliseconds per 1,000 rows, and serialized size in MB. The CLI writes `model_comparison.csv` and `model_comparison_per_fold.csv`.

**Gap to course brief:** `flow_metrics()` does not currently output Precision as a dedicated metric. Add precision with a stated averaging method before writing the final report. Do not claim every requested metric is already implemented.

**Check yourself:** Why can accuracy be misleading for an imbalanced NIDS dataset? What does macro-F1 weight equally?

## Board 08 — Unseen-family and anomaly evaluation

`nids_core/unseen.py::lofo_eval()` holds out an entire attack family. It builds a separate benign validation subset, fits the supervised classifier without the held-out family, fits Isolation Forest on benign training records, and optionally fits a benign-only Autoencoder when PyTorch is available.

Compared scores are supervised attack probability, classifier uncertainty, Isolation Forest anomaly score, and Autoencoder reconstruction error. Each method's alert threshold is chosen from its benign-validation score distribution at a specified FPR. The report includes recall at that FPR, AUROC and episode-cluster bootstrap intervals.

This is a proxy for unseen-family generalization inside one testbed, not proof of true zero-day detection. Some families may be skipped if too few independent episodes exist.

**Check yourself:** Why must the anomaly threshold be chosen on benign validation data rather than on the held-out attack test set?

## Board 09 — Flow to incident

`nids_core/incidents.py::build_windows()` floors timestamps to a window (default 5 minutes), groups by `src_ip` and window start, and calculates flow counts, mean/max scores, flagged counts, destination diversity, port entropy, noisy-OR and top-3 mean.

The current ground-truth attack-window rule requires both at least 3 attack flows and an attack fraction of at least 20%. These are experiment settings from `configs/default.yaml`, not universal security rules.

Noisy-OR assumes flow events are independent when interpreted as a probability and can saturate as flow count increases. Compare it against top-k mean and other aggregation methods. Report false alerts per benign hour; interpret attack-window recall cautiously because this testbed uses few attacker IPs.

**Check yourself:** Why can a host with a very large number of low-probability benign flows receive an inflated noisy-OR score?

## Board 10 — Calibration, retraining and drift

`nids_core/calibrate.py` contains an isotonic calibration utility and a reliability table. It should be fitted on out-of-fold or otherwise held-out predictions. It is not yet fully connected as an end-to-end serving pipeline.

`nids_core/retrain.py` implements a forward-chain study with frozen, full, warm and sliding-window strategies. Each subsequent time chunk becomes a test period. Quality and retraining seconds are recorded. Model adapters can warm-update where supported, but a newly appearing class may force a refit.

`nids_core/drift.py` calculates PSI and KS p-values per feature and summarizes by feature group. PSI currently drives the alert threshold. The `ks_alpha` argument is currently not used to generate an independent KS alert.

**Check yourself:** Is feature drift the same thing as model performance degradation? Why not?

## Board 11 — Explainability and GRC (planned)

The design goal is to explain why a flow/incident was flagged and attach traceable references:

- TreeSHAP / permutation importance for supervised model decisions.
- Per-feature reconstruction error for the Autoencoder path.
- Curated mapping from dataset family to candidate MITRE ATT&CK technique, including rationale, confidence and version.
- NIST CSF 2.0 outcome references; ISO/IEC 27001 Annex A only from a suitable licensed source.

There is no GRC engine or SHAP implementation in the current `main` tree. `shap` is an optional dependency, not proof that explainability exists. A DDoS label does not prove a unique ATT&CK technique automatically. Keep candidate mapping, evidence and analyst review separate.

**Check yourself:** Why is “candidate ATT&CK mapping” more honest than claiming a dataset label determines a technique with certainty?

## Board 12 — App and deployment (planned)

The current repository does not contain FastAPI endpoints, a Streamlit application, PDF report builder or Docker deployment. Dependency extras exist, but executable application modules do not yet exist.

Proposed implementation sequence:

1. Extract stable inference/service functions from `nids_core/`.
2. Validate uploaded CSV size, row count, required fields and types.
3. Call a versioned model artifact from an inference service; do not train inside normal prediction requests.
4. Display predictions, incidents, explanations and GRC references.
5. Generate a report that includes model/data version and limitations.
6. Deploy a CPU-friendly inference package and keep training separate.

The current project is a flow-CSV analysis prototype, not a live network sensor or PCAP parser.

**Check yourself:** Why should a user-uploaded pickle/joblib model never be loaded by the public app?

## Board 13 — Tests and CI

The test suite uses synthetic flow fixtures (`nids_core/synthetic.py`, `tests/conftest.py`) to check pipeline invariants. Passing those tests means the code paths behave on controlled fixtures; it does not prove real-data model quality.

The GitHub Actions workflow on main uses Python 3.11, installs project extras, runs `ruff check .` and `python -m pytest`. The latest main run inspected on 28 November 2026 passed both lint and tests.

**Check yourself:** What evidence is still missing even though CI is green? Answer: provenance verification, full real-data audit, real-data training/evaluation, SHAP/GRC, and the deployed application.

## Board 14 — Runbook

From the repository root in PowerShell (activate your existing virtual environment first):

```powershell
python -m pip install -e ".[dev,ml,notebook]"
python -m nids_core.audit "data/*.csv" --out reports
python -m nids_core.data build "data/*.csv" --out data/processed
python -m nids_core.train compare --data data/processed --out reports --models logreg,rf,lgbm,mlp --folds 3
python -m pytest
ruff check .
```

Do not run the full builder until you have checked memory. Run the notebook's inventory/sample cells and complete audit first. The notebook deliberately sets `RUN_FULL_BUILD = False` by default.

## Final mastery test

You understand the current system when you can answer these without notes:

1. Why is schema normalization separate from model preprocessing?
2. Why does an episode need to stay together during splitting?
3. Which exact columns are forbidden model inputs and why?
4. How is an unseen family withheld, and what does that experiment not prove?
5. How does a collection of flow scores become one host-window incident?
6. Which metrics are flow-level and which are incident-level?
7. Which features are trained/validated today, and which product modules are still planned?
8. What does green CI prove — and what does it not prove?

When these answers are solid, start implementing the next phase. Do not jump directly to the UI before the real-data audit and reproducible training run are complete.
