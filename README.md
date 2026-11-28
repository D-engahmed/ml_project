# SentinelX — Explainable NIDS Triage

**A research prototype for alert-budgeted network intrusion detection and incident prioritisation.**

SentinelX evaluates network-flow classifiers and anomaly detectors, groups suspicious flows into analyst-facing incidents, and measures detection quality under an explicit alert budget. It is an auditable ML engineering system—not a claim of production-grade or zero-day protection.

> **Status:** research implementation in progress. Data audit, schema normalisation, leakage-aware splits, flow-model adapters, calibration utilities, unseen-family evaluation, incident aggregation, retraining, drift checks, and synthetic-data tests are present. Real-dataset validation, explainability, GRC mapping, API, UI, and deployment remain tracked in [TODO.md](TODO.md). No real CIC-IDS2017 performance results are claimed.

## Research question

**At a fixed false-alert budget, how well can leakage-aware flow models detect known and held-out attack families, and can their scores be converted into stable, explainable incidents without overwhelming an analyst?**

The primary operational unit is an incident/window, not an isolated flow. Flow-level metrics remain important diagnostics, but they are not the headline result.

## Scope and claims

- **Known attacks:** supervised multi-class flow classification.
- **Unseen attack families:** leave-one-family-out evaluation. This is a benchmark proxy for unfamiliar attack types, **not proof of zero-day detection**.
- **Anomaly baselines:** Isolation Forest and a benign-only Autoencoder are measured at the same benign-validation false-positive budget. Their effectiveness is not assumed.
- **Incident triage:** aggregate flow scores by source host and time window; compare aggregation methods and report false alerts per benign hour.
- **Explainability and GRC:** planned layers. ATT&CK and control mappings will be analyst-curated, versioned references—not model-generated facts.
- **Input boundary:** flow CSVs with required metadata and numeric flow features. This is not live packet capture, a PCAP parser, or a drop-in SOC sensor.

## Current architecture

~~~text
Raw flow CSV files
       |
       v
Schema normalisation + label policy
       |
       v
Data audit ----> audit.json
       |
       v
Cleaning + duplicate flags + episode assignment
       |
       v
Parquet dataset + manifest
       |
       +-------------------------------+
       |                               |
       v                               v
Episode-grouped CV             Leave-one-family-out
       |                               |
       v                               v
LR / Random Forest /          Supervised rejection /
LightGBM / MLP                 Isolation Forest / Autoencoder
       |                               |
       +---------------+---------------+
                       |
                       v
             Calibrated flow scores
                       |
                       v
          Host + time-window incidents
                       |
                       v
       Alert-budget metrics and drift study
                       |
              [planned next layers]
                       |
          Explainability -> GRC -> API -> UI
~~~

## Engineering choices

| Concern | Current approach | Reason |
|---|---|---|
| Leakage | Episode-grouped folds | Keeps flows from one labelled episode together |
| Identifiers | IPs and flow IDs excluded from features | Avoids learning dataset-specific identity shortcuts |
| Duplicate flows | Flagged; excluded from flow-model fitting/scoring metrics | Reduces near-duplicate leakage while retaining incident counts |
| Class imbalance | Softened class weights and class-aware metrics | Avoids accuracy-only conclusions and extreme weights for tiny classes |
| Calibration | Isotonic calibration on out-of-fold predictions | Thresholds must not reuse model-training rows |
| Unseen families | Leave-one-family-out with threshold selected on benign validation data | Defines an honest benchmark proxy |
| Incident score | Multiple aggregations are compared | Noisy-OR alone can saturate as flow count grows |
| Drift | PSI alert with KS as supporting evidence | Large samples can make KS flag negligible shifts |

These are engineering controls to validate against the real dataset, not evidence of production performance.

## Repository layout

~~~text
.
├── configs/
│   └── default.yaml
├── nids_core/
│   ├── audit.py          # real-data gate and audit report
│   ├── data.py           # CSV cleaning and Parquet build/load
│   ├── schema.py         # column aliases and label-family mapping
│   ├── splits.py         # episode assignment and grouped splits
│   ├── features.py       # leakage-safe features and preprocessing
│   ├── models.py         # supervised model adapters
│   ├── train.py          # grouped CV, metrics, model cards
│   ├── unseen.py         # leave-one-family-out and anomaly baselines
│   ├── incidents.py      # flow-to-incident aggregation
│   ├── calibrate.py      # probability calibration
│   ├── metrics.py        # alert-budget and calibration metrics
│   ├── retrain.py        # forward-chaining retraining study
│   └── drift.py          # PSI/KS drift report
├── notebooks/
│   └── 01_dataset_audit_and_eda.ipynb
├── tests/
├── docs/
└── data/                 # local only; intentionally git-ignored
~~~

## 1. Environment setup

Python 3.10+ is supported. From the repository root:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ml,notebook]"
~~~

If PowerShell blocks activation, use the interpreter directly:

~~~powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml,notebook]"
~~~

For notebook work, select this environment as the VS Code Jupyter kernel.

## 2. Dataset placement

Download the dataset from its authoritative provider and review its usage terms. Do not commit raw network-flow data to Git.

For the current local layout, place daily files directly under data/:

~~~text
data/
├── Monday-WorkingHours.csv
├── Tuesday-WorkingHours.csv
├── Wednesday-WorkingHours.csv
├── Thursday-WorkingHours.csv
└── Friday-WorkingHours.csv
~~~

A nested location such as data/raw/CIC-IDS2017/ also works.

**Filenames alone do not prove that files are the corrected Engelen et al. release.** Record the source, version, download date, file hashes, and known label caveats. Do not describe original-release files as corrected.

## 3. Run the data gate first

For CSV files directly under data/:

~~~powershell
python -m nids_core.audit "data/*.csv" --out reports
~~~

For a nested dataset directory:

~~~powershell
python -m nids_core.audit "data/raw/CIC-IDS2017/*.csv" --out reports
~~~

The audit reports required-column coverage, labels, attempted labels, source-IP counts, numeric coercions, NaN/infinity values, duplicates, and warnings. Inspect reports/audit.json before continuing.

A failed column gate or an unmapped label is a stop condition. Update the schema/config deliberately; do not silently drop unknown labels.

## 4. Build the processed dataset

~~~powershell
python -m nids_core.data build "data/*.csv" --out data/processed
~~~

This creates data/processed/flows.parquet and data/processed/manifest.json. The manifest records row counts, class counts, features, time range, source file sizes, duplicate count, and configuration hash. The raw CSVs remain unchanged.

## 5. Run the baseline model comparison

~~~powershell
python -m nids_core.train compare --data data/processed --out reports --models logreg,rf,lgbm,mlp --folds 3
~~~

Outputs include model_comparison.csv and model_comparison_per_fold.csv under reports/.

The supervised model set includes Logistic Regression, Random Forest, LightGBM, and MLP. Isolation Forest and the benign-only Autoencoder are evaluated in the unseen-family study. Comparisons must use the same folds, feature set, and evaluation rows.

## 6. Tests and quality checks

~~~powershell
python -m pytest
ruff check .
~~~

Tests use synthetic flows to validate invariants and code paths. **Passing synthetic tests does not establish detection performance on CIC-IDS2017 or real networks.**

## Evaluation protocol

### Flow-level diagnostics
- Macro-F1 and per-class recall
- PR-AUC and ROC-AUC for benign-vs-attack
- Expected Calibration Error (ECE)
- Fit time, inference milliseconds per 1,000 flows, and serialized model size

### Unseen-family evaluation
- Hold out one attack family from supervised training.
- Select each method's threshold using benign validation data only.
- Compare supervised attack probability, classifier uncertainty, Isolation Forest, and Autoencoder where available.
- Report recall at a specified benign false-positive rate, with episode-cluster bootstrap intervals.
- Label this result **unseen-family benchmark evaluation**, not zero-day detection.

### Incident-level evaluation
- Aggregate by source host and fixed time window.
- Compare noisy-OR, top-k mean, and other available aggregators.
- Report false alerts per benign hour and attack-window recall separately.
- Run a window-size ablation (1, 5, and 15 minutes).
- State the limitation that CIC-IDS2017 ground truth is tied to a small controlled testbed and a limited set of hosts.

### Retraining and drift

Forward-chaining experiments compare frozen, full retraining, warm update, and sliding-window retraining. Every result must include both quality and computational cost. Drift alerts are indicators for review, not automatic evidence that a model must be retrained.

## Security and data-handling rules

- Treat uploaded CSV files as untrusted input; validate size, columns, types, and row limits before processing.
- Never accept user-supplied pickle/joblib model artifacts in the web application.
- Do not expose internal IPs, raw payloads, or uploaded records in public reports by default.
- Keep datasets, sensitive reports, model artifacts, credentials, and .env files out of Git.
- Use versioned configuration and record dataset/file hashes for reproducibility.

## Roadmap

See [TODO.md](TODO.md) for phase-by-phase deliverables and acceptance criteria.

## Research and attribution

- Sharafaldin, Lashkari, and Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization* (CIC-IDS2017).
- Engelen, Rimmer, and Joosen, work on errors and corrections in CIC-IDS2017 (2021). Verify the downloaded files are actually from the corrected release before citing them as such.
- Arp et al., *Dos and Don'ts of Machine Learning in Computer Security*.
- MITRE ATT&CK and NIST CSF references will be added with versioned mappings when the GRC module is implemented.

## Disclaimer

SentinelX is an educational research prototype. It is not a certified security product, does not provide guaranteed zero-day detection, and must not be used as the sole control for production security decisions.


## Dataset adapters: CIC-IDS2017 and UNSW-NB15

SentinelX now has source-specific dataset adapters and dataset profiles. Select the dataset explicitly when auditing or building Parquet:

~~~powershell
# CIC-IDS2017
python -m nids_core.audit "data/raw/CIC-IDS2017/*.csv" --dataset cic_ids2017 --out reports/cic_ids2017
python -m nids_core.data build "data/raw/CIC-IDS2017/*.csv" --dataset cic_ids2017 --out data/processed/cic_ids2017

# UNSW-NB15 (original full raw export format with srcip/dstip/stime metadata)
python -m nids_core.audit "data/raw/UNSW-NB15/*.csv" --dataset unsw_nb15 --out reports/unsw_nb15
python -m nids_core.data build "data/raw/UNSW-NB15/*.csv" --dataset unsw_nb15 --out data/processed/unsw_nb15
~~~

UNSW's binary label is authoritative for Benign/Attack. Missing or unknown positive attack_cat values are retained as OtherAttack and flagged in the audit. Nominal proto, state, and service fields are train-fitted with OneHotEncoder(handle_unknown="ignore").

**Current limitations:** the data builder still concatenates full cleaned CSVs in memory; chunked Parquet ingestion is not implemented. The published UNSW pre-split files without source IP/timestamp metadata are not accepted by the current adapter. A semantic common-feature mapping, cross-dataset evaluation, SVM/XGBoost, final model export, and master ML notebook remain future milestones. See docs/DATASET_ADAPTER_CONTRACT.md.
