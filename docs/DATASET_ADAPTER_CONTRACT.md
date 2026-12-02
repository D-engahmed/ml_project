# Dataset Adapter and Feature Contract

This document defines what the current CIC-IDS2017 and UNSW-NB15 adapters guarantee, what they preserve, and what is not yet implemented.

## 1. Why adapters exist

CIC-IDS2017 and UNSW-NB15 are not interchangeable CSV files. They use different flow-generation tools, source headers, timestamp conventions, label schemes, and feature definitions.

The adapter layer normalizes dataset metadata and label semantics. It does **not** assert that similarly named features from the two datasets are mathematically equivalent.

Dataset profiles:
- configs/datasets/cic_ids2017.yaml
- configs/datasets/unsw_nb15.yaml

The registry and profile loader live in nids_core/datasets/__init__.py.

## 2. Canonical row contract

Adapters retain source features and add common metadata where the source can support them.

| Field | Meaning | Model feature? |
|---|---|---|
| dataset_id | Source dataset identifier | No |
| flow_id | Source flow record identifier, if available | No |
| src_ip, dst_ip | Source/destination address | No |
| src_port | Source port | No |
| timestamp | Canonical timestamp | No |
| end_timestamp | End timestamp, if supplied | No |
| label | Canonical label consumed by family mapping | No |
| raw_label | Source label/category evidence | No |
| source_binary_label | Original UNSW binary target, 0 or 1 | No |
| attack_category | Original UNSW attack category, if supplied | No |
| label_conflict | Binary label and category disagree | No |
| attack_category_unmapped | Positive UNSW row has missing/unknown category | No |
| family | Canonical training family derived from label | Target |
| is_attack | Binary benign/attack indicator | Target |
| episode | Leakage-control grouping unit, added later | No |
| is_duplicate | Duplicate flag, added later | No |

IP addresses, flow IDs, timestamps, labels, and derived target/group fields must not enter model feature matrices.

## 3. CIC-IDS2017 adapter

CICIDS2017Adapter uses the existing CIC header normalizer and requires:
- src_ip
- dst_ip
- timestamp
- label

It supports common CICFlowMeter-style headers such as Src IP, Source IP, Dst IP, Destination IP, Flow ID, Timestamp, and Label after normalization.

The CIC Attempted label convention remains handled by the CIC profile's existing policy. Do not state that local files are the corrected Engelen et al. release unless source provenance and hashes verify it.

## 4. UNSW-NB15 adapter

The current UNSWNB15Adapter targets the original full raw export style with fields such as:
- srcip, sport, dstip, dsport
- proto, state, service
- dur, stime, ltime
- attack_cat, label

Canonical mapping includes:

| Source | Canonical field |
|---|---|
| srcip | src_ip |
| sport | src_port |
| dstip | dst_ip |
| dsport | dst_port |
| stime | timestamp |
| ltime | end_timestamp |
| id | flow_id |
| attack_cat | attack_category |

stime and ltime are parsed as Unix seconds and converted to UTC timestamps.

### Label policy

The original binary label is authoritative for benign-vs-attack:

- 0 → canonical label BENIGN
- 1 with known attack_cat → canonical attack family
- 1 with missing or unknown attack_cat → label ATTACK_UNSPECIFIED, mapped to family OtherAttack

The original binary value is preserved in source_binary_label. raw_label and attack_category preserve category evidence. Conflicts are flagged in label_conflict; missing/unknown positive categories are flagged in attack_category_unmapped and surfaced by the audit.

This avoids silently converting a positive binary attack record into benign traffic or dropping it because its attack category is not in our taxonomy. OtherAttack is an explicit catch-all, not a precise attack class, and must be reported as such.

The published pre-split UNSW training/testing files may omit source IP or timestamp columns. The current adapter requires those fields for temporal/episode and incident workflows; those partition files are **not yet supported** by this adapter. A separate, explicit adapter mode is needed if we choose to use those files.

## 5. Numeric and categorical feature handling

The current UNSW profile declares these nominal fields:
- proto
- state
- service

They are retained in cleaned Parquet and included in feature_columns() when present.

Preprocessor now:
- fits numeric median imputation on training rows only;
- optionally applies signed-log and standardization to numeric features for linear models;
- fits OneHotEncoder(handle_unknown="ignore") on training rows only;
- transforms unseen categorical values without failing;
- records feature_names_out_ for the expanded model matrix.

ct_ftp_cmd remains numeric, not nominal.

CIC-IDS2017 currently has no configured categorical fields in its profile.

## 6. Commands

Run from the repository root.

### CIC-IDS2017

~~~powershell
python -m nids_core.audit "data/raw/CIC-IDS2017/*.csv" --dataset cic_ids2017 --out reports/cic_ids2017
python -m nids_core.data build "data/raw/CIC-IDS2017/*.csv" --dataset cic_ids2017 --out data/processed/cic_ids2017
~~~

### UNSW-NB15

~~~powershell
python -m nids_core.audit "data/raw/UNSW-NB15/*.csv" --dataset unsw_nb15 --out reports/unsw_nb15
python -m nids_core.data build "data/raw/UNSW-NB15/*.csv" --dataset unsw_nb15 --out data/processed/unsw_nb15
~~~

For a small smoke test, add --nrows 50000. A preview is not a full dataset audit or a final experiment.

## 7. Current limitations

The adapter milestone does **not** yet provide:

1. Bounded-memory chunked ingestion. read_csvs() still concatenates complete cleaned frames in memory before Parquet output.
2. Verified real-data results for either local dataset copy. Exact release, source URLs, file hashes, and local schema checks must be recorded.
3. A semantic CIC↔UNSW common-feature map. Cross-dataset evaluation must not be implemented by matching names or concatenating raw feature matrices.
4. A complete model benchmark with six supervised algorithms. The current model registry still has four supervised classifiers; SVM (RBF) and XGBoost remain to be implemented.
5. Final model bundles or a model registry. Model export/reload verification remains a separate phase.
6. The master ML development notebook covering all experiments.

These limitations are tracked in TODO.md. Successful adapter tests on synthetic fixtures verify the contract implementation, not real-dataset correctness or model performance.
