# Dataset Setup and First Run

This guide is for a local VS Code + Jupyter workflow on Windows. It assumes the repository is checked out locally and the dataset files have already been downloaded.

## 1. Keep raw data outside Git

The repository ignores the entire data/ directory. Place daily CSV files in either layout:

~~~text
data/
├── Monday-WorkingHours.csv
├── Tuesday-WorkingHours.csv
├── Wednesday-WorkingHours.csv
├── Thursday-WorkingHours.csv
└── Friday-WorkingHours.csv
~~~

or:

~~~text
data/
└── raw/
    └── CIC-IDS2017/
        ├── Monday-WorkingHours.csv
        ├── Tuesday-WorkingHours.csv
        ├── Wednesday-WorkingHours.csv
        ├── Thursday-WorkingHours.csv
        └── Friday-WorkingHours.csv
~~~

Do not assume a folder name or filename proves the corrected dataset release. Record the source URL and release. If files are from the original UNB release, state the known label/flow-construction limitations in the report.

## 2. Create the environment

From the repository root in PowerShell:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ml,notebook]"
python -m ipykernel install --user --name sentinelx --display-name "Python (SentinelX)"
~~~

In VS Code, open the notebook and select the Python (SentinelX) kernel.

## 3. Run the audit before the full load

For CSVs directly under data/:

~~~powershell
python -m nids_core.audit "data/*.csv" --out reports
~~~

For nested CSVs:

~~~powershell
python -m nids_core.audit "data/raw/CIC-IDS2017/*.csv" --out reports
~~~

The complete audit reads each file. On a low-memory computer, begin with a preview:

~~~powershell
python -m nids_core.audit "data/*.csv" --nrows 50000 --out reports/preview
~~~

A preview is not a final audit. Run without --nrows before reporting results.

## 4. Build Parquet

~~~powershell
python -m nids_core.data build "data/*.csv" --out data/processed
~~~

Use the matching glob for the actual location. The current builder reads all matched files into memory; if RAM is constrained, do not start a full build until the audit and available-memory check are complete.

## 5. Load processed data in Python

~~~python
from pathlib import Path
import pandas as pd

processed_dir = Path("data/processed")
flows = pd.read_parquet(processed_dir / "flows.parquet")

print(flows.shape)
print(flows["family"].value_counts())
~~~

## 6. What to send for a data review

Share only sanitized outputs:
- Dataset release/source and filenames.
- reports/audit.json after removing or masking IP addresses.
- data/processed/manifest.json.
- Class counts, duplicate percentages, and warnings.

Do not share raw traffic files or private network identifiers in a public issue or pull request.
