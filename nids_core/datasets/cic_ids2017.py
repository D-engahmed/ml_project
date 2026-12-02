"""CIC-IDS2017 adapter.

Supports the original CICFlowMeter-style headers and the corrected-release
header variants already handled by the existing schema normalizer.
"""
from __future__ import annotations

import pandas as pd

from ..schema import normalize_columns
from .base import DatasetAdapter, DatasetSchemaError


class CICIDS2017Adapter(DatasetAdapter):
    dataset_id = "cic_ids2017"
    required_columns = ("src_ip", "dst_ip", "timestamp", "label")
    categorical_features = ()

    def normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(raw, pd.DataFrame):
            raise TypeError("CIC-IDS2017 adapter expects a pandas DataFrame.")

        out = normalize_columns(raw)
        if "label" not in out.columns:
            # The generic normalizer maps the standard CIC "Label" header.
            raise DatasetSchemaError("CIC-IDS2017: missing Label column.")

        out = self._preserve_raw_label(out)
        out["label"] = out["label"].astype("string").str.strip()
        out["dataset_id"] = self.dataset_id
        self.validate(out)
        return out
