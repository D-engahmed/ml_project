"""Shared contracts for source-specific network-flow datasets.

Dataset adapters convert source-specific column and label conventions into a
canonical SentinelX frame. They do not perform model fitting or silently invent
cross-dataset feature equivalence.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import pandas as pd


class DatasetSchemaError(ValueError):
    """Raised when an input file cannot satisfy its dataset adapter contract."""


class DatasetAdapter(ABC):
    """Canonical adapter interface used by the ML data pipeline."""

    dataset_id: str
    required_columns: Sequence[str]
    categorical_features: Sequence[str]

    @abstractmethod
    def normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Return a canonical SentinelX frame while preserving source features."""

    def validate(self, frame: pd.DataFrame) -> None:
        missing = [column for column in self.required_columns if column not in frame.columns]
        if missing:
            raise DatasetSchemaError(
                f"{self.dataset_id}: required canonical columns missing: {missing}"
            )

    @staticmethod
    def _preserve_raw_label(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        if "label" in out.columns and "raw_label" not in out.columns:
            out["raw_label"] = out["label"].astype("string")
        return out
