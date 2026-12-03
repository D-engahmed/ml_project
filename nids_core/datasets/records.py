"""Shared handling for CSV records that contain no field values at all."""
from __future__ import annotations

import pandas as pd


def fully_empty_record_mask(frame: pd.DataFrame) -> pd.Series:
    """Return True only for records whose every field is null or whitespace.

    A row with a missing Timestamp but any other populated field is NOT empty and remains
    subject to the zero-timestamp-loss gate.
    """
    if frame.empty:
        return pd.Series(False, index=frame.index, dtype=bool)
    if frame.shape[1] == 0:
        return pd.Series(True, index=frame.index, dtype=bool)

    empty = pd.Series(True, index=frame.index, dtype=bool)
    for column in frame.columns:
        values = frame[column]
        blank_text = values.astype("string").str.strip().eq("").fillna(False)
        empty &= values.isna() | blank_text
    return empty
