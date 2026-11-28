"""Calibration of the binary attack probability, plus reliability tables."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .metrics import expected_calibration_error


class IsotonicCalibrator:
    """Monotone map from raw p(attack) to calibrated p(attack). Fit on rows the model never trained on."""

    def fit(self, p, y) -> IsotonicCalibrator:
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(p), np.asarray(y))
        return self

    def transform(self, p) -> np.ndarray:
        return self.iso_.predict(np.asarray(p))


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y, dtype="float64"), np.asarray(p, dtype="float64")
    b = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1]), 0, n_bins - 1)
    rows = [{"bin": i, "n": int((b == i).sum()), "mean_pred": float(p[b == i].mean()),
             "frac_attack": float(y[b == i].mean())} for i in range(n_bins) if (b == i).any()]
    return pd.DataFrame(rows)


def calibration_summary(y, p_raw, p_cal) -> dict:
    return {"ece_raw": expected_calibration_error(y, p_raw), "ece_calibrated": expected_calibration_error(y, p_cal)}
