import numpy as np
import pandas as pd

from nids_core.features import Preprocessor


def test_preprocessor_survives_read_only_backing_arrays(monkeypatch):
    """pandas 3 copy-on-write returns read-only arrays from to_numpy; imputation must not write into them."""
    df = pd.DataFrame({"a": [1.0, np.inf, 3.0, np.nan], "b": [1.0, 2.0, 3.0, 4.0]})
    orig = pd.DataFrame.to_numpy

    def ro(self, *a, **k):
        arr = orig(self, *a, **k)
        arr.flags.writeable = False
        return arr

    monkeypatch.setattr(pd.DataFrame, "to_numpy", ro)
    for mode in ("tree", "linear"):
        out = Preprocessor(["a", "b"], mode).fit(df).transform(df)
        assert np.isfinite(out).all() and out.shape == (4, 2)


def test_preprocessor_does_not_mutate_input():
    df = pd.DataFrame({"a": [1.0, np.inf, 3.0]})
    Preprocessor(["a"]).fit(df).transform(df)
    assert np.isinf(df["a"].iloc[1])
