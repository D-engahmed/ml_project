import numpy as np
import pytest

from nids_core.calibrate import IsotonicCalibrator, calibration_summary, reliability_table
from nids_core.features import Preprocessor
from nids_core.models import class_weights, make_model, preprocess_mode
from nids_core.schema import feature_columns
from nids_core.train import class_list

FAST = {"logreg": {}, "rf": {"n_estimators": 20, "warm_trees": 5}, "lgbm": {"n_estimators": 20, "warm_trees": 5},
        "mlp": {"epochs": 2, "warm_epochs": 1}}


@pytest.fixture(scope="module")
def xy(processed, cfg):
    d = processed.loc[~processed["is_duplicate"]].iloc[::3]
    feats = feature_columns(d, cfg)
    classes = class_list(d, cfg["labels"]["benign_label"])
    y = d["family"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    return d, feats, classes, y


@pytest.mark.parametrize("name", list(FAST))
def test_every_model_returns_normalised_full_width_probabilities(name, xy):
    d, feats, classes, y = xy
    X = Preprocessor(feats, preprocess_mode(name)).fit(d).transform(d)
    m = make_model(name, len(classes), 0, **FAST[name]).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(d), len(classes))
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-4)


@pytest.mark.parametrize("name", ["rf", "lgbm", "mlp"])
def test_model_trained_without_a_class_still_returns_full_width(name, xy):
    d, feats, classes, y = xy
    keep = y != y.max()
    X = Preprocessor(feats, preprocess_mode(name)).fit(d).transform(d)
    p = make_model(name, len(classes), 0, **FAST[name]).fit(X[keep], y[keep]).predict_proba(X)
    assert p.shape[1] == len(classes)
    if name != "mlp":                       # trees cannot invent a class they never saw
        assert (p[:, y.max()] == 0).all()


def test_update_flags_fallback_when_a_new_family_arrives(xy):
    d, feats, classes, y = xy
    X = Preprocessor(feats, "tree").fit(d).transform(d)
    old = y != y.max()
    m = make_model("lgbm", len(classes), 0, **FAST["lgbm"]).fit(X[old], y[old])
    m.update(X, y)
    assert m.warm_fallback is True
    m.update(X, y)
    assert m.warm_fallback is False


def test_mlp_is_deterministic_for_a_seed(xy):
    d, feats, classes, y = xy
    X = Preprocessor(feats, "linear").fit(d).transform(d)
    a = make_model("mlp", len(classes), 1, **FAST["mlp"]).fit(X, y).predict_proba(X)
    b = make_model("mlp", len(classes), 1, **FAST["mlp"]).fit(X, y).predict_proba(X)
    assert np.allclose(a, b, atol=1e-5)


def test_sklearn_mlp_fallback_works(xy):
    d, feats, classes, y = xy
    X = Preprocessor(feats, "linear").fit(d).transform(d)
    m = make_model("mlp", len(classes), 0, force_sklearn_mlp=True, epochs=5).fit(X, y)
    assert m.predict_proba(X).shape == (len(d), len(classes))


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError):
        make_model("svm", 3)


def test_class_weights_soften_but_keep_order():
    y = np.array([0] * 90 + [1] * 9 + [2])
    w = class_weights(y, 4)
    assert w[2] > w[1] > w[0] > 0 and w[3] == 0
    assert w[2] / w[0] < 90          # softened, not fully balanced


def test_isotonic_calibration_is_monotone_and_reduces_ece():
    rng = np.random.default_rng(0)
    true_p = rng.random(4000)
    y = (rng.random(4000) < true_p).astype(int)
    raw = true_p ** 3                                    # systematically under-confident
    cal = IsotonicCalibrator().fit(raw[:2000], y[:2000])
    out = cal.transform(raw[2000:])
    assert np.all(np.diff(cal.transform(np.sort(raw))) >= 0)
    s = calibration_summary(y[2000:], raw[2000:], out)
    assert s["ece_calibrated"] < s["ece_raw"]
    assert ((out >= 0) & (out <= 1)).all()


def test_reliability_table_covers_all_rows():
    p = np.linspace(0, 1, 101)
    t = reliability_table((p > 0.5).astype(int), p, n_bins=5)
    assert t["n"].sum() == 101
