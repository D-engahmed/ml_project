import json

import numpy as np
import pytest

from nids_core.features import Preprocessor
from nids_core.schema import feature_columns
from nids_core.train import attack_prob, class_list, cross_validate, fit_model, flow_metrics, save_model_card
from nids_core.unseen import AutoEncoder, lofo_eval

PARAMS = {"lgbm": {"n_estimators": 25}, "logreg": {"max_iter": 150}}


@pytest.fixture(scope="module")
def setup(processed, cfg):
    return processed, feature_columns(processed, cfg), class_list(processed, cfg["labels"]["benign_label"])


@pytest.fixture(scope="module")
def cv(setup, cfg):
    df, feats, classes = setup
    return cross_validate(df, feats, classes, ["logreg", "lgbm"], cfg, n_splits=3, params=PARAMS)


def test_class_list_puts_benign_first_and_is_sorted(setup):
    _, _, classes = setup
    assert classes[0] == "BENIGN" and classes[1:] == sorted(classes[1:])


def test_cross_validate_scores_every_row_out_of_fold(setup, cv):
    df, _, _ = setup
    summary, per_fold, oof = cv
    for name, s in oof.items():
        assert len(s) == len(df) and not np.isnan(s).any(), name
        assert ((s >= 0) & (s <= 1)).all()
    assert set(summary.index) == {"logreg", "lgbm"}
    assert len(per_fold) == 6
    assert {"fit_s", "ms_per_1000", "size_mb", "macro_f1", "ece"} <= set(per_fold.columns)


def test_cross_validate_beats_chance_on_separable_synthetic_data(cv):
    summary, _, _ = cv
    assert summary.loc["lgbm", "roc_auc"] > 0.9


def test_cross_validate_folds_never_share_an_episode(setup, cfg):
    from nids_core.splits import grouped_kfold
    df, _, _ = setup
    for tr, te in grouped_kfold(df["family"], df["episode"], 3, cfg["seed"]):
        assert not set(df["episode"].iloc[tr]) & set(df["episode"].iloc[te])


def test_duplicates_are_excluded_from_training(setup, cfg):
    df, feats, classes = setup
    assert df["is_duplicate"].any()
    seen = {}

    class Spy:
        def fit(self, X, y, sample_weight=None):
            seen["n"] = len(X)
            return self

    import nids_core.train as tr
    orig = tr.make_model
    tr.make_model = lambda *a, **k: Spy()
    try:
        fit_model("lgbm", df, feats, classes, cfg)
    finally:
        tr.make_model = orig
    assert seen["n"] == int((~df["is_duplicate"]).sum())


def test_flow_metrics_perfect_and_attack_prob(setup):
    classes = ["BENIGN", "A", "B"]
    y = np.array([0, 0, 1, 2])
    proba = np.eye(3)[y]
    m = flow_metrics(y, proba, classes, "BENIGN")
    assert m["macro_f1"] == 1.0 and m["roc_auc"] == 1.0 and m["recall_A"] == 1.0
    assert np.allclose(attack_prob(proba, classes, "BENIGN"), [0, 0, 1, 1])


def test_model_card_round_trips(tmp_path, cfg):
    p = tmp_path / "model_card.json"
    save_model_card(p, "lgbm", ["a"], ["BENIGN", "X"], {"macro_f1": np.float64(0.5)}, ("2017-07-03", "2017-07-07"), cfg, "synthetic")
    card = json.loads(p.read_text())
    assert card["model"] == "lgbm" and card["metrics"]["macro_f1"] == 0.5 and card["classes"] == ["BENIGN", "X"]


def test_lofo_skips_families_with_a_single_episode(setup, cfg):
    df, feats, classes = setup
    out = lofo_eval(df, feats, classes, cfg, holdouts=["Heartbleed"], use_ae=False, n_boot=20, params=PARAMS["lgbm"])
    assert out.loc[0, "method"] == "all" and "episode" in out.loc[0, "skipped"]


def test_lofo_scores_unseen_family_with_ci_and_fpr_control(setup, cfg):
    df, feats, classes = setup
    out = lofo_eval(df, feats, classes, cfg, holdouts=["PortScan"], use_ae=True, n_boot=50, fpr=0.05, params=PARAMS["lgbm"])
    assert set(out["method"]) >= {"p_attack", "iforest", "uncertainty"}
    assert (out["ci_low"] <= out["recall_at_fpr"]).all() and (out["recall_at_fpr"] <= out["ci_high"]).all()
    assert (out["n_episodes"] == 2).all() and (out["fpr"] == 0.05).all()


def test_autoencoder_scores_outliers_higher(setup, cfg):
    df, feats, _ = setup
    ben = df.loc[(df["family"] == "BENIGN") & ~df["is_duplicate"]]
    pre = Preprocessor(feats, "linear").fit(ben)
    X = pre.transform(ben)
    ae = AutoEncoder(seed=0, epochs=3).fit(X)
    assert ae.score(X + 8.0).mean() > 3 * ae.score(X).mean()
    assert ae.per_feature_error(X).shape == X.shape
