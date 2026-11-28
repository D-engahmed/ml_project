import numpy as np
import pandas as pd
import pytest

from nids_core.drift import drift_report, psi
from nids_core.retrain import forward_chain, time_chunks
from nids_core.schema import feature_columns
from nids_core.train import class_list


def test_time_chunks_are_ordered_disjoint_and_complete(processed):
    chunks = time_chunks(processed, 5)
    allidx = np.concatenate(chunks)
    assert sorted(allidx.tolist()) == list(range(len(processed)))
    ts = processed["timestamp"].to_numpy()
    for a, b in zip(chunks, chunks[1:]):
        assert ts[a].max() <= ts[b].min()


@pytest.fixture(scope="module")
def chain(processed, cfg):
    feats = feature_columns(processed, cfg)
    classes = class_list(processed, cfg["labels"]["benign_label"])
    return forward_chain(processed, feats, classes, cfg, "lgbm", n_chunks=5, initial_chunks=2,
                         params={"n_estimators": 25, "warm_trees": 8})


def test_forward_chain_reports_every_strategy_each_step(chain):
    assert set(chain["strategy"]) == {"frozen", "full", "warm", "window"}
    assert sorted(chain["step"].unique()) == [2, 3, 4]
    assert len(chain) == 12
    assert (chain.loc[chain["strategy"] == "frozen", "train_s"] == 0).all()


def test_full_retrain_recovers_once_new_families_have_been_seen(chain):
    last = chain[chain["step"] == 4].set_index("strategy")
    assert last.loc["full", "macro_f1"] > last.loc["frozen", "macro_f1"] + 0.3


def test_warm_start_falls_back_when_a_new_family_appears(chain):
    warm = chain[chain["strategy"] == "warm"]
    assert warm["warm_fallback"].any()
    assert not chain.loc[chain["strategy"] != "warm", "warm_fallback"].any()


def test_forward_chain_rejects_unknown_strategy(processed, cfg):
    feats = feature_columns(processed, cfg)
    classes = class_list(processed, cfg["labels"]["benign_label"])
    with pytest.raises(ValueError):
        forward_chain(processed, feats, classes, cfg, "logreg", n_chunks=4, strategies=("magic",))


def test_psi_is_zero_for_identical_and_large_for_shifted():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-6
    assert psi(x, x + 3) > 1.0
    assert np.isnan(psi([], x))
    assert psi(np.ones(100), x) == 0.0          # constant reference: no usable bins


def test_psi_ignores_non_finite_values():
    x = np.random.default_rng(1).normal(size=2000)
    y = np.concatenate([x, [np.inf, np.nan, -np.inf]])
    assert psi(x, y) < 0.01


def test_drift_report_quiet_on_same_distribution_loud_on_attack_traffic(processed, cfg):
    feats = feature_columns(processed, cfg)
    ben = processed[processed["family"] == "BENIGN"].sort_values("timestamp")
    quiet = drift_report(ben.iloc[::2], ben.iloc[1::2], feats)
    assert not quiet["alert"]
    loud = drift_report(ben, processed[processed["family"] == "PortScan"], feats)
    assert loud["alert"] and loud["drifted_features"]
    assert set(loud["max_psi_by_group"]) <= {"flags", "window", "ports_protocol", "timing", "volume"}
    assert loud["table"]["psi"].is_monotonic_decreasing
    assert isinstance(loud["table"], pd.DataFrame)
