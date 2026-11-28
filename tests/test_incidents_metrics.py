import numpy as np

from nids_core.incidents import build_windows, noisy_or
from nids_core.metrics import (
    alerts_per_hour,
    budget_threshold,
    cluster_bootstrap_ci,
    expected_calibration_error,
    recall_at_threshold,
    time_to_first_alert,
)


def _scored(flows, seed=0):
    rng = np.random.default_rng(seed)
    d = flows.copy()
    d["score"] = np.where(d["is_attack"], rng.beta(8, 2, len(d)), rng.beta(1, 30, len(d)))
    return d


def test_noisy_or_saturates_with_flow_count_and_floor_limits_it():
    many_tiny = np.full(2000, 0.002)
    assert noisy_or(many_tiny) > 0.95            # the weakness, shown on purpose
    assert noisy_or(many_tiny, floor=0.05) == 0.0
    assert abs(noisy_or([0.5, 0.5]) - 0.75) < 1e-9


def test_windows_aggregate_and_label(flows):
    w = build_windows(_scored(flows), "score", window="5min", threshold=0.5)
    assert w["n_flows"].sum() == len(flows)
    attack = w[w["is_attack_window"]]
    assert len(attack) > 0 and set(attack["family"]) == {"DoS", "PortScan", "BruteForce"}
    assert (attack["frac_flagged"] > 0.5).mean() > 0.9
    # a scan hits many ports, benign traffic hits a handful
    scan = w[w["family"] == "PortScan"]
    benign = w[~w["is_attack_window"]]
    assert scan["unique_dst_ports"].median() > 10 * benign["unique_dst_ports"].median()
    assert scan["port_entropy"].median() > benign["port_entropy"].median()
    assert (w["top3_mean"] <= w["max_score"] + 1e-12).all()


def test_incident_layer_cuts_alert_volume(flows):
    d = _scored(flows)
    w = build_windows(d, "score", window="5min", threshold=0.5)
    flow_alerts = int((d["score"] >= 0.5).sum())
    window_alerts = int((w["top3_mean"] > 0.5).sum())
    assert window_alerts < flow_alerts / 5


def test_budget_threshold_respects_budget():
    rng = np.random.default_rng(0)
    benign = rng.random(10_000)
    for per_hour in (1, 5, 20):
        thr = budget_threshold(benign, benign_hours=100, alerts_per_hour=per_hour)
        assert alerts_per_hour(benign, thr, 100) <= per_hour + 1e-9
    assert budget_threshold(benign, 1e6, 1) == -np.inf


def test_recall_and_time_to_first_alert(flows):
    w = build_windows(_scored(flows), "score", window="1min", threshold=0.5)
    thr = 0.5
    assert recall_at_threshold(w.loc[w["is_attack_window"], "top3_mean"], thr) > 0.9
    ttfa = time_to_first_alert(w.dropna(subset=["episode"]), "top3_mean", thr)
    assert ttfa.notna().all() and (ttfa >= 0).all()


def test_ece_detects_overconfidence():
    rng = np.random.default_rng(0)
    p = rng.random(20_000)
    calibrated = (rng.random(20_000) < p).astype(int)
    over = (rng.random(20_000) < 0.5 * p).astype(int)      # claims p, delivers p/2
    assert expected_calibration_error(calibrated, p) < 0.02
    assert expected_calibration_error(over, p) > 0.15


def test_cluster_bootstrap_is_wider_than_naive_when_clusters_correlate():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 50)
    values = np.repeat(rng.normal(0, 1, 20), 50) + rng.normal(0, 0.05, 1000)
    est, lo, hi = cluster_bootstrap_ci(values, groups=groups, n_boot=400, seed=1)
    _, nlo, nhi = cluster_bootstrap_ci(values, groups=None, n_boot=400, seed=1)
    assert lo < est < hi and (hi - lo) > 3 * (nhi - nlo)
