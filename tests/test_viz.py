import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from nids_core import viz  # noqa: E402
from nids_core.schema import feature_columns  # noqa: E402


@pytest.fixture(scope="module")
def feats(processed, cfg):
    return feature_columns(processed, cfg)


def test_class_balance_table_matches_counts(processed):
    fig, t = viz.class_balance(processed)
    assert t["flows"].sum() == len(processed) and t.index[0] == "BENIGN"
    assert abs(t["percent"].sum() - 100) < 0.01
    assert fig.axes


def test_episode_table_and_timeline(processed):
    fig, ep = viz.timeline(processed)
    assert (ep["end"] >= ep["start"]).all() and "BENIGN" not in set(ep["family"])
    assert ep["family"].nunique() == processed.loc[processed["family"] != "BENIGN", "family"].nunique()
    assert fig.axes


def test_hour_of_day_runs_with_and_without_schedule(processed):
    assert viz.hour_of_day(processed).axes
    assert viz.hour_of_day(processed, schedule=None).axes


def test_missing_and_duplicates(processed, feats):
    fig, miss = viz.missing_inf(processed, feats)
    assert miss["missing_percent"].is_monotonic_decreasing and fig.axes
    fig, d = viz.duplicates_by_family(processed)
    assert d["duplicates"].sum() == int(processed["is_duplicate"].sum())


def test_attacker_sources_counts_distinct_ips(processed):
    _, t = viz.attacker_sources(processed)
    assert t.loc["Botnet", "distinct_sources"] == 3 and t.loc["PortScan", "distinct_sources"] == 1
    assert (t["top_source_share"] <= 1).all()


def test_feature_ranking_finds_planted_signal(processed, feats):
    r = viz.rank_features_by_separation(processed, feats)
    for col in ("eta2_natural", "eta2_balanced"):
        assert ((r[col] >= 0) & (r[col] <= 1)).all()
    assert r["eta2_balanced"].is_monotonic_decreasing
    assert r["eta2_natural"].max() > 0.15              # the synthetic families differ strongly on a few features
    assert r.set_index("feature").loc["total_length_of_fwd_packets", "eta2_natural"] > 0.1
    assert {"min_class_n", "low_n_families", "rank_natural", "rank_balanced"} <= set(r.columns)


def test_constant_feature_is_zero_for_both_statistics(processed):
    d = processed.assign(const_feature=1.0, const_big=123456.789)
    r = viz.rank_features_by_separation(d, ["const_feature", "const_big"]).set_index("feature")
    assert (r[["eta2_natural", "eta2_balanced"]] == 0.0).all().all()


def _brute(values, groups, weights=None):
    """Reference eta-squared by definition, with optional per-row weights."""
    v, g = np.asarray(values, float), np.asarray(groups)
    w = np.ones(len(v)) if weights is None else np.asarray(weights, float)
    m = (w * v).sum() / w.sum()
    sst = (w * (v - m) ** 2).sum()
    ssb = sum(w[g == k].sum() * ((w[g == k] * v[g == k]).sum() / w[g == k].sum() - m) ** 2 for k in np.unique(g))
    return ssb / sst


def test_eta2_matches_definition_natural_and_equal_weighted():
    rng = np.random.default_rng(0)
    g = np.repeat(["A", "B", "C"], [500, 80, 7])
    v = rng.normal(loc=np.repeat([0.0, 1.0, 4.0], [500, 80, 7]), scale=np.repeat([1.0, 2.0, 0.5], [500, 80, 7]))
    m = viz._class_moments(v, g)
    nat, bal = viz.separation_stats(m)
    assert nat == pytest.approx(_brute(v, g))
    class_weight = {k: 1.0 / (g == k).sum() for k in "ABC"}                 # each class carries equal total weight
    assert bal == pytest.approx(_brute(v, g, [class_weight[k] for k in g]))


def test_eta2_bounds_hold_on_random_inputs():
    rng = np.random.default_rng(1)
    for _ in range(200):
        k = rng.integers(1, 6)
        n = rng.integers(1, 50, size=k)
        g = np.repeat(np.arange(k), n)
        v = rng.normal(size=n.sum()) * rng.choice([1e-6, 1, 1e6]) + rng.normal() * 10
        nat, bal = viz.separation_stats(viz._class_moments(v, g))
        assert 0.0 <= nat <= 1.0 and 0.0 <= bal <= 1.0


def test_single_class_and_empty_are_zero():
    v = np.array([1.0, 2.0, 3.0])
    assert viz.separation_stats(viz._class_moments(v, np.array(["A"] * 3))) == (0.0, 0.0)
    assert viz.separation_stats(viz._class_moments(np.array([np.nan]), np.array(["A"]))) == (0.0, 0.0)


def test_rare_class_is_exact_and_visible_in_balanced_statistic():
    """200,000 benign + 20 Heartbleed. A 60,000-row random sample holds 60,000 * 20 / 200,020 ~ 6.0 Heartbleed rows on
    average (P(zero) ~ 0.25%), so a 20-row class would be estimated from about six rows: noisy, though rarely absent.
    The ranking here uses every row, so its Heartbleed mean and variance come from all 20."""
    rng = np.random.default_rng(7)
    benign = rng.normal(0.0, 1.0, 200_000)
    hb = rng.normal(5.0, 1.0, 20)
    fl = pd.DataFrame({"family": ["BENIGN"] * 200_000 + ["Heartbleed"] * 20, "x": np.r_[benign, hb], "noise": rng.normal(size=200_020)})
    r = viz.rank_features_by_separation(fl, ["x", "noise"], min_n=30).set_index("feature")
    assert r.loc["x", "eta2_natural"] < 0.01                          # natural eta2 hides the feature
    assert r.loc["x", "eta2_balanced"] > 0.7                          # equal weighting exposes it
    assert r.loc["x", "min_class_n"] == 20 and r.loc["x", "low_n_families"] == "Heartbleed"
    assert r.loc["noise", "eta2_balanced"] < 0.05
    assert r.index[0] == "x"
    t = viz.family_sample_table(fl)
    assert t.loc["Heartbleed", "flows"] == 20 and bool(t.loc["Heartbleed", "low_n"]) and not t.loc["BENIGN", "low_n"]


def test_eta2_is_scale_invariant_including_tiny_scales():
    rng = np.random.default_rng(11)
    g = np.repeat(["BENIGN", "DoS", "Heartbleed"], [3000, 400, 25])
    v = rng.normal(loc=np.repeat([0.0, 0.7, 3.0], [3000, 400, 25]), scale=1.0)
    base = viz.separation_stats(viz._class_moments(v, g))
    assert 0 < base[0] < 1 and 0 < base[1] < 1
    for scale in (1e-8, 1e-3, 1e3, 1e8):
        got = viz.separation_stats(viz._class_moments(v * scale, g))
        assert got == pytest.approx(base, rel=1e-9), scale


def test_eta2_is_translation_invariant_reviewer_example():
    """Two classes of 10 values, means -1 and +1, within-class variance 1: eta2 is 0.5 for both statistics.
    Adding the same constant to every value must not change that, however large the constant."""
    base = np.array([-1.0 - 1.0, -1.0 + 1.0] * 5 + [1.0 - 1.0, 1.0 + 1.0] * 5)      # class A: mean -1, var 1; class B: mean 1, var 1
    g = np.repeat(["A", "B"], 10)
    assert viz.separation_stats(viz._class_moments(base, g)) == pytest.approx((0.5, 0.5))
    for shift in (-2e12, 1e6, 2e12, 1e15):
        got = viz.separation_stats(viz._class_moments(base + shift, g))
        assert got == pytest.approx((0.5, 0.5), rel=1e-6), shift


def test_eta2_is_translation_and_scale_invariant_on_random_data():
    rng = np.random.default_rng(5)
    g = np.repeat(["BENIGN", "DoS", "Heartbleed"], [2000, 300, 20])
    v = rng.normal(loc=np.repeat([0.0, 0.5, 2.0], [2000, 300, 20]), scale=1.0)
    base = viz.separation_stats(viz._class_moments(v, g))
    for shift, scale in [(1e9, 1.0), (-1e9, 1.0), (1e-2, 1e-8), (-5e3, 1e8)]:
        got = viz.separation_stats(viz._class_moments(v * scale + shift, g))
        assert got == pytest.approx(base, rel=1e-5), (shift, scale)
    # A shift of 2e12 leaves float64 only ~2.4e-4 of resolution, so the INPUT is quantised before our code sees it
    # (a property of the representation, not of the statistic); the result still agrees to about 1e-4 relative.
    got = viz.separation_stats(viz._class_moments(v + 2e12, g))
    assert got == pytest.approx(base, rel=1e-3)


def test_constant_feature_stays_zero_at_every_scale():
    g = np.repeat(["A", "B"], [50, 5])
    for c in (0.0, 1.0, 1e-8, 123456.789, 1e8, -3e-9, 2e12, -2e12):
        assert viz.separation_stats(viz._class_moments(np.full(55, c), g)) == (0.0, 0.0), c


def test_tiny_but_real_signal_is_not_mistaken_for_constant():
    g = np.repeat(["A", "B"], [100, 100])
    v = np.r_[np.zeros(100), np.ones(100)] * 1e-8
    assert viz.separation_stats(viz._class_moments(v, g)) == pytest.approx((1.0, 1.0))


def test_families_without_any_finite_value_are_reported_per_feature():
    fl = pd.DataFrame({"family": ["BENIGN"] * 60 + ["DoS"] * 40 + ["Heartbleed"] * 5,
                       "x": np.r_[np.arange(60.0), np.arange(40.0) + 5, np.full(5, np.nan)],
                       "y": np.r_[np.arange(60.0), np.arange(40.0) + 5, np.arange(5.0)]})
    r = viz.rank_features_by_separation(fl, ["x", "y"]).set_index("feature")
    assert r.loc["x", "no_finite_families"] == "Heartbleed" and r.loc["x", "min_class_n"] == 0
    assert r.loc["x", "n_classes_used"] == 2 and r.loc["x", "n_families"] == 3
    assert r.loc["y", "no_finite_families"] == "" and r.loc["y", "low_n_families"] == "Heartbleed" and r.loc["y", "min_class_n"] == 5


def test_family_table_lists_every_family_even_with_one_row(processed):
    t = viz.family_sample_table(processed.iloc[:1].assign(family="Heartbleed"))
    assert list(t.index) == ["Heartbleed"] and bool(t["low_n"].iloc[0])
    full = viz.family_sample_table(processed)
    assert set(full.index) == set(processed["family"].unique()) and full["flows"].sum() == len(processed)


def test_correlation_orders_blocks_and_reports_constant_columns(processed, feats):
    d = processed.assign(const_feature=1.0)
    fig, pairs, dropped = viz.correlation(d, feats + ["const_feature"])
    assert "const_feature" in dropped and fig.axes
    assert (pairs["r"].abs() >= 0.95).all()


def test_correlation_sample_keeps_every_rare_family_row():
    rng = np.random.default_rng(3)
    n_b = 20_000
    x = rng.normal(size=n_b + 25)
    fl = pd.DataFrame({"family": ["BENIGN"] * n_b + ["Heartbleed"] * 25, "a": x, "b": x * 2 + rng.normal(scale=0.01, size=len(x))})
    assert (viz._stratified(fl, per_family=1000)["family"] == "Heartbleed").sum() == 25
    _, pairs, _ = viz.correlation(fl, ["a", "b"], per_family=1000)
    assert len(pairs) == 1


def test_feature_by_family_and_pca(processed, feats):
    assert viz.feature_by_family(processed, feats[:4]).axes
    fig, ev = viz.pca_scatter(processed, feats)
    assert 0 < ev <= 1 and fig.axes


def test_findings_are_computed_from_data(processed, feats, cfg):
    lines = viz.findings(processed, feats, cfg)
    text = " ".join(lines)
    assert f"{len(processed):,}" in text
    assert "Heartbleed" in text and "Too few independent episodes" in text      # synthetic Heartbleed has 1 episode
    assert "Benign-only days" in text and "2017-07-03" in text


def test_group_map_covers_all_features(feats):
    g = viz.group_map(feats)
    assert g["features"].sum() == len(feats)


def test_palette_is_stable_and_complete():
    for fam in viz.FAMILY_ORDER:
        assert fam in viz.FAMILY_COLOR
    assert len(set(viz.FAMILY_COLOR.values())) == len(viz.FAMILY_COLOR)



def test_schedule_overlay_comes_from_the_json_and_ddos_ends_at_16_16():
    w = viz.published_windows()
    (lo, hi), = w["DDoS"]
    assert (lo, hi) == pytest.approx((15 + 56 / 60, 16 + 16 / 60))
    assert set(w) >= {"BruteForce", "DoS", "WebAttack", "Botnet", "PortScan", "Heartbleed", "Infiltration", "DDoS"}
