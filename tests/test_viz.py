import matplotlib
import numpy as np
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
    assert ((r["eta_squared"] >= 0) & (r["eta_squared"] <= 1)).all()
    assert r["eta_squared"].is_monotonic_decreasing
    assert r["eta_squared"].iloc[0] > 0.15            # the synthetic families differ strongly on a few features
    assert r.set_index("feature").loc["total_length_of_fwd_packets", "eta_squared"] > 0.1


def test_feature_ranking_constant_feature_is_zero(processed):
    d = processed.assign(const_feature=1.0)
    r = viz.rank_features_by_separation(d, ["const_feature"]).set_index("feature")
    assert r.loc["const_feature", "eta_squared"] == 0.0


def test_correlation_orders_blocks_and_reports_constant_columns(processed, feats):
    d = processed.assign(const_feature=1.0)
    fig, pairs, dropped = viz.correlation(d, feats + ["const_feature"])
    assert "const_feature" in dropped and fig.axes
    assert (pairs["r"].abs() >= 0.95).all()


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
    assert np.isfinite([lo for w in viz.PUBLISHED_SCHEDULE.values() for lo, _ in w]).all()
