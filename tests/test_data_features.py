import json

import numpy as np
import pandas as pd
import pytest

from nids_core.data import build_dataset, clean_frame, load_dataset, main, read_csvs
from nids_core.features import Preprocessor, feature_groups
from nids_core.schema import feature_columns
from nids_core.synthetic import make_synthetic_flows


@pytest.fixture(scope="module")
def raw():
    return make_synthetic_flows(seed=1, benign_per_day=400)


def test_synthetic_has_expected_structure(raw):
    assert raw["Timestamp"].is_monotonic_increasing
    assert np.isinf(raw["Flow Bytes/s"]).any()                    # CICFlowMeter-style infinities
    day0 = raw[raw["Timestamp"] < raw["Timestamp"].min().normalize() + pd.Timedelta(days=1)]
    assert set(day0["Label"]) == {"BENIGN"}
    assert raw["Label"].nunique() >= 12


def test_clean_frame_labels_features_and_duplicates(raw, cfg):
    df = clean_frame(raw, cfg)
    assert {"family", "is_attack", "is_duplicate", "src_ip", "timestamp"} <= set(df.columns)
    feats = feature_columns(df, cfg)
    assert "flow_bytes_s" in feats and "src_port" not in feats and "src_ip" not in feats
    for leaky in ("is_duplicate", "is_attack", "episode", "family", "attempted"):
        assert leaky not in feats
    assert not np.isinf(df[feats].to_numpy()).any()
    assert df["is_duplicate"].any() and not df["is_duplicate"].all()
    assert set(df["family"]) >= {"BENIGN", "DoS", "PortScan", "Botnet", "Heartbleed"}


def test_both_naming_styles_give_identical_frames(cfg):
    a = clean_frame(make_synthetic_flows(seed=2, benign_per_day=200), cfg)
    b = clean_frame(make_synthetic_flows(seed=2, benign_per_day=200, naming="original"), cfg)
    pd.testing.assert_frame_equal(a[["family", "src_ip", "timestamp"]], b[["family", "src_ip", "timestamp"]])


def test_unmapped_label_is_an_error(raw, cfg):
    bad = raw.copy()
    bad.loc[bad.index[:5], "Label"] = "Zero Day Mystery"
    with pytest.raises(ValueError, match="Zero Day Mystery"):
        clean_frame(bad, cfg)


def test_build_and_load_roundtrip(tmp_path, raw, cfg):
    half = len(raw) // 2
    paths = []
    for i, part in enumerate([raw.iloc[:half], raw.iloc[half:]]):
        p = tmp_path / f"part{i}.csv"
        part.to_csv(p, index=False)
        paths.append(str(p))
    df = build_dataset(paths, tmp_path / "out", cfg)
    back = load_dataset(tmp_path / "out")
    assert len(back) == len(df) and "episode" in back.columns
    man = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert man["rows"] == len(df) and "src_ip" not in man["features"]
    # the shipped CIC profile declares the ORIGINAL release's slash dates and 12-hour clock; this synthetic data is ISO/24-hour
    assert main(["build", str(tmp_path / "part*.csv"), "--out", str(tmp_path / "cli"), "--config", "configs/default.yaml"]) == 0
    assert (tmp_path / "out" / "ingest_report.json").exists() and man["row_loss"]["rejected_by_category"] == {}


def test_cross_file_duplicates_are_flagged(tmp_path, raw, cfg):
    p = tmp_path / "a.csv"
    raw.iloc[:300].to_csv(p, index=False)
    q = tmp_path / "b.csv"
    raw.iloc[:300].to_csv(q, index=False)                         # same rows in a second file
    df = read_csvs([str(p), str(q)], cfg)
    assert df["is_duplicate"].sum() >= 300


def test_feature_groups_cover_all_features(raw, cfg):
    feats = feature_columns(clean_frame(raw, cfg), cfg)
    groups = feature_groups(feats)
    assert sorted(sum(groups.values(), [])) == sorted(feats)
    assert "syn_flag_count" in groups["flags"] and "flow_iat_mean" in groups["timing"]
    assert "init_win_bytes_forward" in groups["window"]


def test_preprocessor_fits_on_train_only_and_handles_nan(raw, cfg):
    df = clean_frame(raw, cfg)
    feats = feature_columns(df, cfg)
    train, test = df.iloc[: len(df) // 2], df.iloc[len(df) // 2:]
    for mode in ("tree", "linear"):
        pre = Preprocessor(feats, mode).fit(train)
        x = pre.transform(test)
        assert x.shape == (len(test), len(feats)) and np.isfinite(x).all() and x.dtype == np.float32
    lin = Preprocessor(feats, "linear").fit(train).transform(train)
    assert abs(lin.mean()) < 0.5 and 0.5 < lin.std() < 1.5
    with pytest.raises(ValueError):
        Preprocessor(feats, "bogus")
