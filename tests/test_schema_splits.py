import numpy as np
import pandas as pd
import pytest

from nids_core.schema import (
    UNMAPPED,
    add_label_columns,
    coerce_numeric,
    label_to_family,
    normalize_columns,
    parse_label,
    snake,
)
from nids_core.splits import assign_episodes, episode_counts, grouped_kfold, leave_one_family_out


def test_column_aliases_both_naming_styles():
    assert snake(" Source IP") == "src_ip"
    assert snake("Src IP") == "src_ip"
    assert snake(" Destination Port") == "dst_port"
    assert snake("Flow Bytes/s") == "flow_bytes_s"
    df = normalize_columns(pd.DataFrame(columns=["Fwd Header Length", "Fwd Header Length.1"]))
    assert len(set(df.columns)) == 2


@pytest.mark.parametrize("raw,base,att", [
    ("DoS Hulk", "DoS Hulk", False),
    ("DoS Hulk - Attempted", "DoS Hulk", True),
    ("Web Attack - XSS - Attempted", "Web Attack - XSS", True),
    ("BENIGN", "BENIGN", False),
])
def test_parse_label(raw, base, att):
    assert parse_label(raw) == (base, att)


def test_family_mapping(cfg):
    r = cfg["labels"]["families"]
    assert label_to_family("DDoS", r) == "DDoS"          # must not fall into DoS
    assert label_to_family("DoS Slowloris", r) == "DoS"
    assert label_to_family("Web Attack - SQL", r) == "WebAttack"
    assert label_to_family("SSH-Patator", r) == "BruteForce"
    assert label_to_family("Infiltration - Portscan", r) == "Infiltration"
    assert label_to_family("Something New", r) == UNMAPPED


def test_attempted_policies(raw_flows, cfg):
    raw = raw_flows.copy()
    raw.loc[raw.index[:10], "Label"] = "DoS Hulk - Attempted"
    base = normalize_columns(raw)
    n = len(base)
    dropped = add_label_columns(base, cfg)
    assert len(dropped) == n - 10
    as_benign = add_label_columns(base, {**cfg, "labels": {**cfg["labels"], "attempted_policy": "benign"}})
    assert len(as_benign) == n and not as_benign["is_attack"].iloc[:10].any()
    kept = add_label_columns(base, {**cfg, "labels": {**cfg["labels"], "attempted_policy": "keep"}})
    assert kept["is_attack"].iloc[:10].all()


def test_coerce_numeric_handles_infinity_strings(cfg):
    df = pd.DataFrame({"flow_bytes_s": ["1.5", "Infinity", "3", "2"], "label": list("abcd")})
    out, converted = coerce_numeric(df, cfg)
    assert converted == ["flow_bytes_s"] and np.isinf(out["flow_bytes_s"].iloc[1])


def test_episodes_split_attacks_by_gap(flows):
    counts = episode_counts(flows["family"], flows["episode"])
    assert counts["DoS"] == 2 and counts["PortScan"] == 3 and counts["BruteForce"] == 2
    assert counts["BENIGN"] >= 3


def test_grouped_kfold_never_splits_an_episode(flows):
    for tr, te in grouped_kfold(flows["family"], flows["episode"], n_splits=2, seed=1):
        assert not set(flows["episode"].iloc[tr]) & set(flows["episode"].iloc[te])


def test_leave_one_family_out(flows):
    tr, te = leave_one_family_out(flows["family"], flows["episode"], holdout="PortScan", seed=3)
    assert "PortScan" not in set(flows["family"].iloc[tr])
    assert (flows["family"].iloc[te] == "PortScan").sum() == (flows["family"] == "PortScan").sum()
    benign_test_eps = set(flows["episode"].iloc[te][flows["family"].iloc[te] == "BENIGN"])
    benign_train_eps = set(flows["episode"].iloc[tr][flows["family"].iloc[tr] == "BENIGN"])
    assert benign_test_eps and not benign_test_eps & benign_train_eps
    with pytest.raises(ValueError):
        leave_one_family_out(flows["family"], flows["episode"], holdout="BENIGN")


def test_assign_episodes_rejects_missing_timestamps():
    with pytest.raises(ValueError):
        assign_episodes(["DoS", "DoS"], [pd.Timestamp("2017-01-01"), pd.NaT])
