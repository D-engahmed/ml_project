import numpy as np
import pandas as pd
import pytest

from nids_core.datasets import (
    CICIDS2017Adapter,
    DatasetSchemaError,
    UNSWNB15Adapter,
    get_dataset_adapter,
    supported_datasets,
)


def test_cic_adapter_normalizes_existing_cic_headers(raw_flows):
    out = CICIDS2017Adapter().normalize(raw_flows)

    assert {"src_ip", "dst_ip", "timestamp", "label", "raw_label", "dataset_id"} <= set(out.columns)
    assert out["dataset_id"].eq("cic_ids2017").all()
    assert out["label"].equals(raw_flows["Label"].astype("string").str.strip())


def test_cic_adapter_rejects_missing_required_columns(raw_flows):
    with pytest.raises(DatasetSchemaError, match="missing"):
        CICIDS2017Adapter().normalize(raw_flows.drop(columns=["Timestamp"]))


def _unsw_frame():
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "srcip": ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4", "10.0.0.5"],
        "sport": [1234, 2222, 3333, 4444, 5555],
        "dstip": ["10.0.0.10"] * 5,
        "dsport": [80, 443, 53, 22, 8080],
        "proto": ["tcp", "udp", "tcp", "icmp", "tcp"],
        "state": ["FIN", "CON", "REQ", "INT", "ACC"],
        "service": ["http", "dns", "-", "ssh", "http"],
        "dur": [0.1, 1.2, 2.3, 0.4, 0.5],
        "stime": [1421927414, 1421927415, 1421927416, 1421927417, 1421927418],
        "ltime": [1421927415, 1421927416, 1421927417, 1421927418, 1421927419],
        "attack_cat": ["-", "Generic", "DoS", "Normal", "MysteryAttack"],
        "label": [0, 1, 1, 0, 1],
    })


def test_unsw_adapter_maps_metadata_and_unix_timestamps():
    out = UNSWNB15Adapter().normalize(_unsw_frame())

    assert {"src_ip", "dst_ip", "src_port", "dst_port", "timestamp", "end_timestamp", "flow_id"} <= set(out.columns)
    assert out["timestamp"].iloc[0] == pd.Timestamp("2015-01-22 11:10:14", tz="UTC")
    assert out["label"].tolist() == ["BENIGN", "Generic", "DoS", "BENIGN", "ATTACK_UNSPECIFIED"]
    assert out["raw_label"].iloc[2] == "DoS"
    assert out["dataset_id"].eq("unsw_nb15").all()
    assert out["label_conflict"].sum() == 0


def test_unsw_binary_label_is_authoritative_for_benign_records():
    raw = _unsw_frame()
    raw.loc[0, "attack_cat"] = "Generic"  # inconsistent category on a binary-benign row

    out = UNSWNB15Adapter().normalize(raw)

    assert out.loc[0, "label"] == "BENIGN"
    assert bool(out.loc[0, "label_conflict"])


def test_unsw_adapter_rejects_non_binary_or_missing_labels():
    raw = _unsw_frame()
    raw.loc[0, "label"] = 2
    with pytest.raises(DatasetSchemaError, match="0/1"):
        UNSWNB15Adapter().normalize(raw)

    raw = _unsw_frame()
    raw.loc[0, "label"] = np.nan
    with pytest.raises(DatasetSchemaError, match="0/1"):
        UNSWNB15Adapter().normalize(raw)


def test_unsw_adapter_rejects_missing_timestamp():
    raw = _unsw_frame().drop(columns=["stime"])
    with pytest.raises(DatasetSchemaError, match="stime"):
        UNSWNB15Adapter().normalize(raw)


def test_unspecified_positive_label_is_not_silently_called_benign():
    raw = _unsw_frame()
    raw.loc[4, "attack_cat"] = "-"

    out = UNSWNB15Adapter().normalize(raw)

    assert out.loc[4, "label"] == "ATTACK_UNSPECIFIED"


def test_adapter_factory_rejects_unknown_dataset():
    assert set(supported_datasets()) == {"cic_ids2017", "unsw_nb15"}
    assert isinstance(get_dataset_adapter("cic_ids2017"), CICIDS2017Adapter)
    with pytest.raises(ValueError, match="Unknown dataset"):
        get_dataset_adapter("not-real")
