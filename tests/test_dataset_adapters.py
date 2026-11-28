import json

import numpy as np
import pandas as pd
import pytest

from nids_core.audit import audit_files
from nids_core.data import build_dataset, clean_frame, load_dataset
from nids_core.datasets import (
    CICIDS2017Adapter,
    DatasetSchemaError,
    UNSWNB15Adapter,
    get_dataset_adapter,
    load_dataset_config,
    supported_datasets,
)
from nids_core.features import Preprocessor
from nids_core.schema import add_label_columns, feature_columns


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
    assert out["timestamp"].iloc[0] == pd.Timestamp("2015-01-22 11:50:14", tz="UTC")
    assert out["label"].tolist() == ["BENIGN", "Generic", "DoS", "BENIGN", "ATTACK_UNSPECIFIED"]
    assert out["source_binary_label"].tolist() == [0, 1, 1, 0, 1]
    assert out["raw_label"].iloc[2] == "DoS"
    assert out["dataset_id"].eq("unsw_nb15").all()
    assert out["label_conflict"].sum() == 0


def test_unsw_binary_label_is_authoritative_for_benign_records():
    raw = _unsw_frame()
    raw.loc[0, "attack_cat"] = "Generic"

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


def test_dataset_profiles_do_not_mix_attack_taxonomies():
    cic = load_dataset_config("cic_ids2017")
    unsw = load_dataset_config("unsw_nb15")

    assert "DDoS" in cic["labels"]["families"]
    assert "Reconnaissance" in unsw["labels"]["families"]
    assert "DDoS" not in unsw["labels"]["families"]
    assert "OtherAttack" in unsw["labels"]["families"]
    assert unsw["features"]["categorical"] == ["proto", "state", "service"]


def test_unsw_adapter_integrates_with_clean_frame_and_parquet(tmp_path):
    raw = _unsw_frame().iloc[:4].copy()  # omit the deliberately unmapped category
    cfg = load_dataset_config("unsw_nb15")
    adapter = UNSWNB15Adapter()

    cleaned = clean_frame(raw, cfg, adapter=adapter)
    assert set(cleaned["family"]) == {"BENIGN", "Generic", "DoS"}
    assert {"proto", "state", "service"} <= set(cleaned.columns)
    assert cleaned["timestamp"].dt.tz is not None

    source = tmp_path / "unsw_sample.csv"
    raw.to_csv(source, index=False)
    built = build_dataset(
        [str(source)],
        tmp_path / "processed",
        cfg,
        adapter=adapter,
    )
    loaded = load_dataset(tmp_path / "processed")
    manifest = json.loads((tmp_path / "processed" / "manifest.json").read_text())

    assert len(loaded) == len(built)
    assert manifest["dataset_id"] == "unsw_nb15"
    assert {"proto", "state", "service"} <= set(manifest["categorical_features"])


def test_unsw_audit_reports_unmapped_labels_and_category_conflicts(tmp_path):
    raw = _unsw_frame()
    raw.loc[0, "attack_cat"] = "Generic"  # binary benign label conflicts with category
    source = tmp_path / "unsw.csv"
    raw.to_csv(source, index=False)

    cfg = load_dataset_config("unsw_nb15")
    report = audit_files([str(source)], cfg, adapter=UNSWNB15Adapter())

    assert report["dataset_id"] == "unsw_nb15"
    assert report["label_counts"]["ATTACK_UNSPECIFIED"] == 1
    assert any("Unmapped labels" in warning for warning in report["warnings"])
    assert any("conflict between the binary label" in warning for warning in report["warnings"])
    assert any("OtherAttack family" in warning for warning in report["warnings"])
    assert report["files"]["unsw.csv"]["label_conflicts"] == 1



def test_unsw_categorical_values_participate_in_duplicate_detection():
    from nids_core.data import clean_frame

    first = _unsw_frame().iloc[[1]].copy()  # Generic attack row
    second = first.copy()
    second["id"] = 99
    second["srcip"] = "10.0.0.99"
    second["stime"] = second["stime"] + 1
    second["ltime"] = second["ltime"] + 1
    second["proto"] = "udp"
    raw = pd.concat([first, second], ignore_index=True)
    raw.loc[0, "proto"] = "tcp"

    cleaned = clean_frame(raw, load_dataset_config("unsw_nb15"), adapter=UNSWNB15Adapter())

    assert not cleaned["is_duplicate"].any()



def test_unsw_categorical_features_are_fitted_and_unknown_values_are_ignored():
    raw = _unsw_frame().iloc[:4].copy()
    cfg = load_dataset_config("unsw_nb15")
    cleaned = clean_frame(raw, cfg, adapter=UNSWNB15Adapter())
    features = feature_columns(cleaned, cfg)

    assert {"proto", "state", "service"} <= set(features)

    train = cleaned.iloc[:3].copy()
    evaluation = cleaned.iloc[3:].copy()
    evaluation.loc[:, "proto"] = "unseen-protocol"
    evaluation.loc[:, "state"] = "unseen-state"
    evaluation.loc[:, "service"] = "unseen-service"

    for mode in ("tree", "linear"):
        preprocessor = Preprocessor(features, mode).fit(train)
        transformed = preprocessor.transform(evaluation)

        assert transformed.shape[1] == len(preprocessor.feature_names_out_)
        assert transformed.shape[1] > len(features)
        assert np.isfinite(transformed).all()
        assert any(name.startswith("proto_") for name in preprocessor.feature_names_out_)



def test_unsw_positive_binary_label_conflicts_with_normal_category():
    raw = _unsw_frame()
    raw.loc[1, "attack_cat"] = "Normal"

    out = UNSWNB15Adapter().normalize(raw)

    assert out.loc[1, "label"] == "ATTACK_UNSPECIFIED"
    assert bool(out.loc[1, "label_conflict"])



def test_unsw_unknown_attack_category_remains_attack_for_binary_detection():
    raw = _unsw_frame().iloc[[4]].copy()
    normalized = UNSWNB15Adapter().normalize(raw)
    labelled = add_label_columns(normalized, load_dataset_config("unsw_nb15"))

    assert labelled.iloc[0]["family"] == "OtherAttack"
    assert bool(labelled.iloc[0]["is_attack"])
    assert labelled.iloc[0]["source_binary_label"] == 1
