"""Dataset-specific adapters and canonical feature contracts."""

from pathlib import Path

import yaml

from ..schema import load_config
from .base import DatasetAdapter, DatasetSchemaError
from .cic_ids2017 import CICIDS2017Adapter
from .unsw_nb15 import UNSWNB15Adapter

_ADAPTERS = {
    CICIDS2017Adapter.dataset_id: CICIDS2017Adapter,
    UNSWNB15Adapter.dataset_id: UNSWNB15Adapter,
}


def get_dataset_adapter(dataset_id: str) -> DatasetAdapter:
    """Create a new adapter instance for a supported dataset identifier."""
    try:
        adapter_type = _ADAPTERS[dataset_id]
    except KeyError as exc:
        supported = ", ".join(sorted(_ADAPTERS))
        raise ValueError(f"Unknown dataset {dataset_id!r}. Supported: {supported}") from exc
    return adapter_type()


def supported_datasets() -> tuple[str, ...]:
    return tuple(sorted(_ADAPTERS))


def _merge_profile(base: dict, profile: dict) -> dict:
    """Merge a dataset profile over defaults; lists and label-family maps replace."""
    out = dict(base)
    for key, value in profile.items():
        if key == "families":
            out[key] = value
        elif isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge_profile(out[key], value)
        else:
            out[key] = value
    return out


def load_dataset_config(dataset_id: str) -> dict:
    """Load shared defaults with the selected dataset-specific profile applied."""
    if dataset_id not in _ADAPTERS:
        get_dataset_adapter(dataset_id)  # raises a descriptive error
    root = Path(__file__).resolve().parents[2]
    profile_path = root / "configs" / "datasets" / f"{dataset_id}.yaml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Dataset profile not found: {profile_path}")
    with profile_path.open(encoding="utf-8") as stream:
        profile = yaml.safe_load(stream) or {}
    merged = _merge_profile(load_config(), profile)
    merged["dataset"] = profile.get("dataset", {"id": dataset_id, "adapter": dataset_id})
    return merged


__all__ = [
    "CICIDS2017Adapter",
    "DatasetAdapter",
    "DatasetSchemaError",
    "UNSWNB15Adapter",
    "get_dataset_adapter",
    "load_dataset_config",
    "supported_datasets",
]
