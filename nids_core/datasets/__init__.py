"""Dataset-specific adapters and canonical feature contracts."""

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


__all__ = [
    "CICIDS2017Adapter",
    "DatasetAdapter",
    "DatasetSchemaError",
    "UNSWNB15Adapter",
    "get_dataset_adapter",
    "supported_datasets",
]
