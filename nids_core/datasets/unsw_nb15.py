"""UNSW-NB15 adapter.

The official UNSW-NB15 exports use fields such as srcip, sport, dstip,
dsport, proto, state, dur, stime, ltime, attack_cat and binary label.
The adapter canonicalizes metadata and labels while preserving original
feature columns. It deliberately does not claim that UNSW features equal CIC
features merely because their names or meanings look similar.
"""
from __future__ import annotations

import pandas as pd

from .base import DatasetAdapter, DatasetSchemaError
from ..schema import normalize_columns


_CATEGORY_NAMES = {
    "analysis": "Analysis",
    "backdoor": "Backdoor",
    "backdoors": "Backdoor",
    "dos": "DoS",
    "exploits": "Exploits",
    "fuzzers": "Fuzzers",
    "generic": "Generic",
    "reconnaissance": "Reconnaissance",
    "shellcode": "Shellcode",
    "worms": "Worms",
}
_MISSING_CATEGORY = {"", "-", "nan", "none", "null"}


class UNSWNB15Adapter(DatasetAdapter):
    dataset_id = "unsw_nb15"
    required_columns = ("src_ip", "dst_ip", "timestamp", "label")
    categorical_features = ("proto", "state", "service")

    _ALIASES = {
        "srcip": "src_ip",
        "sport": "src_port",
        "dstip": "dst_ip",
        "dsport": "dst_port",
        "stime": "timestamp",
        "ltime": "end_timestamp",
        "id": "flow_id",
        "attack_cat": "attack_category",
    }

    def normalize(self, raw: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(raw, pd.DataFrame):
            raise TypeError("UNSW-NB15 adapter expects a pandas DataFrame.")

        out = normalize_columns(raw)
        out = out.rename(columns={k: v for k, v in self._ALIASES.items() if k in out.columns})

        if "label" not in out.columns:
            raise DatasetSchemaError("UNSW-NB15: missing binary label column.")
        binary = pd.to_numeric(out["label"], errors="coerce")
        invalid = sorted(set(binary.dropna().unique()) - {0, 1})
        if binary.isna().any() or invalid:
            raise DatasetSchemaError(
                "UNSW-NB15: label must contain only numeric 0/1 values; "
                f"invalid values={invalid}, missing={int(binary.isna().sum())}."
            )

        if "attack_category" in out.columns:
            category = out["attack_category"].astype("string").str.strip()
        else:
            category = pd.Series(pd.NA, index=out.index, dtype="string")

        category_key = category.str.lower()
        canonical_attack = category_key.map(_CATEGORY_NAMES)
        is_benign = binary.eq(0)
        category_missing = category_key.isna() | category_key.isin(_MISSING_CATEGORY)

        # Binary label is authoritative for benign-vs-attack. The category is
        # used only to refine positive records into attack families.
        normalized_label = pd.Series("ATTACK_UNSPECIFIED", index=out.index, dtype="string")
        normalized_label.loc[is_benign] = "BENIGN"
        known_attack = binary.eq(1) & ~category_missing & canonical_attack.notna()
        normalized_label.loc[known_attack] = canonical_attack.loc[known_attack]

        out["source_binary_label"] = binary.astype("int8")
        out["attack_category_unmapped"] = (binary.eq(1) & (category_missing | canonical_attack.isna())).astype(bool)
        out["raw_label"] = category.fillna("").astype("string")
        out.loc[is_benign, "raw_label"] = "BENIGN"
        out["label"] = normalized_label
        category_declares_attack = ~category_missing & category_key.ne("normal")
        category_declares_benign = category_key.eq("normal")
        out["label_conflict"] = (
            (is_benign & category_declares_attack)
            | (binary.eq(1) & category_declares_benign)
        ).astype(bool)

        if "timestamp" not in out.columns:
            raise DatasetSchemaError("UNSW-NB15: missing stime field required for temporal evaluation.")
        stime = pd.to_numeric(out["timestamp"], errors="coerce")
        out["timestamp"] = pd.to_datetime(stime, unit="s", errors="coerce", utc=True)

        if "end_timestamp" in out.columns:
            ltime = pd.to_numeric(out["end_timestamp"], errors="coerce")
            out["end_timestamp"] = pd.to_datetime(ltime, unit="s", errors="coerce", utc=True)

        out["dataset_id"] = self.dataset_id
        self.validate(out)
        return out
