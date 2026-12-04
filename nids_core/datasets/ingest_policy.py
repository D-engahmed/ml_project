"""Row-loss policy and capture-window check for ingestion. Loss is counted, bounded and justified, never silent.

Default: ZERO rows may be rejected for a blank, invalid or rule-violating timestamp. Only two categories can be waived,
and only by an explicit, documented profile entry:

    ingestion:
      allowed_row_loss:
        empty_record:                # every field of the row is empty: the row carries no information
          max_rows: 288602           # and/or max_fraction (0..1); both given means both must hold
          rationale: "why this is acceptable, and where the numbers come from"

Categories (a rejected row has exactly one):
    empty_record      timestamp blank AND every other field empty            (waivable)
    blank_timestamp   timestamp blank but the row carries data              (waivable)
    invalid_timestamp not a valid timestamp (format, time, calendar)        (NEVER waivable)
    rule_violation    valid text, but the declared rule rejects it           (NEVER waivable)
Invalid and rule-violating rows signal a wrong format or a wrong rule: waiving them would hide exactly the error the
checks exist to find.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .timestamp_apply import BLANK, HOUR_12H, NOT_IN_ORDER

EMPTY_RECORD, BLANK_TIMESTAMP, INVALID_TIMESTAMP, RULE_VIOLATION = "empty_record", "blank_timestamp", "invalid_timestamp", "rule_violation"
CATEGORIES = (EMPTY_RECORD, BLANK_TIMESTAMP, INVALID_TIMESTAMP, RULE_VIOLATION)
WAIVABLE = (EMPTY_RECORD, BLANK_TIMESTAMP)
ALLOWANCE_KEYS = {"max_rows", "max_fraction", "rationale"}


class RowLossError(ValueError):
    """Rows were rejected beyond what the profile allows (default: none)."""


class CaptureWindowError(ValueError):
    """Parsed timestamps fall outside the documented capture window: the declared rule is wrong or the data is."""


class IngestPolicyError(ValueError):
    """The ingestion section of a profile is malformed."""


@dataclass(frozen=True)
class Allowance:
    max_rows: int | None
    max_fraction: float | None
    rationale: str

    def permits(self, n: int, total: int) -> bool:
        if self.max_rows is not None and n > self.max_rows:
            return False
        return not (self.max_fraction is not None and n > self.max_fraction * max(total, 1))


def parse_allowed_row_loss(raw: object) -> dict[str, Allowance]:
    """Strict. Unknown or unwaivable categories, missing rationale and negative or boolean bounds are errors."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise IngestPolicyError("ingestion.allowed_row_loss must be a mapping of category to allowance")
    out: dict[str, Allowance] = {}
    for cat, entry in raw.items():
        if cat in (INVALID_TIMESTAMP, RULE_VIOLATION):
            raise IngestPolicyError(f"{cat} rows can never be waived: they signal a wrong format or a wrong rule")
        if cat not in WAIVABLE:
            raise IngestPolicyError(f"unknown row-loss category {cat!r}; waivable: {WAIVABLE}")
        if not isinstance(entry, dict) or set(entry) - ALLOWANCE_KEYS:
            raise IngestPolicyError(f"{cat}: expected a mapping with keys {sorted(ALLOWANCE_KEYS)}")
        rationale = entry.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise IngestPolicyError(f"{cat}: a non-empty rationale is required for any row-loss exception")
        rows, frac = entry.get("max_rows"), entry.get("max_fraction")
        if rows is None and frac is None:
            raise IngestPolicyError(f"{cat}: give max_rows and/or max_fraction")
        if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows < 0):
            raise IngestPolicyError(f"{cat}: max_rows must be a non-negative integer")
        if frac is not None and (isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0 <= frac <= 1):
            raise IngestPolicyError(f"{cat}: max_fraction must be a number from 0 to 1")
        out[cat] = Allowance(rows, None if frac is None else float(frac), rationale.strip())
    return out


def policy_from_profile(cfg: dict) -> dict[str, Allowance]:
    return parse_allowed_row_loss((cfg.get("ingestion") or {}).get("allowed_row_loss"))


def category_of(reason: str, other_fields_empty: bool) -> str:
    if reason == BLANK:
        return EMPTY_RECORD if other_fields_empty else BLANK_TIMESTAMP
    return RULE_VIOLATION if reason in (NOT_IN_ORDER, HOUR_12H) else INVALID_TIMESTAMP


def empty_row_mask(raw: pd.DataFrame, rows: np.ndarray | None = None) -> np.ndarray:
    """True where EVERY field of the row is empty (NaN or only whitespace). `rows` limits the work to a boolean subset."""
    sub = raw if rows is None else raw.loc[rows]
    empty = np.ones(len(sub), dtype=bool)
    for col in sub.columns:
        s = sub[col]
        empty &= (s.isna() | (s.astype("string").str.strip() == "")).to_numpy()
    full = np.zeros(len(raw), dtype=bool)
    if rows is None:
        return empty
    full[np.asarray(rows)] = empty
    return full


def decide_row_loss(counts: dict[str, int], total: int, policy: dict[str, Allowance]) -> list[str]:
    """Violations (empty list = within policy). Everything not waived by `policy` must be zero."""
    problems = []
    for cat in CATEGORIES:
        n = counts.get(cat, 0)
        if not n:
            continue
        allow = policy.get(cat)
        if allow is None:
            problems.append(f"{cat}: {n:,} row(s) ({n / max(total, 1):.4%} of {total:,}); default allowed row loss is zero")
        elif not allow.permits(n, total):
            problems.append(f"{cat}: {n:,} row(s) exceed the configured allowance "
                            f"(max_rows={allow.max_rows}, max_fraction={allow.max_fraction}; rationale: {allow.rationale})")
    return problems


def format_row_loss(counts: dict[str, int], total: int, policy: dict[str, Allowance] | None = None) -> str:
    policy = policy or {}
    lines = [f"rows read: {total:,}"]
    for cat in CATEGORIES:
        n = counts.get(cat, 0)
        if n:
            tag = f"waived by profile: {policy[cat].rationale}" if cat in policy and policy[cat].permits(n, total) else "not allowed"
            lines.append(f"  {cat}: {n:,} ({n / max(total, 1):.4%}) [{tag}]")
    return "\n".join(lines)


# ---- capture window ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CaptureWindow:
    start: pd.Timestamp
    end: pd.Timestamp
    slack_minutes: int
    source: str

    @property
    def lo(self) -> pd.Timestamp:
        return self.start - pd.Timedelta(minutes=self.slack_minutes)

    @property
    def hi(self) -> pd.Timestamp:
        return self.end + pd.Timedelta(minutes=self.slack_minutes)

    def outside(self, ts: pd.Series) -> pd.Series:
        return ts.notna() & ((ts < self.lo) | (ts > self.hi))


def parse_capture_window(raw: object) -> CaptureWindow | None:
    """`dataset.capture_window`: start/end (published capture period), slack_minutes (default 120), source (required)."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"start", "end", "slack_minutes", "source"}:
        raise IngestPolicyError("dataset.capture_window must be a mapping with start, end, slack_minutes, source")
    src = raw.get("source")
    if not isinstance(src, str) or not src.strip():
        raise IngestPolicyError("dataset.capture_window needs a source (where the period is published)")
    try:
        start, end = pd.Timestamp(str(raw["start"])), pd.Timestamp(str(raw["end"]))
    except (KeyError, ValueError) as exc:
        raise IngestPolicyError(f"dataset.capture_window start/end must be timestamps: {exc}") from exc
    if not start < end:
        raise IngestPolicyError("dataset.capture_window start must be before end")
    slack = raw.get("slack_minutes", 120)
    if isinstance(slack, bool) or not isinstance(slack, int) or slack < 0:
        raise IngestPolicyError("dataset.capture_window slack_minutes must be a non-negative integer")
    return CaptureWindow(start, end, slack, src.strip())


def window_from_profile(cfg: dict) -> CaptureWindow | None:
    return parse_capture_window((cfg.get("dataset") or {}).get("capture_window"))
