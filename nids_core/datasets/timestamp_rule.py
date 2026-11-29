"""Timestamp rule contract and the gate that refuses to trust it until it is proven.

Phase A scope: VALIDATE a rule and PROVE that a loader consumes it. No loader parses with this
rule yet, so every real gate that needs a rule stays closed. Nothing here converts a real timestamp.

Why a behavioural proof and not a flag: a Boolean saying "the loader handles timestamps" can be
stale or set by mistake. Instead the gate hands the consumer a few strings whose calendar meaning is
unambiguous under the rule, and compares what comes back. A missing method, an exception or a wrong
answer keeps the gate closed.

The `12h_repair` clock is accepted by the schema but has NO canary yet: its semantics are decided
only after the inspector verdict on the real files (phase D), so the gate stays closed for it.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import pandas as pd

CLOCKS = ("24h", "12h_repair")
KEYS = {"dayfirst", "clock", "pm_before_hour"}


class TimestampRuleError(ValueError):
    pass


@dataclass(frozen=True)
class TimestampRule:
    dayfirst: bool
    clock: str
    pm_before_hour: int | None = None


def parse_timestamp_rule(raw: object) -> TimestampRule:
    """Strict validation. An empty mapping is an error, not 'no rule needed'."""
    if not isinstance(raw, dict) or not raw:
        raise TimestampRuleError("timestamp rule must be a non-empty mapping (dayfirst, clock[, pm_before_hour])")
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        raise TimestampRuleError(f"unknown timestamp rule keys: {unknown}")
    if not isinstance(raw.get("dayfirst"), bool):
        raise TimestampRuleError("dayfirst must be true or false")
    clock = raw.get("clock")
    if clock not in CLOCKS:
        raise TimestampRuleError(f"clock must be one of {CLOCKS}")
    pm = raw.get("pm_before_hour")
    if clock == "12h_repair":
        if isinstance(pm, bool) or not isinstance(pm, int) or not 1 <= pm <= 12:
            raise TimestampRuleError("12h_repair needs pm_before_hour as an integer from 1 to 12")
    elif pm is not None:
        raise TimestampRuleError("pm_before_hour is only valid with clock: 12h_repair")
    return TimestampRule(dayfirst=raw["dayfirst"], clock=clock, pm_before_hour=pm)


@runtime_checkable
class TimestampRuleConsumer(Protocol):
    def apply_timestamp_rule(self, values: pd.Series, rule: TimestampRule) -> pd.Series: ...


# Calendar facts that hold under the rule, independent of any repair design.
_CANARIES: dict[tuple[bool, str], tuple[list[str], list[str]]] = {
    (True, "24h"): (["3/7/2017 9:00", "7/7/2017 15:56"], ["2017-07-03 09:00:00", "2017-07-07 15:56:00"]),
    (False, "24h"): (["7/3/2017 9:00", "7/7/2017 15:56"], ["2017-07-03 09:00:00", "2017-07-07 15:56:00"]),
}


def canary_for(rule: TimestampRule) -> tuple[list[str], list[str]] | None:
    return _CANARIES.get((rule.dayfirst, rule.clock))


@dataclass
class GateResult:
    is_open: bool
    reasons: list[str] = field(default_factory=list)
    rule: TimestampRule | None = None


def evaluate_timestamp_gate(profile: dict, consumer: object | None, date_formats: Iterable[str | None]) -> GateResult:
    """Open only if the files need no rule (all ISO) or a valid rule is PROVEN to be consumed."""
    formats = list(date_formats)
    reasons: list[str] = []
    if not formats:
        return GateResult(False, ["no files to assess"])
    unknown = sum(f not in ("iso", "slash") for f in formats)
    if unknown:
        reasons.append(f"{unknown} file(s) have an unrecognised or undetected date format")
    present = {f for f in formats if f in ("iso", "slash")}
    if len(present) > 1:
        reasons.append("mixed date formats in one folder (ISO and slash-style)")
    if reasons:
        return GateResult(False, reasons)
    if present == {"iso"}:
        return GateResult(True, [])

    dataset = profile.get("dataset", {})
    try:
        rule = parse_timestamp_rule(dataset.get("timestamp"))
    except TimestampRuleError as exc:
        legacy = " The legacy key timestamp_format is not read by any code." if "timestamp_format" in dataset else ""
        return GateResult(False, [f"slash-style dates need an explicit timestamp rule: {exc}.{legacy}"])
    if not callable(getattr(consumer, "apply_timestamp_rule", None)):
        return GateResult(False, ["the loader does not implement apply_timestamp_rule, so the rule would be ignored"], rule)
    canary = canary_for(rule)
    if canary is None:
        return GateResult(False, [f"no canary defined for clock={rule.clock!r}: its semantics are not decided yet"], rule)
    values, expected = canary
    try:
        got = pd.to_datetime(consumer.apply_timestamp_rule(pd.Series(values), rule))
    except Exception as exc:  # any failure of the consumer keeps the gate closed
        return GateResult(False, [f"loader raised {type(exc).__name__} on the canary: {exc}"], rule)
    if [str(t) for t in got] != expected:
        return GateResult(False, [f"loader output {[str(t) for t in got]} != expected {expected} for the canary"], rule)
    return GateResult(True, [], rule)


def time_gate_problems(verdict: dict, gate: GateResult) -> list[str]:
    """Everything that must stop a real-data run, from the inspector verdict and the rule gate.

    * Invalid timestamps (out-of-range components, impossible dates, trailing text) always block; they are never
      informational.
    * The clock is judged on its own: ISO dates make day/month order irrelevant but say nothing about whether hour
      values are on a 24-hour clock, so 12H_SUSPECTED, UNDETERMINED, CONFLICT and INVALID block ISO files too.
      Only a 24H clock passes without a separately justified exception.
    * Slash-date order: AMBIGUOUS blocks unless an explicit, proven rule settles it (a recorded decision, not a guess);
      CONFLICT and UNKNOWN always block; hard evidence that contradicts the rule blocks.
    """
    problems = list(verdict.get("problems", []))             # release not clean, columns, malformed rows, invalid timestamps
    problems += gate.reasons                                 # no valid rule, or the loader does not apply it
    invalid = verdict.get("invalid_timestamps_total", 0)
    if invalid and not any("invalid timestamp" in p for p in problems):
        problems.append(f"{invalid} invalid timestamp(s)")
    clock = verdict.get("clock_status")
    if clock != "24H":
        problems.append(f"clock is {clock}: {verdict.get('clock', 'no detail')}")
    order = verdict.get("date_order_status")
    rule = gate.rule if gate.is_open else None
    if order == "AMBIGUOUS" and rule is None:
        problems.append(f"date order is AMBIGUOUS and no proven explicit rule settles it: {verdict.get('date_order', 'no detail')}")
    elif order in ("CONFLICT", "UNKNOWN"):
        problems.append(f"date order is {order}: {verdict.get('date_order', 'no detail')}")
    elif order in ("DAY_FIRST", "MONTH_FIRST") and rule is not None and rule.dayfirst != (order == "DAY_FIRST"):
        problems.append(f"the timestamp rule says dayfirst={rule.dayfirst} but the files hold hard evidence for {order}")
    return problems
