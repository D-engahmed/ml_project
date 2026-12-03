"""Timestamp rule contract and the gate that refuses to trust it until it is proven.

Phase A scope: VALIDATE a rule and PROVE that a loader consumes it. No loader parses with this
rule yet, so every real gate that needs a rule stays closed. Nothing here converts a real timestamp.

The clock convention is a DECLARED, documented decision (`clock` in the dataset profile), never an inference. Evidence
from the data (hour values, the published schedule) can only CONTRADICT a declaration, not replace it: the schedule is
approximate, unverified and names no time zone, so a match proves nothing about the convention. ISO dates need the
declaration too: they settle day/month order and say nothing about 12-hour vs 24-hour hours.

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
    dayfirst: bool | None     # only needed for slash-style dates; None for ISO-only datasets
    clock: str
    pm_before_hour: int | None = None


def parse_timestamp_rule(raw: object) -> TimestampRule:
    """Strict validation. An empty mapping is an error, not 'no rule needed'."""
    if not isinstance(raw, dict) or not raw:
        raise TimestampRuleError("timestamp rule must be a non-empty mapping (dayfirst, clock[, pm_before_hour])")
    unknown = sorted(set(raw) - KEYS)
    if unknown:
        raise TimestampRuleError(f"unknown timestamp rule keys: {unknown}")
    if raw.get("dayfirst") is not None and not isinstance(raw.get("dayfirst"), bool):
        raise TimestampRuleError("dayfirst must be true or false (or omitted for ISO-only datasets)")
    clock = raw.get("clock")
    if clock not in CLOCKS:
        raise TimestampRuleError(f"clock must be one of {CLOCKS}")
    pm = raw.get("pm_before_hour")
    if clock == "12h_repair":
        if isinstance(pm, bool) or not isinstance(pm, int) or not 1 <= pm <= 12:
            raise TimestampRuleError("12h_repair needs pm_before_hour as an integer from 1 to 12")
    elif pm is not None:
        raise TimestampRuleError("pm_before_hour is only valid with clock: 12h_repair")
    return TimestampRule(dayfirst=raw.get("dayfirst"), clock=clock, pm_before_hour=pm)


@runtime_checkable
class TimestampRuleConsumer(Protocol):
    def apply_timestamp_rule(self, values: pd.Series, rule: TimestampRule) -> pd.Series: ...


# Calendar facts that hold under the rule, independent of any repair design.
_CANARIES: dict[tuple[bool, str], tuple[list[str], list[str]]] = {
    (True, "24h"): (["3/7/2017 9:00", "7/7/2017 15:56"], ["2017-07-03 09:00:00", "2017-07-07 15:56:00"]),
    (False, "24h"): (["7/3/2017 9:00", "7/7/2017 15:56"], ["2017-07-03 09:00:00", "2017-07-07 15:56:00"]),
    (True, "12h_repair"): (
        ["6/7/2017 3:56", "7/7/2017 4:10", "4/7/2017 9:20", "5/7/2017 12:30"],
        ["2017-07-06 15:56:00", "2017-07-07 16:10:00", "2017-07-04 09:20:00", "2017-07-05 12:30:00"],
    ),
    (False, "12h_repair"): (
        ["7/6/2017 3:56", "7/7/2017 4:10", "7/4/2017 9:20", "7/5/2017 12:30"],
        ["2017-07-06 15:56:00", "2017-07-07 16:10:00", "2017-07-04 09:20:00", "2017-07-05 12:30:00"],
    ),
}


def canary_for(rule: TimestampRule) -> tuple[list[str], list[str]] | None:
    return _CANARIES.get((rule.dayfirst, rule.clock))


@dataclass
class GateResult:
    is_open: bool
    reasons: list[str] = field(default_factory=list)
    rule: TimestampRule | None = None


def evaluate_timestamp_gate(profile: dict, consumer: object | None, date_formats: Iterable[str | None]) -> GateResult:
    """Open only if a valid DECLARED rule exists and, for slash dates, is PROVEN to be consumed by the loader."""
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
    dataset = profile.get("dataset", {})
    try:
        rule = parse_timestamp_rule(dataset.get("timestamp"))
    except TimestampRuleError as exc:
        legacy = " The legacy key timestamp_format is not read by any code." if "timestamp_format" in dataset else ""
        what = "slash-style dates need" if present == {"slash"} else "ISO dates still need a declared clock convention, so they need"
        return GateResult(False, [f"{what} an explicit timestamp rule in the dataset profile ({exc}); a schedule match cannot "
                                  f"establish the convention.{legacy}"])
    if present == {"iso"}:
        if rule.clock != "24h":
            return GateResult(False, [f"no canary defined for clock={rule.clock!r}: its semantics are not decided yet"], rule)
        # 24h means 'take the hours as written': the loader's native ISO parse is that identity, so no consumer proof is needed
        return GateResult(True, [], rule)
    if rule.dayfirst is None:
        return GateResult(False, ["slash-style dates need dayfirst: true or false in the timestamp rule"], rule)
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


CONTRADICTED_CLOCKS = ("INVALID", "CONFLICT")


def time_gate_problems(verdict: dict, gate: GateResult) -> list[str]:
    """Block on invalid data, contradictory evidence, or an unproven loader rule.

    A clean 12H_SUSPECTED verdict may pass only with a declared 12h_repair rule whose
    loader canary passes. 24H_PLAUSIBLE or UNDETERMINED may pass with a declared 24h rule.
    The published schedule never establishes either convention; it can only veto.
    """
    problems = list(verdict.get("problems", []))
    problems += gate.reasons
    invalid = verdict.get("invalid_timestamps_total", 0)
    if invalid and not any("invalid timestamp" in p for p in problems):
        problems.append(f"{invalid} invalid timestamp(s)")

    clock = verdict.get("clock_status")
    rule = gate.rule if gate.is_open else None
    if clock in CONTRADICTED_CLOCKS:
        problems.append(f"clock is {clock}: {verdict.get('clock', 'no detail')}")
    elif clock == "12H_SUSPECTED" and (rule is None or rule.clock != "12h_repair"):
        problems.append(
            f"clock is 12H_SUSPECTED: {verdict.get('clock', 'no detail')}; "
            "a canary-proven clock: 12h_repair rule is required"
        )
    elif clock not in ("12H_SUSPECTED", "24H_PLAUSIBLE", "UNDETERMINED"):
        problems.append(f"clock status is {clock!r}: the inspector verdict is missing or unrecognised")

    if rule is None:
        problems.append("clock convention is not established: a declared timestamp rule must pass the loader canary; schedule plausibility is not authoritative")
    elif rule.clock == "24h":
        if clock == "12H_SUSPECTED":
            problems.append("the inspector suspects a 12-hour source clock but the profile declares clock: 24h")
    elif rule.clock == "12h_repair":
        if clock != "12H_SUSPECTED":
            problems.append(f"clock: 12h_repair requires 12H_SUSPECTED inspector evidence, not {clock!r}")
        minimum = verdict.get("min_hour_token_overall")
        maximum = verdict.get("max_hour_token_overall")
        if minimum is None or minimum < 1:
            problems.append(f"12h_repair requires source hour tokens 1-12; observed minimum hour is {minimum!r}")
        if maximum is None or maximum > 12:
            problems.append(f"12h_repair requires source hour tokens 1-12; observed maximum hour is {maximum!r}")

    order = verdict.get("date_order_status")
    if order == "AMBIGUOUS" and (rule is None or rule.dayfirst is None):
        problems.append(f"date order is AMBIGUOUS and no proven explicit rule settles it: {verdict.get('date_order', 'no detail')}")
    elif order in ("CONFLICT", "UNKNOWN"):
        problems.append(f"date order is {order}: {verdict.get('date_order', 'no detail')}")
    elif order in ("DAY_FIRST", "MONTH_FIRST") and rule is not None and rule.dayfirst is not None \
            and rule.dayfirst != (order == "DAY_FIRST"):
        problems.append(f"the timestamp rule says dayfirst={rule.dayfirst} but the files hold hard evidence for {order}")
    return problems


def time_gate_notes(verdict: dict) -> list[str]:
    """Non-blocking caveats a human should read when the gate opens: the schedule could not back the declaration."""
    notes = []
    if verdict.get("clock_status") == "UNDETERMINED":
        notes.append("the schedule neither supports nor contradicts the declared 24-hour clock: "
                     f"{verdict.get('clock', 'no detail')} The declaration stands on its own.")
    weak = {lab: e["verdict"] for lab, e in (verdict.get("clock_evidence_by_label") or {}).items()
            if e["verdict"] in ("WRONG_WEEKDAY", "AMBIGUOUS_WEEKDAY", "PARTIAL", "PARTIAL_SHIFTED", "OFFSET_OR_INACCURATE")}
    if weak:
        notes.append(f"inconclusive schedule evidence per label (not a veto): {weak}")
    return notes
