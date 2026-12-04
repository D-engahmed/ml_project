"""Timestamp rules and a behavioral gate proving that the loader applies them.

The clock convention is a declared profile decision, not inferred from the schedule. The
published attack schedule is approximate, unverified, and has no time zone; it can veto a
contradictory rule but cannot establish one. Canonical CIC WorkingHours filename weekdays
provide independent evidence for interpreting ambiguous slash dates.

A rule opens the gate only when the production loader transforms canary values into the
exact expected timestamps. The original CIC 12-hour canary verifies the explicit rule that
source hour tokens 1..7 receive +12 hours and tokens 8..12 remain unchanged. Real-data
inspection and audit must still confirm the rule against the selected files.
Scope: VALIDATE a rule and PROVE that a loader consumes it (`nids_core.data.apply_timestamp_rule`, built on
`timestamp_apply.parse_with_rule`). Nothing here converts a real timestamp: the gate only hands the loader canary strings.

The clock convention is a DECLARED, documented decision (`clock` in the dataset profile), never an inference. Evidence
from the data (hour values, the published schedule) can only CONTRADICT a declaration, not replace it: the schedule is
approximate, unverified and names no time zone, so a match proves nothing about the convention. ISO dates need the
declaration too: they settle day/month order and say nothing about 12-hour vs 24-hour hours.

Why a behavioural proof and not a flag: a Boolean saying "the loader handles timestamps" can be
stale or set by mistake. Instead the gate hands the consumer a few strings whose calendar meaning is
unambiguous under the rule, and compares what comes back. A missing method, an exception or a wrong
answer keeps the gate closed.

`12h_repair` (a 12-hour clock stored without AM/PM: hours 1..pm_before_hour-1 are afternoon, hour 12 is noon, hour 0 and
13-23 are rejected) is proven by a canary generated from the rule's own `pm_before_hour`. The data can only contradict
the declaration: `12H_SUSPECTED` evidence is CONSISTENT with `12h_repair` (and blocks a declared `24h`), while
`24H_PLAUSIBLE` evidence contradicts `12h_repair`, because repairing hours that are already 24-hour would corrupt them.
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


def _canary_12h(rule: TimestampRule) -> tuple[list[str], list[str]]:
    """Strings whose meaning follows from the rule alone: day 3 of month 7 (so the date order is visible), every boundary
    hour of the repair, and the hours a 12-hour clock cannot contain (rejected = NaT, never repaired)."""
    pm = rule.pm_before_hour
    date = "3/7/2017" if rule.dayfirst else "7/3/2017"
    values, expected = [], []
    for hour in sorted({h for h in (1, pm - 1, pm, 11, 12) if 1 <= h <= 12}):
        values.append(f"{date} {hour}:05")
        written = hour + 12 if hour < pm else hour               # hours before pm_before_hour are afternoon; 12 is noon
        expected.append(f"2017-07-03 {written:02d}:05:00")
    for hour in (0, 13):
        values.append(f"{date} {hour}:05")
        expected.append("NaT")
    return values, expected


def canary_for(rule: TimestampRule) -> tuple[list[str], list[str]] | None:
    if rule.clock == "12h_repair" and rule.dayfirst is not None:
        return _canary_12h(rule)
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
            return GateResult(False, [f"ISO timestamps under clock={rule.clock!r} are not defined: the 12-hour repair applies to slash dates"], rule)
        # 24h means 'take the hours as written': the loader's native ISO parse is that identity, so no consumer proof is needed
        return GateResult(True, [], rule)
    if rule.dayfirst is None:
        return GateResult(False, ["slash-style dates need dayfirst: true or false in the timestamp rule"], rule)
    if not callable(getattr(consumer, "apply_timestamp_rule", None)):
        return GateResult(False, ["the loader does not implement apply_timestamp_rule, so the rule would be ignored"], rule)
    canary = canary_for(rule)
    if canary is None:
        return GateResult(False, [f"no canary defined for clock={rule.clock!r}"], rule)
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
    Everything that must stop a real-data run, from the inspector verdict and the rule gate.

    * Invalid timestamps (out-of-range components, impossible dates, trailing text) always block.
    * The clock convention must be DECLARED: a valid rule ('24h' or '12h_repair') in the profile that the loader demonstrably
      applies. Schedule agreement never establishes it (the schedule is approximate, unverified, has no time zone).
    * The schedule can only VETO: INVALID, CONFLICT (mixed or contradictory) and, against a declared 24h clock,
      12H_SUSPECTED block even with a declaration. Against a declared 12h_repair the reverse holds: 24H_PLAUSIBLE
      (and any hour token of 13 or more) contradicts it, while 12H_SUSPECTED is the expected evidence. Inconclusive evidence (UNDETERMINED: no afternoon label, wrong weekday, partial, offset, approximate
      window) is not proof against a declared convention and does not block; it is reported by `time_gate_notes`.
    * Slash-date order: AMBIGUOUS blocks unless an explicit, proven rule settles it; CONFLICT and UNKNOWN always block;
      hard evidence that contradicts the rule blocks.
    """
    problems = list(verdict.get("problems", []))
    problems += gate.reasons
    invalid = verdict.get("invalid_timestamps_total", 0)
    if invalid and not any("invalid timestamp" in p for p in problems):
        problems.append(f"{invalid} invalid timestamp(s)")

    clock = verdict.get("clock_status")
    rule = gate.rule if gate.is_open else None
    repairs_12h = rule is not None and rule.clock == "12h_repair"
    if clock in ("INVALID", "CONFLICT"):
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

    elif clock == "12H_SUSPECTED":
        if not repairs_12h:                                  # consistent with a declared 12-hour repair, a veto against 24h
            problems.append(f"clock is {clock}: {verdict.get('clock', 'no detail')}")
    elif clock == "24H_PLAUSIBLE":
        if repairs_12h:                                      # repairing hours that are already 24-hour would corrupt them
            problems.append(f"clock is 24H_PLAUSIBLE but the declared rule repairs a 12-hour clock: {verdict.get('clock', 'no detail')}")
    elif clock != "UNDETERMINED":
        problems.append(f"clock status is {clock!r}: the inspector verdict is missing or unrecognised")
    if rule is None:
        problems.append("clock convention is not established: it needs a declared timestamp rule (clock: 24h or 12h_repair) "
                        "that the loader demonstrably applies; schedule plausibility is not authoritative "
                        "(approximate, unverified, no time zone)")
    elif repairs_12h and verdict.get("max_hour_token_overall", -1) >= 13:
        problems.append(f"the rule repairs a 12-hour clock but hour tokens up to {verdict['max_hour_token_overall']} exist: "
                        "those rows cannot be on a 12-hour clock")
    order = verdict.get("date_order_status")
    if order == "AMBIGUOUS" and (rule is None or rule.dayfirst is None):
        problems.append(f"date order is AMBIGUOUS and no proven explicit rule settles it: {verdict.get('date_order', 'no detail')}")
    elif order in ("CONFLICT", "UNKNOWN"):
        problems.append(f"date order is {order}: {verdict.get('date_order', 'no detail')}")
    elif order in ("DAY_FIRST", "MONTH_FIRST") and rule is not None and rule.dayfirst is not None \
            and rule.dayfirst != (order == "DAY_FIRST"):
        problems.append(f"the timestamp rule says dayfirst={rule.dayfirst} but the files hold hard evidence for {order}")
    return problems


def time_gate_notes(verdict: dict, gate: GateResult | None = None) -> list[str]:
    """Non-blocking caveats a human should read when the gate opens: the schedule could not back the declaration."""
    notes = []
    rule = gate.rule if gate is not None and gate.is_open else None
    if verdict.get("clock_status") == "UNDETERMINED":
        what = "12-hour repair" if rule is not None and rule.clock == "12h_repair" else "24-hour clock"
        notes.append(f"the schedule neither supports nor contradicts the declared {what}: "
                     f"{verdict.get('clock', 'no detail')} The declaration stands on its own.")
    if verdict.get("clock_status") == "12H_SUSPECTED":
        notes.append(
            "the Inspector found a clean 12-hour-shift pattern against the approximate attack schedule; "
            "the declared profile rule and production-loader canary control the conversion, not the schedule itself"
        )
    if verdict.get("clock_status") == "12H_SUSPECTED" and rule is not None and rule.clock == "12h_repair":
        notes.append(f"the schedule evidence agrees with the declared 12-hour repair (pm_before_hour={rule.pm_before_hour}), but it "
                     "cannot confirm that boundary: check the repaired per-file time ranges in ingest_report.json. "
                     f"{verdict.get('clock', 'no detail')}")
 
    weak = {lab: e["verdict"] for lab, e in (verdict.get("clock_evidence_by_label") or {}).items()
            if e["verdict"] in ("WRONG_WEEKDAY", "AMBIGUOUS_WEEKDAY", "PARTIAL", "PARTIAL_SHIFTED", "OFFSET_OR_INACCURATE")}
    if weak:
        notes.append(f"inconclusive schedule evidence per label (not a veto): {weak}")
    notes += verdict.get("row_loss_waived", [])
    return notes
