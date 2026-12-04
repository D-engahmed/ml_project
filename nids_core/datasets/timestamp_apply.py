"""Apply a DECLARED timestamp rule to text timestamps. Nothing here guesses.

`parse_with_rule` turns text into datetimes only as far as the rule allows, and says WHY every other row was rejected.
It never drops a row itself: the caller decides what rejected rows cost (see `ingest_policy`).

Rule semantics
    dayfirst   slash dates are read d/m/Y (True) or m/d/Y (False). A slash value that is a real date only in the OTHER
               order is rejected (`date_not_real_in_declared_order`), never silently re-read.
    clock      "24h": hours are taken as written (0-23).
               "12h_repair": the file stores a 12-hour clock without AM/PM. Hours 1 .. pm_before_hour-1 are afternoon
               (+12), hours pm_before_hour .. 12 are as written (12 is noon). Hour 0 and hours 13-23 cannot occur on
               that clock, so they are REJECTED (`hour_outside_12h_clock`), not repaired.

Configuration errors are exceptions, not row losses: slash dates without a declared `dayfirst` (or without any rule),
or ISO dates under `12h_repair`, raise `TimestampRuleError` as soon as such a value is present.
"""
from __future__ import annotations

import pandas as pd

from .timestamp_rule import TimestampRule, TimestampRuleError
from .timestamps import analyse_timestamps

# Parse reasons -> the row-loss category that accounts for them (see ingest_policy.REASON_CATEGORY).
BLANK = "blank"
UNRECOGNISED = "unrecognised_format"
INVALID_TIME = "invalid_time"
INVALID_CALENDAR = "invalid_calendar_date"
NOT_IN_ORDER = "date_not_real_in_declared_order"
HOUR_12H = "hour_outside_12h_clock"
PARSE_REASONS = (BLANK, UNRECOGNISED, INVALID_TIME, INVALID_CALENDAR, NOT_IN_ORDER, HOUR_12H)


def parse_with_rule(values: pd.Series, rule: TimestampRule | None) -> pd.DataFrame:
    """Return a frame with `timestamp` (datetime64[ns], NaT when rejected) and `reason` ("" when accepted).

    `rule=None` means no rule is declared: only ISO values (taken at face value, 24-hour) are accepted and any slash
    value is a configuration error."""
    an = analyse_timestamps(values)
    kind = an["kind"]
    slash, iso = kind == "slash", kind == "iso"
    if slash.any():
        if rule is None:
            raise TimestampRuleError("slash-style dates need a declared timestamp rule (dataset.timestamp in the profile)")
        if rule.dayfirst is None:
            raise TimestampRuleError("slash-style dates need dayfirst: true or false in the timestamp rule")
    if iso.any() and rule is not None and rule.clock != "24h":
        raise TimestampRuleError(f"ISO timestamps under clock={rule.clock!r} are not defined by this rule")

    reason = pd.Series("", index=an.index, dtype="object")
    reason[kind == "blank"] = BLANK
    reason[kind == "unrecognised"] = UNRECOGNISED
    shaped = iso | slash
    reason[shaped & ~an["time_ok"] & an["date_ok"]] = INVALID_TIME
    reason[shaped & ~an["date_ok"]] = INVALID_CALENDAR          # wins over a bad time: the date is the first failure
    hour = an["hour"].copy()
    year = an["date_a"].where(iso, an["date_c"])                     # ISO: a=year, b=month, c=day; slash: c=year
    month, day = an["date_b"], an["date_c"]
    if slash.any():
        dayfirst = bool(rule.dayfirst)
        real_here = an["date_dayfirst"] if dayfirst else an["date_monthfirst"]
        reason[slash & an["time_ok"] & an["date_ok"] & ~real_here] = NOT_IN_ORDER
        day_s, month_s = (an["date_a"], an["date_b"]) if dayfirst else (an["date_b"], an["date_a"])
        month, day = month.where(iso, month_s), day.where(iso, day_s)
    if rule is not None and rule.clock == "12h_repair":
        pm = rule.pm_before_hour
        in_12h = (hour >= 1) & (hour <= 12)
        reason[shaped & (reason == "") & ~in_12h] = HOUR_12H
        hour = hour.where(~((hour >= 1) & (hour < pm)), hour + 12)

    ok = (reason == "").to_numpy()
    out = pd.Series(pd.NaT, index=an.index, dtype="datetime64[ns]")
    if ok.any():
        parts = pd.DataFrame({"year": year[ok], "month": month[ok], "day": day[ok], "hour": hour[ok],
                              "minute": an["minute"][ok], "second": an["second"][ok]}).astype("int64")
        stamp = pd.to_datetime(parts) + pd.to_timedelta(an["fraction_ns"][ok].to_numpy(), unit="ns")
        out[ok] = stamp.to_numpy()
    return pd.DataFrame({"timestamp": out, "reason": reason.where(~ok, "")})
