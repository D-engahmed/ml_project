"""Whole-string timestamp validation shared by the inspector script and the audit gate.

One definition of "a valid timestamp" for text columns, so the two cannot disagree. Nothing here parses a value into
a datetime and nothing here chooses day-first or month-first: the slash order is reported as evidence, never decided.
(Applying a DECLARED rule to produce datetimes is `timestamp_apply.py`; it builds on the fields exposed here.)

Accepted shapes (anchored at both ends, so trailing text such as 'PM' or garbage is unrecognised):
    ISO    YYYY-MM-DD[ T]H:MM[:SS[.fraction]]
    slash  D/M/YYYY or M/D/YYYY, then H:MM[:SS[.fraction]]
A date-only value ('2017-07-07'), an epoch number or a time zone suffix is NOT a valid timestamp under this contract,
even if pandas can parse it.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_TIME = r"(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?"
SLASH = re.compile(rf"^(\d{{1,2}})/(\d{{1,2}})/(\d{{4}})\s+{_TIME}$")
ISO = re.compile(rf"^(\d{{4}})-(\d{{2}})-(\d{{2}})[ T]{_TIME}$")
_DIM = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_SAKAMOTO = np.array([0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4])
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def weekday_bit(name: str) -> int:
    return 1 << WEEKDAYS.index(name)


def valid_date(y: np.ndarray, m: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Real calendar dates, including leap years (divisible by 4, except centuries not divisible by 400)."""
    leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
    ok_m = (m >= 1) & (m <= 12)
    dim = _DIM[np.clip(m, 1, 12).astype(int) - 1] + ((m == 2) & leap)
    return ok_m & (d >= 1) & (d <= dim)


def weekday_index(y: np.ndarray, m: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Monday = 0 ... Sunday = 6 (Sakamoto). Meaningful only where valid_date is true."""
    yy = y - (m < 3)
    mi = np.clip(m, 1, 12).astype(int) - 1
    sunday0 = (yy + yy // 4 - yy // 100 + yy // 400 + _SAKAMOTO[mi] + d) % 7
    return ((sunday0 + 6) % 7).astype(int)


def analyse_timestamps(series: pd.Series) -> pd.DataFrame:
    """Validate every value as a WHOLE string. One output row per input value:

    kind        blank | iso | slash | unrecognised   (shape only)
    hour/minute/second   parsed components (NaN unless the shape matched; second defaults to 0)
    time_ok     0 <= hour <= 23, 0 <= minute <= 59, 0 <= second <= 59
    date_dayfirst / date_monthfirst   slash values: a real calendar date when read d/m/Y, when read m/d/Y
    date_ok     iso: real calendar date; slash: real in at least one reading (the ORDER is left open)
    valid       time_ok and date_ok
    wd_mask     bit set of the weekdays the date can be (Monday = bit 0): one bit for ISO, one or two for slash values
    minute_of_day   hour * 60 + minute (minute resolution; seconds are kept apart)
    date_a/b/c  the three raw date fields as numbers (ISO: year, month, day; slash: first, second, year)
    fraction_ns fractional seconds in nanoseconds (0 when absent)
    r_*         reasons: hour, minute, second, calendar, format
    """
    s = series.astype("string").str.strip()
    blank = s.isna() | (s == "")
    iso_m, sl_m = s.str.extract(ISO), s.str.extract(SLASH)
    is_iso, is_sl = iso_m[0].notna(), sl_m[0].notna()
    kind = pd.Series(np.where(blank, "blank", np.where(is_iso, "iso", np.where(is_sl, "slash", "unrecognised"))), index=s.index)

    iso_arr, shaped = is_iso.to_numpy(), (is_iso | is_sl).to_numpy()
    f = pd.DataFrame(np.where(iso_arr[:, None], iso_m.to_numpy(), sl_m.to_numpy()), index=s.index)

    def num(i):
        return pd.to_numeric(f[i], errors="coerce").to_numpy(dtype="float64")

    hour, minute = num(3), num(4)
    second = np.nan_to_num(num(5), nan=0.0)
    a, b, c = (np.nan_to_num(num(i)) for i in (0, 1, 2))
    time_ok = shaped & (hour >= 0) & (hour <= 23) & (minute >= 0) & (minute <= 59) & (second >= 0) & (second <= 59)
    iso_ok = valid_date(a, b, c)                                   # year, month, day
    df_ok = valid_date(c, b, a)                                    # slash read d/m/Y: day = a, month = b
    mf_ok = valid_date(c, a, b)                                    # slash read m/d/Y: month = a, day = b
    wd_iso = np.where(iso_ok, 1 << weekday_index(a, b, c), 0)
    wd_df = np.where(df_ok, 1 << weekday_index(c, b, a), 0)
    wd_mf = np.where(mf_ok, 1 << weekday_index(c, a, b), 0)

    out = pd.DataFrame(index=s.index)
    out["kind"] = kind
    out["hour"] = np.where(shaped, hour, np.nan)
    out["minute"] = np.where(shaped, minute, np.nan)
    out["second"] = np.where(shaped, second, np.nan)
    out["time_ok"] = time_ok
    out["date_dayfirst"] = (~iso_arr) & shaped & df_ok
    out["date_monthfirst"] = (~iso_arr) & shaped & mf_ok
    out["date_ok"] = shaped & np.where(iso_arr, iso_ok, df_ok | mf_ok)
    out["valid"] = out["time_ok"] & out["date_ok"]
    out["wd_mask"] = np.where(shaped, np.where(iso_arr, wd_iso, wd_df | wd_mf), 0).astype(int)
    out["wd_dayfirst"] = np.where((~iso_arr) & shaped, wd_df, 0).astype(int)
    out["wd_monthfirst"] = np.where((~iso_arr) & shaped, wd_mf, 0).astype(int)
    out["minute_of_day"] = np.where(time_ok, hour * 60 + minute, np.nan)
    out["tok1"], out["tok2"] = np.where(shaped & ~iso_arr, a, np.nan), np.where(shaped & ~iso_arr, b, np.nan)
    out["date_a"], out["date_b"], out["date_c"] = (np.where(shaped, v, np.nan) for v in (a, b, c))
    frac = f[6].astype("string").str.pad(9, side="right", fillchar="0").str.slice(0, 9)
    out["fraction_ns"] = np.nan_to_num(pd.to_numeric(frac, errors="coerce").to_numpy(dtype="float64"), nan=0.0).astype("int64")
    out["r_hour"] = shaped & ~((hour >= 0) & (hour <= 23))
    out["r_minute"] = shaped & ~((minute >= 0) & (minute <= 59))
    out["r_second"] = shaped & ~((second >= 0) & (second <= 59))
    out["r_calendar"] = shaped & ~out["date_ok"].to_numpy()
    out["r_format"] = (kind == "unrecognised").to_numpy()
    return out
