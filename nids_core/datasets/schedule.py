"""Published attack schedule for CIC-IDS2017: ONE source of truth for the inspector and the plots.

It is a plausibility reference only. The source page states no time zone and mixes AM/PM styles,
so agreement with it is never proof that timestamps were parsed correctly. The file keeps the
page's own wording (`source_text`) next to the normalised 24-hour times.

Families are derived with the dataset profile's existing label rules; nothing is mapped here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..schema import UNMAPPED, label_to_family

SCHEDULE_DIR = Path(__file__).resolve().parents[2] / "configs" / "datasets"
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class ScheduleError(ValueError):
    pass


def hours(hhmm: str) -> float:
    h, m = hhmm.split(":")
    return int(h) + int(m) / 60.0


def load_schedule(dataset_id: str = "cic_ids2017", path: str | Path | None = None) -> dict:
    p = Path(path) if path else SCHEDULE_DIR / f"{dataset_id}_schedule.json"
    sched = json.loads(p.read_text(encoding="utf-8"))
    validate_schedule(sched)
    return sched


def validate_schedule(sched: dict) -> None:
    if sched.get("use") != "plausibility_only":
        raise ScheduleError("schedule must declare use='plausibility_only'")
    if not sched.get("source_uncertainty"):
        raise ScheduleError("schedule must record the source's uncertainty")
    for a in sched.get("attacks", []):
        for key in ("page_name", "dataset_label_prefix", "source_text", "start", "end", "kind"):
            if not a.get(key):
                raise ScheduleError(f"{a.get('page_name', '?')}: missing {key}")
        if a["kind"] not in ("window", "envelope"):
            raise ScheduleError(f"{a['page_name']}: kind must be window or envelope")
        if not (_HHMM.match(a["start"]) and _HHMM.match(a["end"])):
            raise ScheduleError(f"{a['page_name']}: times must be HH:MM")
        if hours(a["start"]) >= hours(a["end"]):
            raise ScheduleError(f"{a['page_name']}: start must be before end")


def family_of(entry: dict, rules: dict[str, list[str]]) -> str:
    """Family through the profile's own label rules. UNMAPPED means the rules need a human decision."""
    return label_to_family(entry["page_name"], rules)


def unmapped_entries(sched: dict, rules: dict[str, list[str]]) -> list[str]:
    return [a["page_name"] for a in sched["attacks"] if family_of(a, rules) == UNMAPPED]


def windows_by_family(sched: dict, rules: dict[str, list[str]]) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    for a in sched["attacks"]:
        fam = family_of(a, rules)
        if fam != UNMAPPED:
            out.setdefault(fam, []).append((hours(a["start"]), hours(a["end"])))
    return out


def afternoon_prefixes(sched: dict, from_hour: float = 13.0) -> list[str]:
    """Label prefixes of attacks published as starting in the afternoon: the ones that can reveal a 12-hour clock."""
    return sorted({a["dataset_label_prefix"] for a in sched["attacks"] if hours(a["start"]) >= from_hour})
