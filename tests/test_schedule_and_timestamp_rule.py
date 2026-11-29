import copy

import pandas as pd
import pytest

from nids_core.datasets import load_dataset_config
from nids_core.datasets.schedule import (
    ScheduleError,
    afternoon_prefixes,
    load_schedule,
    unmapped_entries,
    validate_schedule,
    windows_by_family,
)
from nids_core.datasets.timestamp_rule import (
    GateResult,
    TimestampRule,
    TimestampRuleError,
    evaluate_timestamp_gate,
    parse_timestamp_rule,
    time_gate_problems,
)

RULES = load_dataset_config("cic_ids2017")["labels"]["families"]
GOOD = {"dayfirst": True, "clock": "24h"}


# ---- schedule -------------------------------------------------------------------------------------
def test_schedule_keeps_source_and_normalised_forms_apart():
    s = load_schedule()
    assert s["use"] == "plausibility_only" and s["source"]["verified_by_human"] is False
    assert any("time zone" in u for u in s["source_uncertainty"]) and any("AM" in u.upper() or "a.m." in u for u in s["source_uncertainty"])
    ssh = next(a for a in s["attacks"] if a["page_name"] == "SSH-Patator")
    assert ssh["source_text"] == "14:00 – 15:00 p.m." and (ssh["start"], ssh["end"]) == ("14:00", "15:00")


def test_every_schedule_entry_maps_through_the_profile_rules_without_inventing_labels():
    s = load_schedule()
    assert unmapped_entries(s, RULES) == []
    w = windows_by_family(s, RULES)
    assert w["DDoS"] == [(15 + 56 / 60, 16 + 16 / 60)]
    assert "Heartbleed" in w and "DoS" in w and len(w["DoS"]) == 4


def test_unmapped_entry_is_reported_not_guessed():
    s = load_schedule()
    assert unmapped_entries(s, {"DoS": ["dos"]}) != []             # a profile without the other families leaves them unmapped


def test_afternoon_prefixes_drive_the_clock_check():
    assert {"ddos", "heartbleed", "portscan"} <= set(afternoon_prefixes(load_schedule()))


def test_ambiguous_label_prefixes_are_rejected():
    s = copy.deepcopy(load_schedule())
    xss = next(a for a in s["attacks"] if a["page_name"] == "Web Attack – XSS")
    xss["dataset_label_prefix"] = "web attack"                   # the old family-wide prefix swallows the other two
    with pytest.raises(ScheduleError, match="ambiguous"):
        validate_schedule(s)
    s2 = copy.deepcopy(load_schedule())
    s2["attacks"][1]["dataset_label_prefix"] = s2["attacks"][0]["dataset_label_prefix"]
    with pytest.raises(ScheduleError, match="ambiguous"):
        validate_schedule(s2)


def test_web_attack_labels_resolve_to_their_own_rows_and_family_plot_keeps_all_three():
    from nids_core.datasets.schedule import entries_for_label
    s = load_schedule()
    got = {lab: [(a["start"], a["end"]) for a in entries_for_label(lab, s)] for lab in
           ["Web Attack – Brute Force", "Web Attack – XSS", "Web Attack – Sql Injection"]}
    assert got == {"Web Attack – Brute Force": [("09:20", "10:00")], "Web Attack – XSS": [("10:15", "10:35")],
                   "Web Attack – Sql Injection": [("10:40", "10:42")]}
    assert len(windows_by_family(s, RULES)["WebAttack"]) == 3


@pytest.mark.parametrize("mutate", [
    lambda s: s.update(use="proof"),
    lambda s: s.update(source_uncertainty=[]),
    lambda s: s["attacks"][0].update(start="25:00"),
    lambda s: s["attacks"][0].update(start="11:00", end="10:00"),
    lambda s: s["attacks"][0].update(kind="guess"),
    lambda s: s["attacks"][0].pop("source_text"),
])
def test_schedule_validation_rejects_bad_files(mutate):
    s = copy.deepcopy(load_schedule())
    mutate(s)
    with pytest.raises(ScheduleError):
        validate_schedule(s)


# ---- rule validation --------------------------------------------------------------------------------
@pytest.mark.parametrize("raw", [{}, None, [], "dayfirst", {"dayfirst": "yes", "clock": "24h"}, {"dayfirst": True},
                                 {"dayfirst": True, "clock": "am_pm"}, {"dayfirst": True, "clock": "24h", "extra": 1},
                                 {"dayfirst": True, "clock": "24h", "pm_before_hour": 6},
                                 {"dayfirst": True, "clock": "12h_repair"},
                                 {"dayfirst": True, "clock": "12h_repair", "pm_before_hour": 13},
                                 {"dayfirst": True, "clock": "12h_repair", "pm_before_hour": True}])
def test_invalid_rules_raise(raw):
    with pytest.raises(TimestampRuleError):
        parse_timestamp_rule(raw)


def test_valid_rules_parse():
    assert parse_timestamp_rule(GOOD) == TimestampRule(True, "24h", None)
    assert parse_timestamp_rule({"dayfirst": False, "clock": "12h_repair", "pm_before_hour": 8}).pm_before_hour == 8


# ---- capability / canary gate (test doubles only; no real loader consumes a rule in phase A) -----------
class Honest:
    def apply_timestamp_rule(self, values, rule):
        return pd.to_datetime(values, dayfirst=rule.dayfirst, format="mixed")


class IgnoresRule:
    def apply_timestamp_rule(self, values, rule):
        return pd.to_datetime(values, dayfirst=False, format="mixed")      # always month-first


class Raises:
    def apply_timestamp_rule(self, values, rule):
        raise RuntimeError("boom")


class NoMethod:
    pass


def gate(consumer, formats=("slash",), timestamp=GOOD, extra=None):
    profile = {"dataset": {"timestamp": timestamp, **(extra or {})}}
    return evaluate_timestamp_gate(profile, consumer, formats)


def test_valid_configuration_cannot_open_the_gate_without_an_implementation():
    r = gate(NoMethod())
    assert not r.is_open and "does not implement apply_timestamp_rule" in r.reasons[0]
    assert not gate(None).is_open


def test_gate_opens_only_when_the_consumer_demonstrably_applies_the_rule():
    assert gate(Honest()).is_open
    assert gate(Honest(), timestamp={"dayfirst": False, "clock": "24h"}).is_open


def test_consumer_that_ignores_the_rule_is_caught_by_the_canary():
    r = gate(IgnoresRule())
    assert not r.is_open and "!= expected" in r.reasons[0]
    assert gate(IgnoresRule(), timestamp={"dayfirst": False, "clock": "24h"}).is_open   # same code is right for month-first


def test_consumer_exception_keeps_the_gate_closed():
    r = gate(Raises())
    assert not r.is_open and "RuntimeError" in r.reasons[0]


def test_empty_dict_and_missing_rule_close_the_gate_and_mention_dead_legacy_key():
    for ts in ({}, None):
        r = gate(Honest(), timestamp=ts, extra={"timestamp_format": "native"})
        assert not r.is_open and "legacy key timestamp_format" in r.reasons[0]


def test_12h_repair_has_no_canary_so_the_gate_stays_closed():
    r = gate(Honest(), timestamp={"dayfirst": True, "clock": "12h_repair", "pm_before_hour": 8})
    assert not r.is_open and "no canary" in r.reasons[0]


def test_iso_files_need_no_rule_but_unknown_or_mixed_formats_close_the_gate():
    assert evaluate_timestamp_gate({}, None, ["iso", "iso"]).is_open
    assert not evaluate_timestamp_gate({}, None, ["iso", "slash"]).is_open
    assert not evaluate_timestamp_gate({}, None, ["iso", None]).is_open
    assert not evaluate_timestamp_gate({}, None, ["unknown"]).is_open
    assert not evaluate_timestamp_gate({}, None, []).is_open


def test_real_loader_does_not_consume_a_rule_in_phase_a():
    import nids_core.data as data
    assert not hasattr(data, "apply_timestamp_rule")
    cfg = load_dataset_config("cic_ids2017")
    r = evaluate_timestamp_gate(cfg, data, ["slash"])
    assert not r.is_open


# ---- clock is judged on its own, also for ISO dates ----------------------------------------------------
def _verdict(clock, order="NOT_APPLICABLE", problems=()):
    return {"problems": list(problems), "clock_status": clock, "clock": f"clock {clock}",
            "date_order_status": order, "date_order": f"order {order}"}


OPEN = GateResult(True, [])


@pytest.mark.parametrize("clock", ["12H_SUSPECTED", "UNDETERMINED", "CONFLICT"])
def test_unresolved_clock_blocks_even_when_date_order_is_not_applicable(clock):
    problems = time_gate_problems(_verdict(clock, "NOT_APPLICABLE"), OPEN)
    assert any(f"clock is {clock}" in p for p in problems)


def test_only_a_24h_clock_with_a_clean_verdict_passes():
    assert time_gate_problems(_verdict("24H", "NOT_APPLICABLE"), OPEN) == []
    assert time_gate_problems(_verdict("24H", "DAY_FIRST"), OPEN) == []
    assert time_gate_problems(_verdict("24H", "AMBIGUOUS"), OPEN)            # date order is judged separately
    assert time_gate_problems(_verdict("24H", problems=["release verdict is MIXED"]), OPEN) == ["release verdict is MIXED"]
    assert time_gate_problems(_verdict("24H"), GateResult(False, ["no rule"])) == ["no rule"]


def _v(order, **kw):
    v = _verdict("24H", order)
    v.update(kw)
    return v


def test_invalid_timestamps_always_block_even_if_the_verdict_has_no_problem_text():
    problems = time_gate_problems(_v("NOT_APPLICABLE", invalid_timestamps_total=3), OPEN)
    assert any("3 invalid timestamp" in p for p in problems)
    assert time_gate_problems(_verdict("INVALID"), OPEN)                      # an INVALID clock blocks


def test_ambiguous_slash_order_blocks_unless_a_proven_rule_settles_it():
    rule = TimestampRule(dayfirst=True, clock="24h")
    assert time_gate_problems(_v("AMBIGUOUS"), OPEN)
    assert time_gate_problems(_v("AMBIGUOUS"), GateResult(False, [], rule)) != []         # rule not proven: still blocked
    assert time_gate_problems(_v("AMBIGUOUS"), GateResult(True, [], rule)) == []           # explicit and proven decision
    assert time_gate_problems(_v("CONFLICT"), GateResult(True, [], rule))                  # conflict always blocks
    assert time_gate_problems(_v("UNKNOWN"), GateResult(True, [], rule))


def test_rule_that_contradicts_hard_evidence_blocks():
    wrong = GateResult(True, [], TimestampRule(dayfirst=False, clock="24h"))
    right = GateResult(True, [], TimestampRule(dayfirst=True, clock="24h"))
    assert any("hard evidence" in p for p in time_gate_problems(_v("DAY_FIRST"), wrong))
    assert time_gate_problems(_v("DAY_FIRST"), right) == []
