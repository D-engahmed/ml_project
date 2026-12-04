import copy

import pandas as pd
import pytest

from nids_core.data import apply_timestamp_rule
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
    time_gate_notes,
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
    lambda s: s["attacks"][0].pop("day"),
    lambda s: s["attacks"][0].update(day="Fryday"),
    lambda s: s["attacks"][0].update(day="friday"),
    lambda s: s["attacks"][0].update(day=""),
    lambda s: s["attacks"][0].update(day=5),
    lambda s: s.update(attacks=[]),
    lambda s: s.pop("attacks"),
    lambda s: s["attacks"].append("not an object"),
    # wrong TYPES must be ScheduleError, never TypeError/AttributeError later in the inspection
    lambda s: s["attacks"][0].update(start=1556),
    lambda s: s["attacks"][0].update(end=["16:16"]),
    lambda s: s["attacks"][0].update(start=15.56),
    lambda s: s["attacks"][0].update(start="15:56\n"),
    lambda s: s["attacks"][0].update(page_name=5),
    lambda s: s["attacks"][0].update(source_text=["15:56 - 16:16"]),
    lambda s: s["attacks"][0].update(kind=["window"]),
    lambda s: s["attacks"][0].update(kind=True),
    lambda s: s["attacks"][0].update(dataset_label_prefix=5),
    lambda s: s["attacks"][0].update(dataset_label_prefix="   "),
    lambda s: s["attacks"][0].update(dataset_label_prefix="---"),       # normalises to '' and would match every label
    lambda s: s["attacks"][0].update(day=["Friday"]),
])
def test_schedule_validation_rejects_bad_files(mutate):
    s = copy.deepcopy(load_schedule())
    mutate(s)
    with pytest.raises(ScheduleError):
        validate_schedule(s)


@pytest.mark.parametrize("bad", [[], "schedule", None, 5])
def test_schedule_that_is_not_a_json_object_is_a_schedule_error(bad):
    with pytest.raises(ScheduleError):
        validate_schedule(bad)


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


# ---- capability / canary gate ------------------------------------------------------------------------
class Honest:
    def apply_timestamp_rule(self, values, rule):
        return apply_timestamp_rule(values, rule)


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


def test_12h_repair_canary_proves_afternoon_shift_and_morning_identity():
    rule = {"dayfirst": True, "clock": "12h_repair", "pm_before_hour": 8}
    r = gate(Honest(), timestamp=rule)
    assert r.is_open and r.rule.clock == "12h_repair"
    assert not gate(IgnoresRule(), timestamp=rule).is_open
RULE_12H = {"dayfirst": True, "clock": "12h_repair", "pm_before_hour": 8}


class Repairs12h:
    """A consumer that really applies the rule (the production one)."""
    def apply_timestamp_rule(self, values, rule):
        from nids_core.data import apply_timestamp_rule
        return apply_timestamp_rule(values, rule)


class IgnoresRepair:
    """Takes the hours as written: right for 24h, wrong for a 12-hour clock."""
    def apply_timestamp_rule(self, values, rule):
        return pd.to_datetime(values, dayfirst=rule.dayfirst, format="mixed")


def test_12h_repair_gate_opens_only_for_a_consumer_that_repairs():
    assert gate(Repairs12h(), timestamp=RULE_12H).is_open
    assert gate(Repairs12h(), timestamp={**RULE_12H, "dayfirst": False}).is_open
    assert gate(Repairs12h(), timestamp={**RULE_12H, "pm_before_hour": 9}).is_open
    r = gate(IgnoresRepair(), timestamp=RULE_12H)
    assert not r.is_open and "!= expected" in r.reasons[0]
    assert not gate(Honest(), timestamp=RULE_12H).is_open          # Honest() proves 24h only


def test_12h_canary_follows_the_rules_own_boundary():
    from nids_core.datasets.timestamp_rule import canary_for
    values, expected = canary_for(TimestampRule(True, "12h_repair", 9))
    got = dict(zip(values, expected))
    assert got["3/7/2017 8:05"] == "2017-07-03 20:05:00" and got["3/7/2017 9:05"] == "2017-07-03 09:05:00"
    assert got["3/7/2017 12:05"] == "2017-07-03 12:05:00" and got["3/7/2017 0:05"] == "NaT" and got["3/7/2017 13:05"] == "NaT"


def test_a_repair_that_rewrites_impossible_hours_is_caught():
    class Wraps:                                                   # maps hour 13 and 0 into the 12-hour range instead of rejecting
        def apply_timestamp_rule(self, values, rule):
            from nids_core.data import apply_timestamp_rule
            fixed = values.str.replace(" 13:", " 1:", regex=False).str.replace(" 0:", " 12:", regex=False)
            return apply_timestamp_rule(fixed, rule)
    assert not gate(Wraps(), timestamp=RULE_12H).is_open


def test_iso_files_also_need_a_declared_clock_convention():
    """ISO settles day/month order, not 12-hour vs 24-hour: a schedule match cannot stand in for the declaration."""
    r = evaluate_timestamp_gate({}, None, ["iso", "iso"])
    assert not r.is_open and "declared clock convention" in r.reasons[0] and "schedule match cannot" in r.reasons[0]
    assert not evaluate_timestamp_gate({"dataset": {"timestamp": {}}}, None, ["iso"]).is_open
    for ts in ({"clock": "24h"}, {"dayfirst": True, "clock": "24h"}, {"dayfirst": False, "clock": "24h"}):
        r = evaluate_timestamp_gate({"dataset": {"timestamp": ts}}, None, ["iso"])
        assert r.is_open and r.rule.clock == "24h"
    assert not evaluate_timestamp_gate({"dataset": {"timestamp": {"clock": "12h_repair", "pm_before_hour": 8}}}, None, ["iso"]).is_open


def test_unknown_mixed_or_empty_formats_close_the_gate_even_with_a_rule():
    profile = {"dataset": {"timestamp": GOOD}}
    assert not evaluate_timestamp_gate(profile, Honest(), ["iso", "slash"]).is_open
    assert not evaluate_timestamp_gate(profile, Honest(), ["iso", None]).is_open
    assert not evaluate_timestamp_gate(profile, Honest(), ["unknown"]).is_open
    assert not evaluate_timestamp_gate(profile, Honest(), []).is_open


def test_slash_dates_need_dayfirst_in_the_rule():
    r = gate(Honest(), timestamp={"clock": "24h"})
    assert not r.is_open and "dayfirst" in r.reasons[0]


def test_real_loader_consumes_the_shipped_profiles_rule():
    import nids_core.data as data
    cfg = load_dataset_config("cic_ids2017")
    assert cfg["dataset"]["timestamp"] == {"dayfirst": True, "clock": "12h_repair", "pm_before_hour": 8}
    r = evaluate_timestamp_gate(cfg, data, ["slash"])
    assert r.is_open and r.rule.clock == "12h_repair"
    assert not evaluate_timestamp_gate(cfg, data, ["iso"]).is_open

    assert r.is_open and r.rule == TimestampRule(dayfirst=True, clock="12h_repair", pm_before_hour=8)
    assert not evaluate_timestamp_gate(cfg, data, ["iso"]).is_open           # the declaration is for the ORIGINAL (slash, 12-hour) release
    legacy = {"dataset": {"timestamp_format": "native"}}
    assert not evaluate_timestamp_gate(legacy, data, ["slash"]).is_open       # the dead legacy key opens nothing


# ---- clock is judged on its own, also for ISO dates ----------------------------------------------------
def _verdict(clock="24H_PLAUSIBLE", order="NOT_APPLICABLE", problems=()):
    return {"problems": list(problems), "clock_status": clock, "clock": f"clock {clock}",
            "date_order_status": order, "date_order": f"order {order}"}


OPEN = GateResult(True, [])                                              # open but with no declared rule attached
DECLARED = GateResult(True, [], TimestampRule(dayfirst=None, clock="24h"))     # a declared, valid 24h rule
DECLARED_12H = GateResult(True, [], TimestampRule(dayfirst=None, clock="12h_repair", pm_before_hour=8))


@pytest.mark.parametrize("clock", ["12H_SUSPECTED", "CONFLICT"])
def test_contradicted_clock_blocks_even_when_date_order_is_not_applicable(clock):
    problems = time_gate_problems(_verdict(clock, "NOT_APPLICABLE"), OPEN)
    assert any(f"clock is {clock}" in p for p in problems)


def test_schedule_plausibility_alone_never_opens_the_clock_gate():
    """24H_PLAUSIBLE is evidence from an approximate, unverified schedule with no time zone: not a convention."""
    problems = time_gate_problems(_verdict("24H_PLAUSIBLE"), OPEN)
    assert any("clock convention is not established" in p and "not authoritative" in p for p in problems)
    assert any("clock convention is not established" in p for p in time_gate_problems(_verdict("24H_PLAUSIBLE"), GateResult(False, ["no rule"])))


def test_declared_rule_with_nothing_contradicting_it_is_the_only_way_through():
    assert time_gate_problems(_verdict("24H_PLAUSIBLE"), DECLARED) == []
    assert time_gate_problems(_verdict("24H_PLAUSIBLE", "DAY_FIRST"), DECLARED) == []
    assert time_gate_problems(_verdict("24H_PLAUSIBLE", problems=["release verdict is MIXED"]), DECLARED) == ["release verdict is MIXED"]


@pytest.mark.parametrize("clock", ["12H_SUSPECTED", "CONFLICT", "INVALID"])
def test_a_declared_rule_cannot_override_contradictory_evidence(clock):
    assert any(f"clock is {clock}" in p for p in time_gate_problems(_verdict(clock), DECLARED))


def test_inconclusive_schedule_evidence_is_not_a_veto_against_a_declared_24h_clock():
    """UNDETERMINED = no mapped afternoon label, wrong weekday, partial, offset or approximate-window mismatch."""
    v = _verdict("UNDETERMINED")
    v["clock_evidence_by_label"] = {"DDoS": {"verdict": "WRONG_WEEKDAY"}}
    assert time_gate_problems(v, DECLARED) == []
    notes = time_gate_notes(v)                                         # reported, never hidden
    assert any("neither supports nor contradicts" in n for n in notes) and any("WRONG_WEEKDAY" in n for n in notes)
    assert time_gate_notes(_verdict("24H_PLAUSIBLE")) == []


def test_inconclusive_evidence_never_establishes_the_convention_either():
    """The veto-only policy must not turn into 'no evidence, no problem': without a declaration the gate stays closed."""
    for gate_ in (OPEN, GateResult(False, ["no rule"])):
        assert any("clock convention is not established" in p for p in time_gate_problems(_verdict("UNDETERMINED"), gate_))
    repair = GateResult(True, [], TimestampRule(dayfirst=None, clock="12h_repair", pm_before_hour=8))
    assert any("requires 12H_SUSPECTED" in p for p in time_gate_problems(_verdict("UNDETERMINED"), repair))

    for st in ("UNDETERMINED", "24H_PLAUSIBLE", "12H_SUSPECTED"):
        assert not any("clock convention" in p for p in time_gate_problems(_verdict(st), DECLARED_12H))
 


def test_declared_rule_still_needs_the_loader_canary_where_a_loader_must_apply_it():
    """Slash dates: the rule has to be APPLIED by the loader (canary), however inconclusive the schedule evidence is.
    ISO dates with only `clock: 24h` have nothing to apply, so no canary is relevant there (D-006)."""
    closed = gate(NoMethod(), formats=("slash",), timestamp=GOOD)
    assert not closed.is_open and time_gate_problems(_verdict("UNDETERMINED", "DAY_FIRST"), closed)
    assert not gate(IgnoresRule(), formats=("slash",), timestamp=GOOD).is_open
    opened = gate(Honest(), formats=("slash",), timestamp=GOOD)
    assert opened.is_open and time_gate_problems(_verdict("UNDETERMINED", "DAY_FIRST"), opened) == []


def test_missing_or_unknown_clock_status_blocks():
    assert any("missing or unrecognised" in p for p in time_gate_problems(_verdict(None), DECLARED))


def test_a_12h_repair_declaration_does_not_open_the_gate_without_12h_evidence():
    rule = TimestampRule(dayfirst=True, clock="12h_repair", pm_before_hour=8)
    verdict = _verdict("24H_PLAUSIBLE", "DAY_FIRST")
    verdict.update(min_hour_token_overall=1, max_hour_token_overall=12)
    assert any("requires 12H_SUSPECTED" in p for p in time_gate_problems(verdict, GateResult(True, [], rule)))


def test_12h_suspected_is_accepted_only_with_canary_proven_repair_and_1_to_12_hours():
    rule = TimestampRule(dayfirst=True, clock="12h_repair", pm_before_hour=8)
    gate_result = GateResult(True, [], rule)
    verdict = _verdict("12H_SUSPECTED", "DAY_FIRST")
    verdict.update(min_hour_token_overall=1, max_hour_token_overall=12)
    assert time_gate_problems(verdict, gate_result) == []
    verdict["max_hour_token_overall"] = 13
    assert any("maximum hour is 13" in p for p in time_gate_problems(verdict, gate_result))
def test_12h_repair_is_consistent_with_12h_suspected_and_contradicted_by_24h_plausible():
    assert time_gate_problems(_verdict("12H_SUSPECTED"), DECLARED)                             # still a veto against a declared 24h
    assert time_gate_problems(_verdict("12H_SUSPECTED"), DECLARED_12H) == []                   # the expected evidence for 12h_repair
    p = time_gate_problems(_verdict("24H_PLAUSIBLE"), DECLARED_12H)
    assert len(p) == 1 and "repairs a 12-hour clock" in p[0]                                    # repairing 24h hours would corrupt them
    assert time_gate_problems(_verdict("UNDETERMINED"), DECLARED_12H) == []                    # inconclusive: a note, not a block
    for hard in ("INVALID", "CONFLICT"):
        assert time_gate_problems(_verdict(hard), DECLARED_12H)                                # real contradictions still block
    assert time_gate_problems({**_verdict("12H_SUSPECTED"), "max_hour_token_overall": 15}, DECLARED_12H)   # hour 15 is not a 12-hour value
    assert time_gate_problems({**_verdict("12H_SUSPECTED"), "max_hour_token_overall": 12}, DECLARED_12H) == []


def test_notes_say_what_the_12h_agreement_cannot_confirm():
    notes = time_gate_notes(_verdict("12H_SUSPECTED"), DECLARED_12H)
    assert any("cannot confirm that boundary" in n and "pm_before_hour=8" in n for n in notes)
    assert time_gate_notes(_verdict("12H_SUSPECTED")) == []
    assert time_gate_notes({**_verdict("24H_PLAUSIBLE"), "row_loss_waived": ["file: 5 blank"]}) == ["file: 5 blank"]


def _v(order, **kw):
    v = _verdict("24H_PLAUSIBLE", order)
    v.update(kw)
    return v


def test_invalid_timestamps_always_block_even_if_the_verdict_has_no_problem_text():
    problems = time_gate_problems(_v("NOT_APPLICABLE", invalid_timestamps_total=3), DECLARED)
    assert any("3 invalid timestamp" in p for p in problems)
    assert time_gate_problems(_verdict("INVALID"), OPEN)                      # an INVALID clock blocks


def test_ambiguous_slash_order_blocks_unless_a_proven_rule_settles_it():
    rule = TimestampRule(dayfirst=True, clock="24h")
    assert time_gate_problems(_v("AMBIGUOUS"), DECLARED)                         # a clock-only rule (dayfirst omitted) does not settle slash order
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
