from __future__ import annotations

import json

import pytest

from tycho.harness.cost_report import (
    CostReportError,
    classify_events,
    game_cost_report,
    retained_step_costs,
    run_cost_report,
    trace_accounting,
)
from tycho.serving.pricing import usage_cost_usd

MODEL = "claude-opus-4-8"
U = {"tokens_in": 1000, "tokens_out": 100, "cache_read": 4000, "cache_write": 200}
C = usage_cost_usd(U, MODEL)


def _times(n: int) -> dict:
    return {key: n * value for key, value in U.items()}


def _call(call_type: str = "freeform", model: str = MODEL) -> dict:
    return {"call_type": call_type, "model": model, **U}


def _step(action="ACTION1", *, calls=(), total=None, n_calls=None, level=0, extra=None) -> dict:
    reasoning = {"llm_calls": list(calls)}
    if total is not None:
        reasoning["token_stats"] = _times(total)
        reasoning["calls"] = total if n_calls is None else n_calls
    reasoning.update(extra or {})
    return {"action": action, "levels_completed": level, "reasoning": reasoning}


def _hollow(action="ACTION1", level=0) -> dict:
    return {"action": action, "levels_completed": level, "reasoning": None}


def _finished(call_type="freeform", cost=C) -> dict:
    return {"type": "llm_finished", "call_type": call_type, "model": MODEL, "usage": dict(U),
            "cost_usd": cost}


def _meter(n: int, model: str = MODEL) -> dict:
    return {"model": model, "usage": _times(n), "cost_usd": n * usage_cost_usd(U, model),
            "price_schedule": "public-list-2026-07-13"}


def _resumed_record() -> tuple[dict, list[dict]]:
    """Two decisions (2 calls each) committed, 3 calls discarded by an interruption, then the
    resumed worker replays both steps without logs and plays a third (2 calls) plus a reflection."""
    record = {
        "game_id": "aa11-0000",
        "inference_budget": _meter(7),
        "trace": [
            _hollow(), _hollow(),
            _step(calls=[_call(), _call()], total=6,
                  extra={"terminal_meta_reflection": {"status": "recorded"}}),
        ],
    }
    events = [
        {"type": "worker_started", "resume": False, "action_count": 0},
        _finished(), _finished(), {"type": "action_committed", "action_count": 1},
        _finished(), _finished(), {"type": "action_committed", "action_count": 2},
        _finished(), _finished(), {"type": "llm_failed", "call_type": "freeform"}, _finished(),
        {"type": "worker_started", "resume": True, "action_count": 2},
        _finished(), _finished(), {"type": "action_committed", "action_count": 3},
        _finished("terminal_meta_reflection"),
    ]
    return record, events


def test_retained_cost_is_the_meter_not_the_trace_sum_and_overhead_is_separate() -> None:
    record, events = _resumed_record()
    report = game_cost_report(record, events=events)

    assert report["retained"]["source"] == "meter"
    assert report["retained"]["exact"] is True
    assert report["retained"]["calls"] == 6
    assert report["retained"]["cost_usd"] == pytest.approx(6 * C)
    assert report["sources"]["trace_sum"]["cost_usd"] == pytest.approx(2 * C)
    assert report["sources"]["meter"]["cost_usd"] == pytest.approx(7 * C)
    assert report["sources"]["event_log"]["cost_usd"] == pytest.approx(10 * C)
    assert report["sources"]["trace_counters"]["cost_usd"] == pytest.approx(6 * C)
    assert report["excluded"]["by_call_type"]["terminal_meta_reflection"]["calls"] == 1
    assert report["excluded"]["cost_usd"] == pytest.approx(C)
    overhead = report["interruption_overhead"]
    assert overhead["measurable"] and overhead["source"] == "event_log_minus_meter"
    assert overhead["calls"] == 3 and overhead["failed_calls"] == 1 and overhead["resumes"] == 1
    assert overhead["cost_usd"] == pytest.approx(3 * C)
    assert report["trace"]["steps_in_counter_gaps"] == 2
    assert len(report["discrepancies"]) == 1 and "trace sum is" in report["discrepancies"][0]


def test_call_type_exclusions_are_configurable() -> None:
    record, events = _resumed_record()
    report = game_cost_report(record, events=events, excluded_call_types=())

    assert report["excluded"]["calls"] == 0
    assert report["retained"]["cost_usd"] == pytest.approx(7 * C)
    assert report["retained"]["calls"] == 7 and report["retained"]["calls_source"] == "event_log_retained"


def test_call_count_comes_from_the_event_log_when_the_last_steps_carry_no_counters() -> None:
    record, events = _resumed_record()
    record["trace"].append(_hollow())          # e.g. a queued action replayed without reasoning
    events.insert(-1, {"type": "action_committed", "action_count": 4})
    report = game_cost_report(record, events=events)

    assert report["retained"]["calls"] == 6
    assert report["retained"]["calls_source"] == "event_log_retained"
    assert report["retained"]["cost_usd"] == pytest.approx(6 * C)


def test_reflection_is_excluded_without_an_event_log_from_the_meter_tail() -> None:
    record, _ = _resumed_record()
    report = game_cost_report(record)

    assert report["excluded"]["source"] == "meter_minus_last_step_counters"
    assert report["retained"]["cost_usd"] == pytest.approx(6 * C)
    assert report["interruption_overhead"]["measurable"] is False
    assert report["interruption_overhead"]["cost_usd"] is None


def test_recorded_accounting_takes_precedence_over_derivation() -> None:
    record, events = _resumed_record()
    record["cost_accounting"] = {
        "retained_calls": 7,
        "post_game_calls": {"terminal_meta_reflection": {"calls": 1, "usage": dict(U)}},
        "interruption_overhead": {"calls": 3, "usage": _times(3), "resumes": 1},
    }
    report = game_cost_report(record, events=events)

    assert report["interruption_overhead"]["source"] == "recorded"
    assert report["interruption_overhead"]["cost_usd"] == pytest.approx(3 * C)
    assert report["excluded"]["source"] == "record"
    assert report["retained"]["calls"] == 6 and report["retained"]["calls_source"] == "record"


def test_incomplete_event_log_makes_overhead_unmeasurable_instead_of_negative() -> None:
    record, events = _resumed_record()
    report = game_cost_report(record, events=events[-4:])

    assert report["interruption_overhead"]["measurable"] is False
    assert any("event log is incomplete" in item for item in report["discrepancies"])
    assert report["retained"]["cost_usd"] == pytest.approx(6 * C)  # the reflection is still seen


def test_records_without_meter_use_cumulative_counters() -> None:
    record = {"game_id": "bb22-0000", "trace": [
        _step(calls=[_call()], total=1), _hollow(), _hollow("RESET"),
        _step(calls=[_call()], total=5), _step(total=5),
    ]}
    report = game_cost_report(record)

    assert report["retained"]["source"] == "trace_counters"
    assert report["retained"]["exact"] is True
    assert report["retained"]["cost_usd"] == pytest.approx(5 * C)
    assert report["retained"]["calls"] == 5
    assert report["sources"]["trace_sum"]["calls"] == 2
    assert report["trace"]["steps_in_counter_gaps"] == 1       # the RESET is a harness control
    assert report["trace"]["unlogged_counter_calls"] == 3
    assert report["trace"]["unlogged_counter_cost_usd"] == pytest.approx(3 * C)
    assert report["interruption_overhead"]["measurable"] is False


def test_actor_only_counters_add_logged_builder_calls_and_estimate_the_unlogged_ones() -> None:
    builder = [_call("builder")] * 4
    record = {"game_id": "cc33-0000", "trace": [
        # counters move by the actor call only: the builder is not in them
        _step(calls=[_call(), *builder], total=1, n_calls=5),
        _step(calls=[_call()], total=2, n_calls=6),
        _hollow(), _hollow(),
        # gap: 2 actor calls unlogged (counter 2 -> 5 with one logged), 8 further calls unlogged
        _step(calls=[_call()], total=5, n_calls=17),
    ]}
    report = game_cost_report(record)
    retained = report["retained"]

    assert report["trace"]["counter_coverage"] == "actor_only"
    assert retained["source"] == "trace_counters+logged_builder_calls"
    assert retained["exact"] is False
    assert retained["cost_usd_lower"] == pytest.approx(9 * C)        # 5 actor + 4 logged builder
    estimate = retained["unlogged_builder_estimate"]
    assert estimate["unlogged_calls"] == 10
    assert estimate["calls"] == pytest.approx(8.0)                    # 10 unlogged - 2 actor calls
    assert retained["cost_usd"] == pytest.approx(17 * C)
    assert retained["cost_usd_upper"] == pytest.approx(19 * C)
    assert retained["calls"] == 17
    assert "actor calls only" in report["sources"]["trace_counters"]["covers"]


def test_counters_that_include_builder_calls_are_detected() -> None:
    record = {"game_id": "dd44-0000", "trace": [
        _step(calls=[_call(), _call("builder")], total=2), _step(calls=[_call()], total=3),
    ]}
    report = game_cost_report(record)

    assert report["trace"]["counter_coverage"] == "all_calls"
    assert report["retained"]["cost_usd"] == pytest.approx(3 * C)
    assert report["discrepancies"] == []


def test_trace_sum_is_only_a_flagged_lower_bound_of_last_resort() -> None:
    record = {"game_id": "ee55-0000", "trace": [_step(calls=[_call()]), _hollow()]}
    report = game_cost_report(record)

    assert report["retained"]["source"] == "trace_sum"
    assert report["retained"]["exact"] is False
    assert report["retained"]["cost_usd_upper"] is None


def test_unknown_or_missing_model_raises_instead_of_falling_back() -> None:
    with pytest.raises(CostReportError, match="names no model"):
        game_cost_report({"game_id": "x", "trace": [_hollow()]})
    with pytest.raises(CostReportError, match="no price row"):
        game_cost_report({"game_id": "x", "trace": [_step(calls=[_call(model="mystery-1")])]})
    with pytest.raises(CostReportError, match="differently priced"):
        game_cost_report({"game_id": "x", "trace": [
            _step(calls=[_call(), _call(model="gpt-5.6-terra")]),
        ]})
    # An explicit default prices a trace whose logs were all lost.
    report = game_cost_report({"game_id": "x", "trace": [_hollow()]}, default_model=MODEL)
    assert report["retained"]["cost_usd"] == 0.0


def test_model_row_decides_price_and_schedule() -> None:
    model = "claude-opus-5-5"
    record = {"game_id": "ff66-0000", "inference_budget": _meter(2, model),
              "trace": [_step(calls=[_call(model=model)] * 2, total=2)]}
    report = game_cost_report(record)

    assert report["price_row"] == "opus-5-5"
    assert report["price_schedule"] == "public-list-2026-11-14"
    assert report["retained"]["cost_usd"] == pytest.approx(2 * usage_cost_usd(U, model))
    assert any("stamped public-list-2026-07-13" in note for note in report["notes"])
    record["inference_budget"]["cost_usd"] = 99.0
    assert any("meter cost recorded" in item for item in game_cost_report(record)["discrepancies"])


def test_event_replay_splits_retained_and_discarded_calls() -> None:
    _, events = _resumed_record()
    classified = classify_events(events)

    assert classified["total"]["calls"] == 10
    assert classified["retained"]["calls"] == 7
    assert classified["discarded"]["calls"] == 3
    assert classified["after_last_action"]["by_call_type"]["terminal_meta_reflection"]["calls"] == 1
    assert classified["resumes"] == 1 and classified["resume_action_counts"] == [2]
    assert classified["failed_calls"] == 1


def test_step_costs_recover_gap_spend_at_either_end_of_the_gap() -> None:
    trace = [
        _step(calls=[_call()], total=1), _hollow(), _hollow(),
        _step(calls=[_call()], total=5), _step(calls=[_call()], total=6),
    ]
    late = retained_step_costs(trace)
    early = retained_step_costs(trace, gap_attribution="first")

    assert late == pytest.approx([C, 0, 0, 4 * C, C])
    assert early == pytest.approx([C, 3 * C, 0, C, C])
    assert sum(late) == pytest.approx(sum(early)) == pytest.approx(6 * C)
    assert trace_accounting(trace)["steps"][3]["source"] == "gap_total"


def test_run_report_reads_records_event_logs_and_sidecars(tmp_path) -> None:
    record, events = _resumed_record()
    (tmp_path / "game_aa11.json").write_text(json.dumps(record))
    status = tmp_path / "status" / "aa11"
    status.mkdir(parents=True)
    (status / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    clean = {"game_id": "bb22-0000", "inference_budget": _meter(1),
             "trace": [_step(calls=[_call()], total=1)]}
    (tmp_path / "game_bb22.json").write_text(json.dumps(clean))

    report = run_cost_report(tmp_path)
    totals = report["totals"]

    assert set(report["per_game"]) == {"aa11", "bb22"}
    assert totals["retained_cost_usd"] == pytest.approx(7 * C)
    assert totals["retained_calls"] == 7
    assert totals["excluded_calls"] == 1
    assert totals["interruption_overhead_cost_usd"] == pytest.approx(3 * C)
    assert totals["interruption_overhead_unmeasured_games"] == ["bb22"]
    assert totals["trace_sum_cost_usd"] == pytest.approx(3 * C)
    assert totals["price_schedules"] == ["public-list-2026-07-13"]
    with pytest.raises(CostReportError):
        run_cost_report(tmp_path, games=["zz99"])
