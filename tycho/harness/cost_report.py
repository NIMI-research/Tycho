"""Canonical cost accounting for Tycho game records.

Two quantities are kept apart everywhere:

* **Retained-trajectory cost** -- the model calls that produced the steps kept in the final
  trajectory. This is the reported cost and call count. Its source is the cumulative meter that
  exact resume restores from the committed checkpoint (``inference_budget.usage`` in the record, or
  the cumulative ``reasoning.token_stats`` counters of the last trace step for records that
  predate the meter). It is never the sum of the per-step call logs: a step replayed from a
  checkpoint keeps its action but not its call log, so the trace sum is only a lower bound.
* **Interruption overhead** -- calls made after the last committed checkpoint whose decision was
  discarded by an interruption and issued again after the resume. It is recorded separately and is
  part of neither the reported cost nor the per-game cost and call caps. For records without an
  explicit overhead entry it is ``event-log total - meter``.

Post-game calls whose type is in ``excluded_call_types`` (the terminal meta-reflection by default)
are in the meter but are removed from the reported cost.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

from tycho.serving.pricing import USAGE_KEYS, price_for, price_row_for, price_schedule_for

DEFAULT_EXCLUDED_CALL_TYPES = ("terminal_meta_reflection",)
BUILDER_CALL_TYPE = "builder"
COST_REPORT_SCHEMA = 1
_COST_TOLERANCE_USD = 1e-6


class CostReportError(ValueError):
    """A record cannot be priced or accounted for without guessing."""


# ---- small usage helpers ---------------------------------------------------------------------

def _zero() -> dict[str, int]:
    return {key: 0 for key in USAGE_KEYS}


def _usage(raw) -> dict[str, int]:
    raw = raw if isinstance(raw, dict) else {}
    return {key: int(raw.get(key) or 0) for key in USAGE_KEYS}


def _add(left: dict, right: dict) -> dict[str, int]:
    return {key: int(left.get(key) or 0) + int(right.get(key) or 0) for key in USAGE_KEYS}


def _diff(left: dict, right: dict) -> dict[str, int]:
    return {key: int(left.get(key) or 0) - int(right.get(key) or 0) for key in USAGE_KEYS}


def _clamp(usage: dict) -> dict[str, int]:
    return {key: max(0, int(usage.get(key) or 0)) for key in USAGE_KEYS}


def _any_negative(usage: dict) -> bool:
    return any(int(usage.get(key) or 0) < 0 for key in USAGE_KEYS)


def price_row(model: str) -> tuple[float, float, float, float]:
    """Return the rate vector for ``model``; raise instead of falling back to another model."""

    if not model:
        raise CostReportError("cannot price usage: the record names no model")
    rates = price_for(model)
    if rates is None:
        raise CostReportError(f"cannot price usage: no price row for model {model!r}")
    return rates


def usage_cost(usage: dict, rates: tuple[float, float, float, float]) -> float:
    return sum(int(usage.get(key) or 0) / 1_000_000 * rate for key, rate in zip(USAGE_KEYS, rates))


def _bucket(calls: int = 0, usage: Optional[dict] = None) -> dict:
    return {"calls": int(calls), "usage": _usage(usage)}


def _priced(bucket: dict, rates) -> dict:
    return {**bucket, "cost_usd": usage_cost(bucket["usage"], rates)}


# ---- model and meter -------------------------------------------------------------------------

def record_model(record: dict, default_model: str = "") -> str:
    """The single model a record is priced with: the meter's, else the trace's, else the default."""

    budget = record.get("inference_budget")
    if isinstance(budget, dict) and budget.get("model"):
        return str(budget["model"])
    models: Counter[str] = Counter()
    for step in record.get("trace") or []:
        reasoning = step.get("reasoning") if isinstance(step, dict) else None
        for call in (reasoning or {}).get("llm_calls") or []:
            if isinstance(call, dict) and call.get("model"):
                models[str(call["model"])] += 1
    if len({price_row_for(model) for model in models}) > 1:
        raise CostReportError(
            f"{record.get('game_id')}: trace mixes differently priced models {sorted(models)}"
        )
    if models:
        return models.most_common(1)[0][0]
    if default_model:
        return str(default_model)
    raise CostReportError(f"{record.get('game_id')}: record names no model and none was supplied")


def record_meter(record: dict) -> Optional[dict]:
    """The agent's cumulative usage meter, if the record carries one.

    Post hoc capped records store a budget summary without ``usage``; that is not a meter.
    """

    budget = record.get("inference_budget")
    if not isinstance(budget, dict) or not isinstance(budget.get("usage"), dict):
        return None
    if not all(key in budget["usage"] for key in USAGE_KEYS):
        return None
    return {
        "usage": _usage(budget["usage"]),
        "recorded_cost_usd": budget.get("cost_usd"),
        "price_schedule": budget.get("price_schedule"),
    }


# ---- trace -----------------------------------------------------------------------------------

def _step_calls(step: dict) -> list[dict]:
    reasoning = step.get("reasoning") if isinstance(step, dict) else None
    if not isinstance(reasoning, dict):
        return []
    return [call for call in reasoning.get("llm_calls") or [] if isinstance(call, dict)]


def _step_counters(step: dict) -> tuple[Optional[dict], Optional[int]]:
    reasoning = step.get("reasoning") if isinstance(step, dict) else None
    if not isinstance(reasoning, dict) or not isinstance(reasoning.get("token_stats"), dict):
        return None, None
    stats = reasoning["token_stats"]
    if not all(key in stats for key in USAGE_KEYS):
        return None, None
    calls = reasoning.get("calls")
    return _usage(stats), (int(calls) if isinstance(calls, (int, float)) else None)


def _is_harness_control(step: dict) -> bool:
    """An automatic RESET after GAME_OVER is issued by the harness without any model call."""

    return str(step.get("action") or "") == "RESET" and not step.get("reasoning")


def trace_accounting(
    trace: list,
    *,
    gap_attribution: str = "recovery",
    counter_coverage: Optional[str] = None,
) -> dict:
    """Per-step retained usage reconstructed from cumulative counters and call logs.

    Each step with cumulative ``token_stats`` contributes the counter delta since the previous
    such step. A run of steps without counters (replayed after a resume) is a *gap*: its calls
    are known only in total, as the delta at the step where the counters reappear. That total is
    attributed to the recovery step (``gap_attribution="recovery"``, the latest the spend can
    have happened) or to the first step of the gap (``"first"``, the earliest).

    Records written before builder usage was merged into the actor's counters have actor-only
    counters. This is detected from steps whose logs are complete; logged builder calls are then
    added on top of the counter delta, and builder calls on steps without logs are unknown.
    ``counter_coverage`` ("all_calls" or "actor_only") overrides the detection, for a caller that
    knows it from the other games of the same run.
    """

    if gap_attribution not in ("recovery", "first"):
        raise ValueError("gap_attribution must be 'recovery' or 'first'")
    logged_all: list[dict] = []
    logged_builder: list[dict] = []
    logged_calls: list[int] = []
    logged_builder_calls: list[int] = []
    counters: list[Optional[dict]] = []
    call_counters: list[Optional[int]] = []
    by_type: dict[str, dict] = {}
    for step in trace:
        total, builder, n_calls, n_builder = _zero(), _zero(), 0, 0
        for call in _step_calls(step):
            usage = _usage(call)
            total = _add(total, usage)
            n_calls += 1
            call_type = str(call.get("call_type") or "llm")
            entry = by_type.setdefault(call_type, _bucket())
            entry["calls"] += 1
            entry["usage"] = _add(entry["usage"], usage)
            if call_type == BUILDER_CALL_TYPE:
                builder = _add(builder, usage)
                n_builder += 1
        logged_all.append(total)
        logged_builder.append(builder)
        logged_calls.append(n_calls)
        logged_builder_calls.append(n_builder)
        stats, calls = _step_counters(step)
        counters.append(stats)
        call_counters.append(calls)

    # Does the cumulative counter include builder usage? Decide on gap-free steps with builder calls.
    votes: Counter[str] = Counter()
    weak_votes: Counter[str] = Counter()
    previous = _zero()
    previous_index = -1
    for index, stats in enumerate(counters):
        if stats is None:
            continue
        if logged_builder_calls[index]:
            delta = _diff(stats, previous)
            if previous_index == index - 1:
                if delta == logged_all[index]:
                    votes["all_calls"] += 1
                elif delta == _diff(logged_all[index], logged_builder[index]):
                    votes["actor_only"] += 1
            elif _any_negative(_diff(delta, logged_all[index])) and not _any_negative(
                _diff(delta, _diff(logged_all[index], logged_builder[index]))
            ):
                # After a gap the delta only bounds the logs from above: a counter that moved by
                # less than the logged builder calls cannot contain them.
                weak_votes["actor_only"] += 1
        previous, previous_index = stats, index
    has_counters = any(stats is not None for stats in counters)
    coverage = None
    if counter_coverage is not None:
        if counter_coverage not in ("all_calls", "actor_only"):
            raise ValueError("counter_coverage must be 'all_calls' or 'actor_only'")
        coverage = counter_coverage if has_counters else None
    elif has_counters:
        if votes:
            coverage = "actor_only" if votes["actor_only"] > votes["all_calls"] else "all_calls"
        else:
            coverage = "actor_only" if weak_votes["actor_only"] else "all_calls"

    steps: list[dict] = []
    previous = _zero()
    previous_calls = 0
    gap: list[int] = []
    negative_deltas = 0
    without_log = 0
    gap_steps = 0
    unlogged_usage = _zero()      # counter-covered usage that no call log accounts for
    unlogged_calls = 0
    builder_unknown_steps = 0     # steps without logs whose builder spend the counters cannot see
    for index, step in enumerate(trace):
        stats = counters[index]
        uncovered = logged_builder[index] if coverage == "actor_only" else _zero()
        covered_logged = _diff(logged_all[index], uncovered)
        harness_control = _is_harness_control(step)
        if not logged_calls[index] and not harness_control:
            without_log += 1
        entry = {"usage": dict(logged_all[index]), "calls": logged_calls[index], "source": "call_log"}
        if stats is None:
            if has_counters and not harness_control:
                gap.append(index)
            steps.append(entry)
            continue
        delta = _diff(stats, previous)
        if _any_negative(delta):
            negative_deltas += 1
            delta = _clamp(delta)
        missing = _diff(delta, covered_logged)
        if _any_negative(missing):
            # The log holds more than the counter moved: keep the log for this step.
            missing = _clamp(missing)
            delta = _add(covered_logged, missing)
        entry = {"usage": _add(delta, uncovered), "calls": logged_calls[index], "source": "counters"}
        if call_counters[index] is not None:
            delta_calls = max(0, call_counters[index] - previous_calls)
            entry["calls"] = max(delta_calls, logged_calls[index])
            unlogged_calls += max(0, delta_calls - logged_calls[index])
            previous_calls = call_counters[index]
        if any(missing.values()):
            unlogged_usage = _add(unlogged_usage, missing)
        if gap:
            gap_steps += len(gap)
            if coverage == "actor_only":
                builder_unknown_steps += len(gap)
            if gap_attribution == "first" and any(missing.values()):
                target = steps[gap[0]]
                target["usage"] = _add(target["usage"], missing)
                target["source"] = "gap_total"
                moved_calls = max(0, entry["calls"] - logged_calls[index])
                target["calls"] += moved_calls
                entry["usage"] = _diff(entry["usage"], missing)
                entry["calls"] -= moved_calls
            elif any(missing.values()):
                entry["source"] = "gap_total"
            gap = []
        steps.append(entry)
        previous = stats
    trailing_gap = len(gap)

    last_index = max((i for i, stats in enumerate(counters) if stats is not None), default=None)
    counter_total = None
    if last_index is not None:
        counter_total = {
            "usage": dict(counters[last_index]),
            "calls": call_counters[last_index],
            "step_index": last_index,
            "coverage": coverage,
        }
    builder_total = _bucket(sum(logged_builder_calls))
    for usage in logged_builder:
        builder_total["usage"] = _add(builder_total["usage"], usage)
    trace_total = _bucket(sum(logged_calls))
    for usage in logged_all:
        trace_total["usage"] = _add(trace_total["usage"], usage)
    return {
        "steps": steps,
        "n_steps": len(trace),
        "steps_without_call_log": without_log,
        "gap_steps": gap_steps,
        "trailing_steps_without_counters": trailing_gap,
        "harness_control_steps": sum(1 for step in trace if _is_harness_control(step)),
        "reasoning_omitted_steps": sum(
            1 for step in trace
            if isinstance(step.get("reasoning"), dict)
            and step["reasoning"].get("resume_reasoning_omitted")
        ),
        "counter_coverage": coverage,
        "counter_total": counter_total,
        "trace_sum": trace_total,
        "trace_sum_by_call_type": by_type,
        "logged_builder": builder_total,
        "unlogged_counter_usage": unlogged_usage,
        "unlogged_counter_calls": unlogged_calls,
        "builder_unknown_steps": builder_unknown_steps,
        "negative_counter_deltas": negative_deltas,
    }


def retained_step_cost_details(
    trace: list,
    *,
    default_model: str = "",
    gap_attribution: str = "recovery",
    counter_coverage: Optional[str] = None,
) -> dict:
    """Retained-trajectory cost of each trace step, with what the figures cannot see.

    Steps with complete call logs cost exactly their logged calls. Spend on steps whose logs were
    lost at a resume is recovered from the cumulative counters (see ``trace_accounting``) and is
    known only in total per run of such steps (``steps_in_counter_gaps``): a cap replayed over
    these costs can cut up to one such run later than the live meter would have. With actor-only
    counters, builder calls on those steps are in no source (``builder_unknown_steps``); the costs
    are then a lower bound (``lower_bound``).
    """

    accounting = trace_accounting(
        trace, gap_attribution=gap_attribution, counter_coverage=counter_coverage
    )
    details = {
        "costs": [0.0] * len(trace),
        "lower_bound": bool(accounting["builder_unknown_steps"]),
        "builder_unknown_steps": int(accounting["builder_unknown_steps"]),
        "steps_in_counter_gaps": int(accounting["gap_steps"]),
    }
    if not accounting["trace_sum"]["calls"] and accounting["counter_total"] is None:
        return details  # nothing to price
    model = record_model({"trace": trace}, default_model)
    rates = price_row(model)
    details["costs"] = [usage_cost(step["usage"], rates) for step in accounting["steps"]]
    return details


def retained_step_costs(
    trace: list,
    *,
    default_model: str = "",
    gap_attribution: str = "recovery",
    counter_coverage: Optional[str] = None,
) -> list[float]:
    """Retained-trajectory cost of each trace step, for post-action budget replay
    (the ``costs`` of ``retained_step_cost_details``)."""

    return retained_step_cost_details(
        trace, default_model=default_model, gap_attribution=gap_attribution,
        counter_coverage=counter_coverage,
    )["costs"]


# ---- event log -------------------------------------------------------------------------------

def load_events(path: str | Path) -> Optional[list[dict]]:
    """Read the accounting-relevant events of one game's ``events.jsonl`` (``None`` if absent)."""

    target = Path(path)
    if not target.is_file():
        return None
    wanted = ('"llm_finished"', '"llm_failed"', '"worker_started"', '"action_committed"')
    events: list[dict] = []
    with target.open(encoding="utf-8") as handle:
        for line in handle:
            if not any(token in line for token in wanted):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
    return events


def classify_events(events: Iterable[dict]) -> dict:
    """Split finished calls into retained and discarded by replaying the commit/resume sequence.

    Calls become retained when the next action commits. Calls still pending when a worker starts
    again were made after the last checkpoint and are discarded. Calls pending at the end of the
    log (post-game calls, or a decision cut short by the final stop) stay in the record's meter.
    """

    def _empty() -> dict:
        return {**_bucket(), "event_cost_usd": 0.0, "by_call_type": {}}

    def _note(target: dict, event: dict) -> None:
        usage = _usage(event.get("usage"))
        cost = float(event.get("cost_usd") or 0.0)
        target["calls"] += 1
        target["usage"] = _add(target["usage"], usage)
        target["event_cost_usd"] += cost
        entry = target["by_call_type"].setdefault(
            str(event.get("call_type") or "llm"), {**_bucket(), "event_cost_usd": 0.0}
        )
        entry["calls"] += 1
        entry["usage"] = _add(entry["usage"], usage)
        entry["event_cost_usd"] += cost

    total, retained, discarded = _empty(), _empty(), _empty()
    pending: list[dict] = []
    failed = 0
    workers = 0
    resumes = 0
    resume_action_counts: list[int] = []
    models: Counter[str] = Counter()
    for event in events:
        kind = event.get("type")
        if kind == "llm_finished":
            _note(total, event)
            pending.append(event)
            if event.get("model"):
                models[str(event["model"])] += 1
        elif kind == "llm_failed":
            failed += 1
        elif kind == "action_committed":
            for item in pending:
                _note(retained, item)
            pending = []
        elif kind == "worker_started":
            workers += 1
            if workers > 1:
                resumes += 1
                resume_action_counts.append(int(event.get("action_count") or 0))
            for item in pending:
                _note(discarded, item)
            pending = []
    trailing = _empty()
    for item in pending:
        _note(retained, item)
        _note(trailing, item)
    return {
        "total": total,
        "retained": retained,
        "discarded": discarded,
        "after_last_action": trailing,
        "failed_calls": failed,
        "workers": workers,
        "resumes": resumes,
        "resume_action_counts": resume_action_counts,
        "models": dict(models),
    }


# ---- per-game report -------------------------------------------------------------------------

def _recorded_accounting(record: dict, spend: Optional[dict]) -> tuple[Optional[dict], Optional[dict]]:
    """Explicit overhead and exclusions written by the harness (new records only)."""

    accounting = record.get("cost_accounting") if isinstance(record.get("cost_accounting"), dict) else {}
    overhead = accounting.get("interruption_overhead")
    if not isinstance(overhead, dict) and isinstance(spend, dict):
        overhead = spend.get("interruption_overhead")
    excluded = accounting.get("post_game_calls")
    return (
        overhead if isinstance(overhead, dict) else None,
        excluded if isinstance(excluded, dict) else None,
    )


def _estimate_unlogged_builder(accounting: dict, rates) -> Optional[dict]:
    """Estimate builder spend on replayed steps when the counters are actor-only.

    The call counter covers builder calls, the token counters do not. The actor's unlogged tokens
    are converted to an actor call count at the game's logged tokens-per-actor-call; the rest of
    the unlogged calls are taken to be builder calls and priced at the game's logged cost per
    builder call. Lower bound: no unlogged builder call. Upper bound: every unlogged call was a
    builder call (in addition to the actor usage the counters already hold).
    """

    if accounting["counter_coverage"] != "actor_only" or not accounting["builder_unknown_steps"]:
        return None
    builder = accounting["logged_builder"]
    missing_calls = int(accounting["unlogged_counter_calls"])
    if not builder["calls"] or missing_calls <= 0:
        return {
            "method": "no logged builder calls or no unlogged calls; estimate is zero",
            "calls": 0, "cost_usd": 0.0, "cost_usd_lower": 0.0, "cost_usd_upper": 0.0,
        }
    actor_calls = accounting["trace_sum"]["calls"] - builder["calls"]
    actor_usage = _diff(accounting["trace_sum"]["usage"], builder["usage"])
    actor_cost_per_call = usage_cost(actor_usage, rates) / actor_calls if actor_calls else 0.0
    builder_cost_per_call = usage_cost(builder["usage"], rates) / builder["calls"]
    missing_actor_cost = usage_cost(accounting["unlogged_counter_usage"], rates)
    actor_missing_calls = (
        missing_actor_cost / actor_cost_per_call if actor_cost_per_call > 0 else float(missing_calls)
    )
    builder_calls = min(float(missing_calls), max(0.0, missing_calls - actor_missing_calls))
    return {
        "method": (
            "unlogged calls (call counter) minus actor calls implied by unlogged actor cost at "
            "the game's logged cost per actor call, priced at the game's logged cost per builder "
            "call"
        ),
        "unlogged_calls": missing_calls,
        "estimated_actor_calls": round(actor_missing_calls, 1),
        "calls": round(builder_calls, 1),
        "logged_builder_cost_per_call_usd": builder_cost_per_call,
        "cost_usd": builder_calls * builder_cost_per_call,
        "cost_usd_lower": 0.0,
        "cost_usd_upper": missing_calls * builder_cost_per_call,
    }


def game_cost_report(
    record: dict,
    *,
    events: Optional[Iterable[dict]] = None,
    spend: Optional[dict] = None,
    default_model: str = "",
    excluded_call_types: Iterable[str] = DEFAULT_EXCLUDED_CALL_TYPES,
    counter_coverage: Optional[str] = None,
) -> dict:
    """Retained-trajectory cost, interruption overhead, sources and discrepancies for one game."""

    excluded_types = tuple(excluded_call_types)
    model = record_model(record, default_model)
    rates = price_row(model)
    row_name = price_row_for(model) or "open-weight"
    trace = record.get("trace") or []
    accounting = trace_accounting(trace, counter_coverage=counter_coverage)
    meter = record_meter(record)
    classified = classify_events(events) if events is not None else None
    recorded_overhead, recorded_post_game = _recorded_accounting(record, spend)
    discrepancies: list[str] = []
    notes: list[str] = []

    # -- sources, all priced with the same row --
    trace_sum = _priced(accounting["trace_sum"], rates)
    counter_total = accounting["counter_total"]
    sources: dict = {
        "trace_sum": {**trace_sum, "by_call_type": {
            name: _priced(bucket, rates)
            for name, bucket in sorted(accounting["trace_sum_by_call_type"].items())
        }},
        "meter": None,
        "trace_counters": None,
        "event_log": None,
    }
    if meter is not None:
        meter_cost = usage_cost(meter["usage"], rates)
        sources["meter"] = {"usage": meter["usage"], "cost_usd": meter_cost,
                            "recorded_cost_usd": meter["recorded_cost_usd"]}
        recorded = meter["recorded_cost_usd"]
        if recorded is not None and abs(float(recorded) - meter_cost) > _COST_TOLERANCE_USD:
            discrepancies.append(
                f"meter cost recorded as {float(recorded):.6f} but its usage prices to "
                f"{meter_cost:.6f} under the {row_name} row"
            )
    if counter_total is not None:
        sources["trace_counters"] = {
            "usage": counter_total["usage"],
            "calls": counter_total["calls"],
            "cost_usd": usage_cost(counter_total["usage"], rates),
            "covers": (
                "actor calls only (builder calls are not in these counters)"
                if counter_total["coverage"] == "actor_only"
                else "all calls up to the last action (actor, builder, summaries)"
            ),
            "last_step_index": counter_total["step_index"],
        }
    if classified is not None:
        sources["event_log"] = {
            "calls": classified["total"]["calls"],
            "usage": classified["total"]["usage"],
            "cost_usd": usage_cost(classified["total"]["usage"], rates),
            "event_cost_usd": classified["total"]["event_cost_usd"],
            "retained": _priced(_bucket(classified["retained"]["calls"],
                                        classified["retained"]["usage"]), rates),
            "discarded": _priced(_bucket(classified["discarded"]["calls"],
                                         classified["discarded"]["usage"]), rates),
            "failed_calls": classified["failed_calls"],
            "workers": classified["workers"],
            "by_call_type": {
                name: _priced(_bucket(bucket["calls"], bucket["usage"]), rates)
                for name, bucket in sorted(classified["total"]["by_call_type"].items())
            },
        }
        if abs(classified["total"]["event_cost_usd"] - sources["event_log"]["cost_usd"]) \
                > max(_COST_TOLERANCE_USD, 1e-6 * classified["total"]["calls"]):
            discrepancies.append(
                "event-log per-call costs sum to "
                f"{classified['total']['event_cost_usd']:.6f} but the event usage prices to "
                f"{sources['event_log']['cost_usd']:.6f} under the {row_name} row"
            )

    # -- excluded post-game calls (in the meter, not in the reported cost) --
    excluded = {name: _bucket() for name in excluded_types}
    excluded_source = None
    if recorded_post_game is not None:
        excluded_source = "record"
        for name in excluded_types:
            entry = recorded_post_game.get(name)
            if isinstance(entry, dict):
                excluded[name] = _bucket(entry.get("calls") or 0, entry.get("usage"))
    elif classified is not None:
        excluded_source = "event_log"
        for name in excluded_types:
            entry = classified["retained"]["by_call_type"].get(name)
            if entry:
                excluded[name] = _bucket(entry["calls"], entry["usage"])
    elif meter is not None and counter_total is not None and trace \
            and counter_total["step_index"] == len(trace) - 1 \
            and counter_total["coverage"] == "all_calls":
        # Without an event log the only post-action spend is whatever the meter gained after the
        # last step's counters were taken.
        tail = _diff(meter["usage"], counter_total["usage"])
        last_reasoning = trace[-1].get("reasoning") or {}
        if any(tail.values()) and not _any_negative(tail):
            marker = [name for name in excluded_types if name in last_reasoning]
            if len(marker) == 1:
                excluded_source = "meter_minus_last_step_counters"
                excluded[marker[0]] = _bucket(1, tail)
            else:
                notes.append(
                    "meter exceeds the last step's counters but no excluded post-game call is "
                    "marked; nothing was excluded"
                )
    excluded_total = _bucket()
    for bucket in excluded.values():
        excluded_total["calls"] += bucket["calls"]
        excluded_total["usage"] = _add(excluded_total["usage"], bucket["usage"])
    logged_excluded = _bucket()
    for name in excluded_types:
        entry = accounting["trace_sum_by_call_type"].get(name)
        if entry:
            logged_excluded["calls"] += entry["calls"]
            logged_excluded["usage"] = _add(logged_excluded["usage"], entry["usage"])

    # -- retained-trajectory usage --
    estimate = None
    exact = True
    if meter is not None:
        source = "meter"
        gross_usage = meter["usage"]
    elif counter_total is not None:
        source = "trace_counters"
        gross_usage = dict(counter_total["usage"])
        if counter_total["coverage"] == "actor_only":
            source = "trace_counters+logged_builder_calls"
            gross_usage = _add(gross_usage, accounting["logged_builder"]["usage"])
            estimate = _estimate_unlogged_builder(accounting, rates)
            if estimate is not None:
                exact = False
        if accounting["trailing_steps_without_counters"]:
            exact = False
            notes.append(
                f"{accounting['trailing_steps_without_counters']} trailing steps carry no "
                "counters; their spend is not included"
            )
    else:
        source = "trace_sum"
        gross_usage = dict(accounting["trace_sum"]["usage"])
        if accounting["steps_without_call_log"]:
            exact = False
            notes.append("no meter and no cumulative counters: the trace sum is a lower bound")
    retained_usage = _diff(gross_usage, excluded_total["usage"])
    if source != "meter":
        # Counters and logs stop at the last action; only logged excluded calls can be in them.
        retained_usage = _diff(gross_usage, logged_excluded["usage"])
    if _any_negative(retained_usage):
        discrepancies.append("excluded call usage exceeds the retained source; clamped at zero")
        retained_usage = _clamp(retained_usage)
    lower = usage_cost(retained_usage, rates)
    best = lower + (estimate["cost_usd"] if estimate else 0.0)
    upper: Optional[float] = lower + (estimate["cost_usd_upper"] if estimate else 0.0)
    if source == "trace_sum" and not exact:
        upper = None

    # -- retained call count --
    accounting_calls = (record.get("cost_accounting") or {}).get("retained_calls") \
        if isinstance(record.get("cost_accounting"), dict) else None
    if accounting_calls is not None:
        calls_source = "record"
        retained_calls = int(accounting_calls) - excluded_total["calls"]
    elif classified is not None and meter is not None \
            and classified["retained"]["usage"] == meter["usage"]:
        # The event-log replay reproduces the meter to the token, so its call count is the meter's.
        calls_source = "event_log_retained"
        retained_calls = classified["retained"]["calls"] - excluded_total["calls"]
    elif counter_total is not None and counter_total["calls"] is not None:
        calls_source = "trace_call_counter"
        retained_calls = int(counter_total["calls"]) - logged_excluded["calls"]
    elif classified is not None:
        calls_source = "event_log_retained"
        retained_calls = classified["retained"]["calls"] - excluded_total["calls"]
    else:
        calls_source = "trace_sum"
        retained_calls = accounting["trace_sum"]["calls"] - logged_excluded["calls"]

    # -- interruption overhead --
    overhead: dict = {"measurable": False, "source": None, "calls": None, "usage": None,
                      "cost_usd": None, "failed_calls": None, "resumes": None}
    if classified is not None:
        overhead["failed_calls"] = classified["failed_calls"]
        overhead["resumes"] = classified["resumes"]
    if recorded_overhead is not None:
        usage = _usage(recorded_overhead.get("usage"))
        overhead.update(
            measurable=True, source="recorded",
            calls=int(recorded_overhead.get("calls") or 0), usage=usage,
            cost_usd=usage_cost(usage, rates),
            resumes=int(recorded_overhead.get("resumes") or overhead["resumes"] or 0),
        )
    elif classified is not None and meter is not None:
        usage = _diff(classified["total"]["usage"], meter["usage"])
        total_calls = retained_calls + excluded_total["calls"]
        calls = classified["total"]["calls"] - total_calls
        if _any_negative(usage) or calls < 0:
            discrepancies.append(
                f"event log is incomplete: it holds {classified['total']['calls']} calls "
                f"({sources['event_log']['cost_usd']:.2f} USD) but the meter retains "
                f"{total_calls} calls ({sources['meter']['cost_usd']:.2f} USD); interruption "
                "overhead cannot be measured for this game"
            )
        else:
            overhead.update(measurable=True, source="event_log_minus_meter", calls=calls,
                            usage=usage, cost_usd=usage_cost(usage, rates))
            discarded = classified["discarded"]
            if discarded["usage"] != usage or discarded["calls"] != calls:
                discrepancies.append(
                    "event-log replay classifies "
                    f"{discarded['calls']} calls ({usage_cost(discarded['usage'], rates):.2f} USD) "
                    f"as discarded but event log minus meter is {calls} calls "
                    f"({overhead['cost_usd']:.2f} USD)"
                )
    elif classified is not None:
        notes.append("event log present but the record has no meter; overhead taken from the "
                     "event-log replay")
        overhead.update(
            measurable=True, source="event_log_replay",
            calls=classified["discarded"]["calls"], usage=classified["discarded"]["usage"],
            cost_usd=usage_cost(classified["discarded"]["usage"], rates),
        )

    # -- cross-source discrepancies --
    if meter is not None and counter_total is not None \
            and counter_total["coverage"] == "all_calls" \
            and counter_total["step_index"] == len(trace) - 1:
        tail = _diff(meter["usage"], counter_total["usage"])
        if tail != excluded_total["usage"] and source == "meter":
            discrepancies.append(
                "meter differs from the last step's counters by "
                f"{usage_cost(_clamp(tail), rates):.4f} USD beyond the excluded calls"
            )
    trace_gap = lower - (trace_sum["cost_usd"] - usage_cost(logged_excluded["usage"], rates))
    if trace_gap > _COST_TOLERANCE_USD:
        discrepancies.append(
            f"trace sum is {trace_gap:.2f} USD below the retained cost "
            f"({accounting['gap_steps']} replayed steps carry no counters or call logs)"
        )
    elif trace_gap < -_COST_TOLERANCE_USD:
        discrepancies.append(f"trace sum exceeds the retained source by {-trace_gap:.2f} USD")
    if accounting["negative_counter_deltas"]:
        discrepancies.append(
            f"{accounting['negative_counter_deltas']} steps have decreasing cumulative counters"
        )
    stamped = (record.get("inference_budget") or {}).get("price_schedule") \
        if isinstance(record.get("inference_budget"), dict) else None
    schedule = price_schedule_for(model)
    if meter is not None and stamped and stamped != schedule:
        notes.append(f"record is stamped {stamped}; the {row_name} row belongs to {schedule}")

    return {
        "schema": COST_REPORT_SCHEMA,
        "game": str(record.get("game_id") or "").split("-")[0],
        "model": model,
        "price_row": price_row_for(model),
        "price_schedule": schedule,
        "retained": {
            "cost_usd": best,
            "cost_usd_lower": lower,
            "cost_usd_upper": upper,
            "exact": exact,
            "calls": max(0, retained_calls),
            "calls_source": calls_source,
            "usage": retained_usage,
            "source": source,
            "unlogged_builder_estimate": estimate,
        },
        "excluded": {
            "call_types": list(excluded_types),
            "source": excluded_source,
            "calls": excluded_total["calls"],
            "usage": excluded_total["usage"],
            "cost_usd": usage_cost(excluded_total["usage"], rates),
            "by_call_type": {name: _priced(bucket, rates) for name, bucket in excluded.items()},
        },
        "interruption_overhead": overhead,
        "sources": sources,
        "trace": {
            "steps": accounting["n_steps"],
            "steps_without_call_log": accounting["steps_without_call_log"],
            "steps_in_counter_gaps": accounting["gap_steps"],
            "reasoning_omitted_steps": accounting["reasoning_omitted_steps"],
            "harness_control_steps": accounting["harness_control_steps"],
            "counter_coverage": accounting["counter_coverage"],
            "unlogged_counter_cost_usd": usage_cost(accounting["unlogged_counter_usage"], rates),
            "unlogged_counter_calls": accounting["unlogged_counter_calls"],
        },
        "discrepancies": discrepancies,
        "notes": notes,
    }


# ---- per-run report --------------------------------------------------------------------------

def _read_json(path: Path) -> Optional[dict]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def game_cost_report_from_run(
    run_dir: str | Path,
    game: str,
    *,
    record: Optional[dict] = None,
    default_model: str = "",
    excluded_call_types: Iterable[str] = DEFAULT_EXCLUDED_CALL_TYPES,
    counter_coverage: Optional[str] = None,
) -> dict:
    """Report one game of a run directory, reading its record, event log and spend sidecar."""

    root = Path(run_dir)
    if record is None:
        record = _read_json(root / f"game_{game}.json")
        if record is None:
            raise CostReportError(f"{root}: cannot read game_{game}.json")
    status_dir = root / "status" / game
    return game_cost_report(
        record,
        events=load_events(status_dir / "events.jsonl"),
        spend=_read_json(status_dir / "spend.json"),
        default_model=default_model,
        excluded_call_types=excluded_call_types,
        counter_coverage=counter_coverage,
    )


def summarize_cost_reports(reports: dict[str, dict]) -> dict:
    """Aggregate per-game reports into run totals."""

    usage = _zero()
    for report in reports.values():
        usage = _add(usage, report["retained"]["usage"])
    overheads = [r["interruption_overhead"] for r in reports.values()]
    measured = [o for o in overheads if o["measurable"]]
    uppers = [r["retained"]["cost_usd_upper"] for r in reports.values()]
    return {
        "games": len(reports),
        "retained_cost_usd": sum(r["retained"]["cost_usd"] for r in reports.values()),
        "retained_cost_usd_lower": sum(r["retained"]["cost_usd_lower"] for r in reports.values()),
        "retained_cost_usd_upper": None if any(u is None for u in uppers) else sum(uppers),
        "retained_calls": sum(r["retained"]["calls"] for r in reports.values()),
        "retained_usage": usage,
        "retained_exact": all(r["retained"]["exact"] for r in reports.values()),
        "retained_sources": dict(Counter(r["retained"]["source"] for r in reports.values())),
        "excluded_cost_usd": sum(r["excluded"]["cost_usd"] for r in reports.values()),
        "excluded_calls": sum(r["excluded"]["calls"] for r in reports.values()),
        "interruption_overhead_cost_usd": sum(o["cost_usd"] for o in measured) if measured else None,
        "interruption_overhead_calls": sum(o["calls"] for o in measured) if measured else None,
        "interruption_overhead_measured_games": len(measured),
        "interruption_overhead_unmeasured_games": sorted(
            game for game, r in reports.items() if not r["interruption_overhead"]["measurable"]
        ),
        "failed_calls": sum(int(o["failed_calls"] or 0) for o in overheads),
        "trace_sum_cost_usd": sum(r["sources"]["trace_sum"]["cost_usd"] for r in reports.values()),
        "trace_sum_calls": sum(r["sources"]["trace_sum"]["calls"] for r in reports.values()),
        "steps_without_call_log": sum(r["trace"]["steps_without_call_log"] for r in reports.values()),
        "games_with_discrepancies": sorted(g for g, r in reports.items() if r["discrepancies"]),
        "price_schedules": sorted({str(r["price_schedule"]) for r in reports.values()}),
        "models": sorted({r["model"] for r in reports.values()}),
    }


def run_cost_report(
    run_dir: str | Path,
    *,
    games: Optional[Iterable[str]] = None,
    default_model: str = "",
    excluded_call_types: Iterable[str] = DEFAULT_EXCLUDED_CALL_TYPES,
    counter_coverage: Optional[str] = None,
) -> dict:
    """Per-game and total cost report for every ``game_*.json`` in a run directory."""

    root = Path(run_dir)
    if not default_model:
        manifest = _read_json(root / "manifest.json") or {}
        default_model = str(manifest.get("model") or "")
    wanted = set(games) if games is not None else None
    reports: dict[str, dict] = {}
    for path in sorted(root.glob("game_*.json")):
        game = path.stem.removeprefix("game_")
        if wanted is not None and game not in wanted:
            continue
        reports[game] = game_cost_report_from_run(
            root, game, default_model=default_model, excluded_call_types=excluded_call_types,
            counter_coverage=counter_coverage,
        )
    if wanted is not None and wanted - set(reports):
        raise CostReportError(f"{root}: no record for {sorted(wanted - set(reports))}")
    return {"schema": COST_REPORT_SCHEMA, "run_dir": str(root),
            "totals": summarize_cost_reports(reports), "per_game": reports}
