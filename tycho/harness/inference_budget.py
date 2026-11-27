"""Deterministic inference-budget accounting over recorded action traces."""

from __future__ import annotations

from dataclasses import dataclass

from tycho.serving.pricing import PRICE_SCHEDULE, usage_cost_usd


@dataclass(frozen=True)
class TraceBudgetResult:
    trace: list[dict]
    cost_usd: float
    original_cost_usd: float
    cap_triggered: bool
    stop_reason: str | None
    # True when builder calls on steps replayed after a resume are in no source (actor-only
    # counters of old records): costs are then a lower bound and the cap can only cut too late.
    cost_is_lower_bound: bool = False
    # Steps of the source trace whose spend is known only in total for their run of replayed
    # steps; that total is charged at the step where the counters reappear (the latest it can have
    # been spent), so a cap can cut up to one such run late.
    steps_charged_at_recovery: int = 0


def _step_cost_usd(step: dict, default_model: str = "") -> float:
    calls = ((step.get("reasoning") or {}).get("llm_calls") or [])
    total = 0.0
    for call in calls:
        model = str(call.get("model") or default_model)
        value = usage_cost_usd(call, model)
        if value is None:
            raise ValueError(
                f"cannot price trace call for model {model!r} under {PRICE_SCHEDULE}"
            )
        total += value
    return total


COST_BASES = ("retained", "call_log")


def _trace_step_cost_details(trace: list[dict], *, default_model: str, cost_basis: str) -> dict:
    if cost_basis not in COST_BASES:
        raise ValueError(f"cost_basis must be one of {COST_BASES}")
    if cost_basis == "call_log":
        return {
            "costs": [_step_cost_usd(step, default_model) for step in trace],
            "lower_bound": False, "builder_unknown_steps": 0, "steps_in_counter_gaps": 0,
        }
    from tycho.harness.cost_report import CostReportError, retained_step_cost_details

    try:
        return retained_step_cost_details(trace, default_model=default_model)
    except CostReportError as exc:
        raise ValueError(f"{exc} under {PRICE_SCHEDULE}") from exc


def trace_step_costs(
    trace: list[dict],
    *,
    default_model: str = "",
    cost_basis: str = "retained",
) -> list[float]:
    """Cost charged to each trace step by the post-action budget.

    ``"retained"`` is what the runtime meter charged: the step's logged calls plus, for steps
    replayed after a resume (whose call logs are gone), the spend recovered from the cumulative
    counters. ``"call_log"`` sums the logged calls only; it undercounts resumed games and exists to
    reproduce budget replays materialized before the retained basis.
    """

    return _trace_step_cost_details(trace, default_model=default_model, cost_basis=cost_basis)["costs"]


def cap_trace_by_inference_cost(
    trace: list[dict],
    *,
    max_cost_per_game_usd: float = 0.0,
    max_cost_per_level_usd: float = 0.0,
    default_model: str = "",
    cost_basis: str = "retained",
) -> TraceBudgetResult:
    """Apply the runtime's post-action soft budget to a recorded trace.

    The action that reaches a threshold remains committed, then the trace stops. A completing action
    resets the level meter before the per-level threshold is tested, matching ``TychoAgent.is_done``
    on the next harness iteration. The game threshold never resets. Steps are charged their
    retained-trajectory cost (see ``trace_step_costs``), as the runtime meter charges them.

    This is an after-the-fact replay over a finished record; the live cap is the agent's own meter
    and does not use this function. Where a record cannot support the exact replay the result says
    so: ``cost_is_lower_bound`` and ``steps_charged_at_recovery``.
    """

    if max_cost_per_game_usd < 0 or max_cost_per_level_usd < 0:
        raise ValueError("inference cost limits must be >= 0")
    details = _trace_step_cost_details(trace, default_model=default_model, cost_basis=cost_basis)
    step_costs = details["costs"]
    original_cost = sum(step_costs)
    kept: list[dict] = []
    game_cost = 0.0
    level_cost = 0.0
    completed = 0
    reason = None
    for step, cost in zip(trace, step_costs):
        kept.append(step)
        game_cost += cost
        level_cost += cost
        next_completed = int(step.get("levels_completed") or 0)
        level_advanced = next_completed > completed
        if level_advanced:
            completed = next_completed
            level_cost = 0.0
        if max_cost_per_game_usd > 0 and game_cost >= max_cost_per_game_usd:
            reason = "inference_cost_game_limit"
            break
        if not level_advanced and max_cost_per_level_usd > 0 \
                and level_cost >= max_cost_per_level_usd:
            reason = "inference_cost_level_limit"
            break
    return TraceBudgetResult(
        trace=kept,
        cost_usd=game_cost,
        original_cost_usd=original_cost,
        cap_triggered=len(kept) < len(trace),
        stop_reason=reason if len(kept) < len(trace) else None,
        cost_is_lower_bound=bool(details["lower_bound"]),
        steps_charged_at_recovery=int(details["steps_in_counter_gaps"]),
    )
