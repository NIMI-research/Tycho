from __future__ import annotations

from tycho.serving.pricing import price_for, reply_usage, usage_cost_usd


def test_opus_cache_aware_cost() -> None:
    usage = {
        "tokens_in": 1_000_000,
        "tokens_out": 1_000_000,
        "cache_read": 1_000_000,
        "cache_write": 1_000_000,
    }
    assert usage_cost_usd(usage, "claude-opus-4-8") == 36.75
    assert usage_cost_usd(usage, "claude-opus-5") == 36.75


def test_fable_cache_aware_cost() -> None:
    usage = {
        "tokens_in": 1_000_000,
        "tokens_out": 1_000_000,
        "cache_read": 1_000_000,
        "cache_write": 1_000_000,
    }
    expected = (10.0, 50.0, 1.0, 12.5)
    assert price_for("claude-fable-5") == expected
    assert usage_cost_usd(usage, "claude-fable-5") == 73.5


def test_unknown_proprietary_model_has_no_silent_price() -> None:
    assert price_for("future-proprietary-model") is None
    assert usage_cost_usd({}, "future-proprietary-model") is None


def test_reply_usage_normalizes_client_keys() -> None:
    assert reply_usage({
        "usage": {"in": 1, "out": 2, "cache_read": 3, "cache_write": 4},
        "latency_ms": 5,
    }) == {
        "tokens_in": 1, "tokens_out": 2, "cache_read": 3, "cache_write": 4,
        "latency_ms": 5,
    }


def test_each_price_row_has_a_schedule_label() -> None:
    from tycho.serving import pricing

    july = "public-list-2026-07-13"
    november = "public-list-2026-11-14"
    assert pricing.price_schedule_for("claude-opus-4-8") == july
    assert pricing.price_schedule_for("claude-opus-5") == july
    assert pricing.price_schedule_for("gpt-5.6-sol") == july
    assert pricing.price_schedule_for("claude-fable-5") == july
    assert pricing.price_schedule_for("claude-fable-5-2") == november
    assert pricing.price_schedule_for("claude-opus-5-5") == november
    assert pricing.price_schedule_for("future-proprietary-model") is None
    # Readers of the single legacy constant keep the label of the original rows.
    assert pricing.PRICE_SCHEDULE == july
    assert set(pricing.PRICE_ROW_SCHEDULE) <= set(pricing.PRICE_PER_1M)


def test_per_row_schedules_leave_every_numeric_price_unchanged() -> None:
    from tycho.serving import pricing

    assert pricing.PRICE_PER_1M == {
        "fable-5-2": (8.0, 40.0, 0.20, 10.0),
        "fable-5": (10.0, 50.0, 1.0, 12.50),
        "opus-5-5": (4.0, 20.0, 0.20, 5.0),
        "gpt-6.2-astra": (8.0, 40.0, 0.40, 10.0),
        "gpt-6.2-sol": (2.0, 10.0, 0.10, 2.50),
        "opus-5": (5.0, 25.0, 0.50, 6.25),
        "opus-4-8": (5.0, 25.0, 0.50, 6.25),
        "opus-4-7": (5.0, 25.0, 0.50, 6.25),
        "gpt-5.6-sol": (5.0, 30.0, 0.50, 6.25),
        "gpt-5.6-terra": (2.5, 15.0, 0.25, 3.125),
        "gpt-5.6-luna": (1.0, 6.0, 0.10, 1.25),
        "gpt-5.6": (5.0, 30.0, 0.50, 6.25),
        "gpt-5.5": (5.0, 30.0, 0.50, 5.0),
        "gpt-5.4": (2.5, 15.0, 0.25, 2.5),
    }
    for model, row in {
        "claude-opus-5-5-20261101": "opus-5-5", "claude-opus-5": "opus-5",
        "claude-opus-5.0": "opus-5", "claude-fable-5.2": "fable-5-2", "claude-fable-5": "fable-5",
        "gpt-5.6-terra": "gpt-5.6-terra", "gpt-5.6-preview": "gpt-5.6",
        "gpt-6.2-astra-2026-11-18": "gpt-6.2-astra", "gpt-6.2-sol": "gpt-6.2-sol",
    }.items():
        assert pricing.price_row_for(model) == row
