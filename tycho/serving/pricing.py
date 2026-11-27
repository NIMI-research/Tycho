"""Public list-price accounting for inference budgets and reporting.

The runtime budget and post-run analysis must price the same token buckets identically. Prices are
versioned constants rather than provider billing lookups so a recorded budget remains reproducible
if a vendor later changes its rate card.
"""

from __future__ import annotations

from typing import Mapping


USAGE_KEYS = ("tokens_in", "tokens_out", "cache_read", "cache_write")

# (fresh input, output, cache read, five-minute cache write), USD per million tokens.
PRICE_PER_1M = {
    "fable-5-2": (8.0, 40.0, 0.20, 10.0),
    "fable-5": (10.0, 50.0, 1.0, 12.50),
    "opus-5-5": (4.0, 20.0, 0.20, 5.0),
    # OpenAI GPT-6.2 short-context public list (in, out, cached-in, 30-minute cache write).
    "gpt-6.2-astra": (8.0, 40.0, 0.40, 10.0),
    "gpt-6.2-sol": (2.0, 10.0, 0.10, 2.50),
    "opus-5": (5.0, 25.0, 0.50, 6.25),
    "opus-4-8": (5.0, 25.0, 0.50, 6.25),
    "opus-4-7": (5.0, 25.0, 0.50, 6.25),
    # OpenAI GPT-5.6 short-context public list (in, out, cached-in, cache-write), USD/1M.
    "gpt-5.6-sol": (5.0, 30.0, 0.50, 6.25),
    "gpt-5.6-terra": (2.5, 15.0, 0.25, 3.125),
    "gpt-5.6-luna": (1.0, 6.0, 0.10, 1.25),
    "gpt-5.6": (5.0, 30.0, 0.50, 6.25),   # fallback for an un-suffixed gpt-5.6 id (= sol)
    "gpt-5.5": (5.0, 30.0, 0.50, 5.0),
    "gpt-5.4": (2.5, 15.0, 0.25, 2.5),
}
PRICE_SCHEDULE_2026_07 = "public-list-2026-07-13"
PRICE_SCHEDULE_2026_11 = "public-list-2026-11-14"
PRICE_SCHEDULE_2026_11_18 = "public-list-2026-11-18"
PRICE_ROW_SCHEDULE = {
    "fable-5-2": PRICE_SCHEDULE_2026_11,
    "opus-5-5": PRICE_SCHEDULE_2026_11,
    "gpt-6.2-astra": PRICE_SCHEDULE_2026_11_18,
    "gpt-6.2-sol": PRICE_SCHEDULE_2026_11_18,
}
# Open-weight models are priced at zero and belong to no vendor schedule.
OPEN_WEIGHT_SCHEDULE = "open-weight-unpriced"
# Legacy single label, kept for readers that predate per-row schedules. It is the schedule of
# every row not listed in ``PRICE_ROW_SCHEDULE``; use ``price_schedule_for(model)`` for stamping.
PRICE_SCHEDULE = PRICE_SCHEDULE_2026_07

# (substrings, row) in match order: more specific ids first.
_ROW_MATCHERS = (
    (("fable-5-2", "fable-5.2"), "fable-5-2"),
    (("opus-5-5", "opus-5.5"), "opus-5-5"),
    (("gpt-6.2-astra",), "gpt-6.2-astra"),
    (("gpt-6.2-sol",), "gpt-6.2-sol"),
    (("fable-5",), "fable-5"),
    (("opus-5", "opus-5.0"), "opus-5"),
    (("opus-4-8", "opus-4.8"), "opus-4-8"),
    (("opus-4-7", "opus-4.7"), "opus-4-7"),
    (("gpt-5.6-sol",), "gpt-5.6-sol"),
    (("gpt-5.6-terra",), "gpt-5.6-terra"),
    (("gpt-5.6-luna",), "gpt-5.6-luna"),
    (("gpt-5.6",), "gpt-5.6"),
    (("gpt-5.5",), "gpt-5.5"),
    (("gpt-5.4",), "gpt-5.4"),
)


def _is_open_weight(name: str) -> bool:
    return "gemma" in name or "qwen" in name


def price_row_for(model: str) -> str | None:
    """Return the ``PRICE_PER_1M`` row key that prices a model id, or ``None``."""

    name = (model or "").lower()
    if _is_open_weight(name):
        return None
    for needles, row in _ROW_MATCHERS:
        if any(needle in name for needle in needles):
            return row
    return None


def price_for(model: str) -> tuple[float, float, float, float] | None:
    """Return the frozen public rate vector for a model id.

    Open-weight models return a zero vector because no portable per-token API price describes
    self-hosted execution. Unknown proprietary models return ``None`` so a requested dollar budget
    fails loudly instead of silently becoming unlimited.
    """

    if _is_open_weight((model or "").lower()):
        return (0.0, 0.0, 0.0, 0.0)
    row = price_row_for(model)
    return PRICE_PER_1M[row] if row is not None else None


def price_schedule_for(model: str) -> str | None:
    """Return the label of the schedule whose row prices ``model`` (``None`` if unpriced)."""

    if _is_open_weight((model or "").lower()):
        return OPEN_WEIGHT_SCHEDULE
    row = price_row_for(model)
    if row is None:
        return None
    return PRICE_ROW_SCHEDULE.get(row, PRICE_SCHEDULE_2026_07)


def usage_cost_usd(
    usage: Mapping[str, int | float],
    model: str | None = None,
    *,
    price: tuple[float, float, float, float] | None = None,
) -> float | None:
    """Price normalized usage buckets with either ``model`` or an explicit rate vector."""

    rates = price if price is not None else price_for(model or "")
    if rates is None:
        return None
    fresh, output, cache_read, cache_write = rates
    return (
        float(usage.get("tokens_in") or 0) / 1_000_000 * fresh
        + float(usage.get("tokens_out") or 0) / 1_000_000 * output
        + float(usage.get("cache_read") or 0) / 1_000_000 * cache_read
        + float(usage.get("cache_write") or 0) / 1_000_000 * cache_write
    )


def reply_usage(reply: Mapping) -> dict[str, int]:
    """Normalize one ``chat_tools`` reply into the cumulative meter's bucket names."""

    raw = reply.get("usage") or {}
    return {
        "tokens_in": int(raw.get("in") or 0),
        "tokens_out": int(raw.get("out") or 0),
        "cache_read": int(raw.get("cache_read") or 0),
        "cache_write": int(raw.get("cache_write") or 0),
        "latency_ms": int(reply.get("latency_ms") or 0),
    }
