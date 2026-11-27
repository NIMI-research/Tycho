"""An interruption inside a decision: the discarded calls become recorded overhead, the meter and
the caps keep counting the retained trajectory only, and executed steps keep their call logs."""

from __future__ import annotations

import json

import pytest
from arc_agi import Arcade, OperationMode
from arcengine import GameAction

from tycho.harness.agent import ActionChoice
from tycho.harness.cost_report import game_cost_report, load_events
from tycho.harness.harness import ENV_DIR, run_env
from tycho.harness.resume import GameJournal
from tycho.harness.run_status import GameStatusStore
from tycho.serving.pricing import price_for, usage_cost_usd
from tycho.workspace.workspace import GameWorkspace

MODEL = "claude-opus-4-8"
GAME_ID = "ls20-9607627b"

# These tests step the real engine offline, which needs the game's files in the local cache.
pytestmark = pytest.mark.skipif(
    not (ENV_DIR / "ls20").is_dir(),
    reason="the ls20 game files are not cached under environment_files/",
)
BASELINES = [22, 123, 73, 84, 96, 192, 186]
CALL_USAGE = {"tokens_in": 1000, "tokens_out": 100, "cache_read": 5000, "cache_write": 200}
CALL_COST = usage_cost_usd(CALL_USAGE, MODEL)
CALLS_PER_DECISION = 3


class _Killed(BaseException):
    """Stands in for SIGKILL: not an Exception, so run_env cannot turn it into a partial record."""


class _MeteredAgent:
    """Makes several model calls per decision and meters them like the real actor does."""

    def __init__(self, store: GameStatusStore, *, stop_after: int, die_in_decision: int | None = None,
                 die_after_calls: int = 0, max_calls: int = 10_000, max_cost_usd: float = 0.0):
        self.store = store
        self.stop_after = stop_after
        self.die_in_decision = die_in_decision
        self.die_after_calls = die_after_calls
        self.max_calls = max_calls
        self.max_cost_usd = max_cost_usd
        self.ws = None
        self.calls = 0
        self.decisions = 0
        self.usage = {key: 0 for key in CALL_USAGE}
        self.done_reason = None

    def reset(self, game_id, available_actions, ws_root=None, resume=False):
        self.ws = GameWorkspace(game_id, root=ws_root, available_actions=available_actions,
                                resume=resume, render=False, seed_world_model=False)
        self.calls = 0
        self.decisions = 0
        self.usage = {key: 0 for key in CALL_USAGE}

    def _call(self, call_type: str = "freeform") -> dict:
        self.calls += 1
        for key, value in CALL_USAGE.items():
            self.usage[key] += value
        self.store.note_llm_finished(call_type=call_type, usage=dict(CALL_USAGE), model=MODEL,
                                     cost_usd=CALL_COST)
        return {"call_type": call_type, "model": MODEL, **CALL_USAGE}

    def choose_action(self, frames, latest_frame, available_actions):
        log = []
        for index in range(CALLS_PER_DECISION):
            if self.die_in_decision == self.decisions and index == self.die_after_calls:
                raise _Killed()
            log.append(self._call())
        self.decisions += 1
        return ActionChoice(GameAction.ACTION3, reasoning={
            "t": self.decisions,
            "environment_action": {"action": "ACTION3"},
            "llm_calls": log,
            "token_stats": dict(self.usage),
            "calls": self.calls,
        })

    def is_done(self, frames, latest_frame):
        if self.calls >= self.max_calls:
            self.done_reason = "llm_call_limit"
            return True
        if self.max_cost_usd > 0 and usage_cost_usd(self.usage, MODEL) >= self.max_cost_usd:
            self.done_reason = "inference_cost_game_limit"
            return True
        return self.decisions >= self.stop_after

    def inference_budget_state(self):
        return {"price_schedule": "stale-label", "model": MODEL, "usage": dict(self.usage),
                "cost_usd": usage_cost_usd(self.usage, MODEL), "level_cost_usd": 0.0,
                "max_cost_per_game_usd": 0.0, "max_cost_per_level_usd": 0.0, "stop_reason": None}

    def finalize_meta_reflection(self, *, stop_reason, latest_frame):
        self._call("terminal_meta_reflection")
        return {"status": "recorded"}

    def snapshot_state(self):
        return {"calls": self.calls, "decisions": self.decisions, "usage": dict(self.usage)}

    def restore_state(self, state):
        self.calls = state["calls"]
        self.decisions = state["decisions"]
        self.usage = dict(state["usage"])


def _play(tmp_path, agent, store):
    return run_env(
        agent,
        Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(ENV_DIR)),
        GAME_ID, BASELINES, keep_trace=True,
        journal=GameJournal(tmp_path / "resume" / "ls20"),
        ws_root=str(tmp_path / "ws"), status_store=store,
    )


def _interrupted_then_resumed(tmp_path, *, die_after_calls=2, resumes=1, **second):
    store = GameStatusStore(tmp_path / "status" / "ls20")
    for attempt in range(resumes):
        store.claim(game="ls20", attempt=attempt + 1, resume=attempt > 0)
        with pytest.raises(_Killed):
            # Decisions 0 and 1 commit; the worker dies inside decision 2 after some calls.
            _play(tmp_path, _MeteredAgent(store, stop_after=4, die_in_decision=2,
                                          die_after_calls=die_after_calls), store)
    store.claim(game="ls20", attempt=resumes + 1, resume=True)
    record = _play(tmp_path, _MeteredAgent(store, stop_after=4, **second), store)
    return store, record


def test_interruption_inside_a_decision_is_recorded_as_overhead_not_as_cost(tmp_path) -> None:
    store, record = _interrupted_then_resumed(tmp_path)

    assert len(record.trace) == 4
    # Meter semantics are unchanged: four retained decisions plus the post-game reflection.
    retained_calls = 4 * CALLS_PER_DECISION
    assert record.inference_budget["usage"]["tokens_in"] == (retained_calls + 1) * 1000
    assert record.inference_budget["cost_usd"] == pytest.approx((retained_calls + 1) * CALL_COST)
    assert record.cost_accounting["retained_calls"] == retained_calls + 1

    overhead = record.cost_accounting["interruption_overhead"]
    assert overhead["calls"] == 2
    assert overhead["resumes"] == 1
    assert overhead["usage"] == {key: 2 * value for key, value in CALL_USAGE.items()}
    assert overhead["cost_usd"] == pytest.approx(2 * CALL_COST)
    assert record.cost_accounting["all_calls"]["calls"] == retained_calls + 1 + 2
    assert record.cost_accounting["post_game_calls"]["terminal_meta_reflection"]["calls"] == 1

    spend = json.loads((store.dir / "spend.json").read_text())
    assert spend["interruption_overhead"]["calls"] == 2
    assert spend["all_calls"]["calls"] == retained_calls + 1 + 2
    assert spend["all_calls"]["by_call_type"]["terminal_meta_reflection"]["calls"] == 1
    assert store.read()["interruption_overhead_calls"] == 2


def test_overhead_accumulates_across_resumes_and_never_double_counts(tmp_path) -> None:
    store, record = _interrupted_then_resumed(tmp_path, resumes=3, die_after_calls=1)

    overhead = record.cost_accounting["interruption_overhead"]
    assert overhead["calls"] == 3            # one discarded call per interruption
    assert overhead["resumes"] == 3
    assert overhead["cost_usd"] == pytest.approx(3 * CALL_COST)
    assert record.cost_accounting["retained_calls"] == 4 * CALLS_PER_DECISION + 1
    history = json.loads((store.dir / "spend.json").read_text())["interruption_overhead"]["history"]
    assert [item["cumulative_calls"] for item in history] == [1, 2, 3]


def test_discarded_calls_do_not_count_toward_the_call_cap(tmp_path) -> None:
    # Six retained calls after two decisions, two discarded ones. With a cap of eight the resumed
    # worker must still be allowed its third decision: the cap sees 6, not 8.
    store, record = _interrupted_then_resumed(tmp_path, max_calls=8)

    assert record.stop_reason == "llm_call_limit"
    assert len(record.trace) == 3
    assert record.cost_accounting["interruption_overhead"]["calls"] == 2


def test_discarded_calls_do_not_count_toward_the_cost_cap(tmp_path) -> None:
    # Two decisions (6 calls) are retained and two calls are discarded. A cap worth 8 calls would
    # stop the resumed worker at once if the discarded spend counted; it must get a third decision
    # and stop after it, at 9 retained calls.
    store, record = _interrupted_then_resumed(tmp_path, max_cost_usd=8 * CALL_COST)

    assert record.stop_reason == "inference_cost_game_limit"
    assert len(record.trace) == 3
    overhead = record.cost_accounting["interruption_overhead"]
    assert overhead["calls"] == 2 and overhead["cost_usd"] == pytest.approx(2 * CALL_COST)
    # Meter = three retained decisions plus the reflection; the event log holds the two more.
    assert record.inference_budget["cost_usd"] == pytest.approx(10 * CALL_COST)
    assert record.cost_accounting["all_calls"]["calls"] == 12
    assert store.read()["inference_cost_usd"] == pytest.approx(10 * CALL_COST)


def test_cap_reached_before_an_interruption_stays_reached_after_the_resume(tmp_path) -> None:
    # The cap (6 calls) is reached by the second decision, but the worker is killed before it can
    # stop. The resumed worker restores the meter first and must not take another decision.
    store = GameStatusStore(tmp_path / "status" / "ls20")
    store.claim(game="ls20", attempt=1, resume=False)

    class _DiesAtStopCheck(_MeteredAgent):
        def is_done(self, frames, latest_frame):
            if self.decisions == 2:
                raise _Killed()
            return super().is_done(frames, latest_frame)

    with pytest.raises(_Killed):
        _play(tmp_path, _DiesAtStopCheck(store, stop_after=4, max_cost_usd=6 * CALL_COST), store)
    store.claim(game="ls20", attempt=2, resume=True)
    record = _play(tmp_path, _MeteredAgent(store, stop_after=4, max_cost_usd=6 * CALL_COST), store)

    assert record.stop_reason == "inference_cost_game_limit"
    assert len(record.trace) == 2
    assert record.cost_accounting["retained_calls"] == 2 * CALLS_PER_DECISION + 1
    assert record.cost_accounting["interruption_overhead"]["calls"] == 0


def test_interruption_before_the_first_action_is_overhead_too(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "status" / "ls20")
    store.claim(game="ls20", attempt=1, resume=False)
    with pytest.raises(_Killed):
        _play(tmp_path, _MeteredAgent(store, stop_after=2, die_in_decision=0, die_after_calls=2), store)
    store.claim(game="ls20", attempt=2, resume=True)
    record = _play(tmp_path, _MeteredAgent(store, stop_after=2), store)

    assert record.cost_accounting["interruption_overhead"]["calls"] == 2
    assert record.cost_accounting["retained_calls"] == 2 * CALLS_PER_DECISION + 1


def test_uninterrupted_game_records_zero_overhead(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "status" / "ls20")
    store.claim(game="ls20", attempt=1, resume=False)
    record = _play(tmp_path, _MeteredAgent(store, stop_after=2), store)

    overhead = record.cost_accounting["interruption_overhead"]
    assert overhead["calls"] == 0 and overhead["resumes"] == 0 and overhead["cost_usd"] == 0.0


def test_killed_worker_keeps_call_logs_of_executed_steps(tmp_path) -> None:
    # No record and no partial sidecar exist when the first worker dies: before the per-step log
    # the two executed steps came back from the replay without reasoning.
    _, record = _interrupted_then_resumed(tmp_path)

    for index, step in enumerate(record.trace):
        assert len(step["reasoning"]["llm_calls"]) == CALLS_PER_DECISION, index
        assert step["reasoning"]["calls"] == (index + 1) * CALLS_PER_DECISION


def test_cost_report_of_resumed_record_reports_retained_cost_and_overhead(tmp_path) -> None:
    store, record = _interrupted_then_resumed(tmp_path)
    from dataclasses import asdict

    report = game_cost_report(asdict(record), events=load_events(store.events_path))

    retained_calls = 4 * CALLS_PER_DECISION
    assert report["price_schedule"] == "public-list-2026-07-13"
    assert asdict(record)["inference_budget"]["price_schedule"] == "public-list-2026-07-13"
    assert report["retained"]["source"] == "meter"
    assert report["retained"]["calls"] == retained_calls
    assert report["retained"]["cost_usd"] == pytest.approx(retained_calls * CALL_COST)
    assert report["excluded"]["calls"] == 1
    assert report["excluded"]["cost_usd"] == pytest.approx(CALL_COST)
    assert report["interruption_overhead"]["source"] == "recorded"
    assert report["interruption_overhead"]["calls"] == 2
    assert report["interruption_overhead"]["cost_usd"] == pytest.approx(2 * CALL_COST)
    assert report["sources"]["event_log"]["calls"] == retained_calls + 1 + 2
    assert report["discrepancies"] == []
    assert price_for(MODEL) is not None


def test_resumed_agent_that_is_already_done_takes_no_further_decision(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "status" / "ls20")
    store.claim(game="ls20", attempt=1, resume=False)
    first = _play(tmp_path, _MeteredAgent(store, stop_after=2), store)
    assert first.cost_accounting["retained_calls"] == 2 * CALLS_PER_DECISION + 1

    # The record of the finished game is lost; the resumed worker only replays.
    store.claim(game="ls20", attempt=2, resume=True)
    again = _play(tmp_path, _MeteredAgent(store, stop_after=2), store)

    assert len(again.trace) == 2
    # Restored meter (6 calls) plus the reflection issued again by this worker.
    assert again.inference_budget["usage"]["tokens_in"] == (2 * CALLS_PER_DECISION + 1) * 1000
    assert again.cost_accounting["retained_calls"] == 2 * CALLS_PER_DECISION + 1
    # The first worker's reflection was never checkpointed: it is the discarded call.
    assert again.cost_accounting["interruption_overhead"]["calls"] == 1


def test_game_ending_inside_the_replayed_prefix_keeps_the_checkpoint_meter(tmp_path) -> None:
    def play(agent, store):
        # One level with a five-action budget: the fifth action ends the game.
        return run_env(
            agent, Arcade(operation_mode=OperationMode.OFFLINE, environments_dir=str(ENV_DIR)),
            GAME_ID, [1], keep_trace=True, journal=GameJournal(tmp_path / "resume" / "ls20"),
            ws_root=str(tmp_path / "ws"), status_store=store,
        )

    store = GameStatusStore(tmp_path / "status" / "ls20")
    store.claim(game="ls20", attempt=1, resume=False)
    first = play(_MeteredAgent(store, stop_after=99), store)
    assert first.stop_reason == "level_action_budget" and len(first.trace) == 5

    store.claim(game="ls20", attempt=2, resume=True)
    again = play(_MeteredAgent(store, stop_after=99), store)

    assert again.stop_reason == "level_action_budget" and len(again.trace) == 5
    assert again.inference_budget["usage"]["tokens_in"] == (5 * CALLS_PER_DECISION + 1) * 1000
    assert again.cost_accounting["retained_calls"] == 5 * CALLS_PER_DECISION + 1
    assert again.cost_accounting["interruption_overhead"]["calls"] == 1
