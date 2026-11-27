from __future__ import annotations

import os
import json
import pytest

from tycho.harness import run_status
from tycho.harness.run_status import GameStatusStore, WorkerLeaseError, collect_run_status


def test_status_store_tracks_attempt_actions_and_llm_liveness(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "resume" / "game01")
    store.claim(game="game01", attempt=1, resume=False)
    store.note_llm_started()
    store.note_llm_finished(response="a useful response")
    store.note_action(
        action_count=1,
        action="ACTION1",
        level=0,
        level_action_count=1,
        levels_completed=0,
        rhae=0.0,
    )

    status = store.read()
    assert status["state"] == "running"
    assert status["action_count"] == 1
    assert status["last_llm_response"] == "a useful response"
    assert [event["type"] for event in store.events()] == [
        "worker_started",
        "llm_started",
        "llm_finished",
        "action_committed",
    ]


def test_status_store_accumulates_call_cost_and_action_reconciles_total(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "status" / "game01")
    store.claim(game="game01", attempt=1, resume=False)
    store.note_llm_finished(
        response="first",
        usage={"tokens_in": 100, "tokens_out": 20},
        model="test-model",
        cost_usd=1.25,
    )
    store.note_llm_finished(response="second", cost_usd=0.75)
    assert store.read()["inference_cost_usd"] == 2.0

    store.note_action(
        action_count=1,
        action="ACTION1",
        level=0,
        level_action_count=1,
        levels_completed=0,
        rhae=0.0,
        inference_budget={
            "cost_usd": 2.1,
            "level_cost_usd": 2.1,
            "max_cost_per_game_usd": 100.0,
            "max_cost_per_level_usd": 0.0,
        },
    )
    status = store.read()
    assert status["inference_cost_usd"] == 2.1
    assert status["max_inference_cost_per_game_usd"] == 100.0
    assert store.events()[1]["cost_usd"] == 1.25


def test_status_store_records_compact_decision_summary(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "status" / "game01")
    store.claim(game="game01", attempt=1, resume=False)
    store.note_decision(
        decision_index=7,
        level=2,
        turn_in_level=3,
        tool_counts={"run_python": 2, "commit_actions": 1},
        tool_duration_ms={"run_python": 125.25},
        trace_flags={"committed": 1},
        commit_id="commit_00008",
        commit_length=4,
        commit_guard="sparse",
        token_delta={"tokens_out": 512},
    )

    status = store.read()
    assert status["last_decision_index"] == 7
    assert status["last_decision_tools"] == {
        "commit_actions": 1,
        "run_python": 2,
    }
    event = store.events()[-1]
    assert event["type"] == "decision_finished"
    assert event["tool_duration_ms"] == {"run_python": 125.25}
    assert event["commit_length"] == 4
    assert event["commit_guard"] == "sparse"
    assert event["token_delta"]["tokens_out"] == 512


def test_actionless_resume_count_increments_only_without_a_commit(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "resume" / "game01")
    store.claim(game="game01", attempt=1, resume=False)
    store.update(state="error", pid=None)
    store.claim(game="game01", attempt=2, resume=True)
    assert store.read()["actionless_resume_count"] == 1

    store.note_action(
        action_count=1,
        action="ACTION2",
        level=0,
        level_action_count=1,
        levels_completed=0,
        rhae=0.0,
    )
    store.update(state="error", pid=None)
    store.claim(game="game01", attempt=3, resume=True)
    assert store.read()["actionless_resume_count"] == 1


def test_live_worker_lease_prevents_duplicate_process(tmp_path, monkeypatch) -> None:
    store = GameStatusStore(tmp_path / "resume" / "game01")
    store.update(state="running", pid=os.getpid(), host=run_status._node_token())
    other = GameStatusStore(store.dir)
    # The same process may reclaim its own lease (used by tests/worker setup).
    other.claim(game="game01", attempt=2, resume=True)

    other.update(state="running", pid=os.getpid() + 1, host=run_status._node_token())
    monkeypatch.setattr(run_status, "_pid_alive", lambda pid: True)
    with pytest.raises(WorkerLeaseError, match="already owned"):
        other.claim(game="game01", attempt=3, resume=True)


def test_recent_remote_worker_lease_is_not_stolen(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "resume" / "game01")
    store.update(
        state="in_llm",
        pid=123,
        host="another-host",
        heartbeat_at=run_status.utc_now(),
    )
    with pytest.raises(WorkerLeaseError, match="already owned"):
        store.claim(game="game01", attempt=2, resume=True)


def test_collect_run_status_reports_floor_finished_mean_and_resume_health(tmp_path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_spec.json").write_text(json.dumps({
        "policy": {
            "games": {"game01-full": [10, 20], "bp35-full": [30]},
            "config": {"model": {"LLM_MODEL": "opus"},
                       "orchestration": {"TYCHO_MODE": "single"},
                       "reasoning": {"TYCHO_MAX_INFERENCE_COST_PER_GAME": "100"}},
        }
    }))
    (run / "game_game01.json").write_text(json.dumps({
        "env_score": 80.0, "levels_completed": 2, "n_levels": 2,
        "total_actions_including_unfinished": 12,
    }))
    (run / "manifest.json").write_text(json.dumps({
        "per_game": {
            "game01": {"rhae": 80.0, "levels": 2, "total_actions_including_unfinished": 12}
        }
    }))
    GameStatusStore(run / "status" / "game01").update(
        state="finished", current_rhae=80.0, action_count=12, levels_completed=2,
    )
    bp_store = GameStatusStore(run / "status" / "bp35")
    bp_store.claim(game="bp35", attempt=1, resume=False)
    bp_store.note_llm_finished(response="working", cost_usd=25.0)
    bp_store.note_action(
        action_count=7, action="ACTION2", level=0, level_action_count=7,
        levels_completed=0, rhae=20.0,
        inference_budget={"cost_usd": 25.0, "level_cost_usd": 25.0,
                          "max_cost_per_game_usd": 100.0,
                          "max_cost_per_level_usd": 0.0},
    )
    bp_store.update(actionless_resume_count=2)

    snapshot = collect_run_status(run)

    assert snapshot["floor_rhae"] == 50.0
    assert snapshot["mean_finished_rhae"] == 80.0
    assert snapshot["n_finished"] == 1
    game01 = next(game for game in snapshot["games"] if game["game"] == "game01")
    assert game01["eta_to_inference_game_cap_s"] is None
    assert game01["inference_game_cap_pct"] is None
    bp35 = next(game for game in snapshot["games"] if game["game"] == "bp35")
    assert bp35["actionless_resume_count"] == 2
    assert bp35["level_completion_pct"] == 0.0
    assert bp35["inference_cost_usd"] == 25.0
    assert bp35["inference_game_cap_usd"] == 100.0
    assert bp35["inference_game_cap_pct"] == 25.0
    assert bp35["inference_cost_per_hour"] > 0
    assert bp35["eta_to_inference_game_cap_s"] is not None
    assert bp35["actions_per_hour"] > 0
    assert snapshot["total_actions"] == 19
    assert snapshot["average_actions_per_hour"] > 0
    assert sum(point["actions"] for point in snapshot["action_rate_series"]) == 1
    assert snapshot["action_rate_bin_s"] >= 900


def _spend_call(store, call_type="freeform", cost=1.0):
    store.note_llm_finished(
        call_type=call_type, model="claude-opus-4-8", cost_usd=cost,
        usage={"tokens_in": 100, "tokens_out": 10, "cache_read": 1000, "cache_write": 0},
    )


def test_spend_sidecar_tracks_every_finished_call_by_type(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "status" / "game01")
    store.claim(game="game01", attempt=1, resume=False)
    _spend_call(store)
    _spend_call(store, "builder", cost=0.5)
    store.note_llm_failed(call_type="builder", error="Timeout")

    on_disk = json.loads((store.dir / "spend.json").read_text())
    assert on_disk["all_calls"]["calls"] == 2
    assert on_disk["all_calls"]["cost_usd"] == 1.5
    assert on_disk["all_calls"]["failed_calls"] == 1
    assert on_disk["all_calls"]["usage"]["cache_read"] == 2000
    assert on_disk["all_calls"]["by_call_type"]["builder"]["calls"] == 1
    assert on_disk["interruption_overhead"]["calls"] == 0

    # A lost or stale sidecar is rebuilt from the event log, which stays authoritative.
    (store.dir / "spend.json").unlink()
    _spend_call(store)
    assert json.loads((store.dir / "spend.json").read_text())["all_calls"]["calls"] == 3
    (store.dir / "spend.json").write_text("{broken")
    assert store.spend()["all_calls"]["calls"] == 3


def test_interruption_overhead_is_event_log_minus_retained_meter(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "status" / "game01")
    store.claim(game="game01", attempt=1, resume=False)
    for _ in range(5):
        _spend_call(store)
    # The checkpoint retained 3 calls; 2 were made after it and are re-issued.
    retained = {"tokens_in": 300, "tokens_out": 30, "cache_read": 3000, "cache_write": 0}
    overhead = store.record_interruption_overhead(
        retained_calls=3, retained_usage=retained, retained_cost_usd=3.0, action_count=4,
        price=(5.0, 25.0, 0.5, 6.25),
    )
    assert overhead["calls"] == 2 and overhead["resumes"] == 1
    assert overhead["usage"] == {"tokens_in": 200, "tokens_out": 20, "cache_read": 2000,
                                 "cache_write": 0}
    assert overhead["cost_usd"] == pytest.approx((200 * 5.0 + 20 * 25.0 + 2000 * 0.5) / 1e6)
    status = store.read()
    assert status["interruption_overhead_calls"] == 2
    # The live cost counter had been incremented by the discarded calls too.
    assert status["inference_cost_usd"] == 3.0

    # The resumed worker re-issues the decision (2 calls, retained) and is interrupted again
    # after one more call: only that call is new overhead.
    for _ in range(3):
        _spend_call(store)
    retained = {key: value * 5 // 3 for key, value in retained.items()}
    overhead = store.record_interruption_overhead(
        retained_calls=5, retained_usage=retained, retained_cost_usd=5.0, action_count=5,
    )
    assert overhead["calls"] == 3 and overhead["resumes"] == 2
    assert overhead["cost_usd"] == pytest.approx(3.0)
    assert [item["cumulative_calls"] for item in overhead["history"]] == [2, 3]
    assert store.spend()["all_calls"]["calls"] == 8  # overhead never leaves the total


def test_overhead_never_shrinks_when_the_event_log_was_truncated(tmp_path) -> None:
    store = GameStatusStore(tmp_path / "status" / "game01")
    store.claim(game="game01", attempt=1, resume=False)
    for _ in range(4):
        _spend_call(store)
    zero = {"tokens_in": 0, "tokens_out": 0, "cache_read": 0, "cache_write": 0}
    assert store.record_interruption_overhead(
        retained_calls=1, retained_usage=zero, retained_cost_usd=1.0, action_count=1,
    )["calls"] == 3
    store.events_path.write_text("")  # status directory recreated elsewhere
    overhead = store.record_interruption_overhead(
        retained_calls=9, retained_usage=zero, retained_cost_usd=9.0, action_count=9,
    )
    assert overhead["calls"] == 3 and overhead["cost_usd"] == pytest.approx(3.0)
