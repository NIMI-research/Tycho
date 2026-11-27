"""Record-level accounting fixes: engine failures are errors, records are stamped with the price
schedule of the model that was priced, and a resume takes each step's reasoning from the newest
record that has it."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

from arcengine import GameAction, GameState

from tycho.harness.agent import ActionChoice
from tycho.harness.harness import (
    _first_matching_prior_reasoning,
    _stamp_price_schedule,
    run_env,
)
from tycho.harness.resume import GameJournal
from tycho.harness.run_parallel import (
    _is_reportable_result,
    _latest_record,
    _prior_record_sources,
)


def _frame():
    return SimpleNamespace(state=GameState.NOT_FINISHED, levels_completed=0,
                           available_actions=[1, 2], frame=[[[0, 0], [0, 0]]])


class _DeadEngine:
    """Returns one frame at reset and no frame for the first action."""

    def make(self, game_id, seed=0, scorecard_id=None):
        return self

    def reset(self):
        return _frame()

    def step(self, action, data=None, reasoning=None):
        return None


class _OneActionAgent:
    def reset(self, game_id, available_actions):
        pass

    def choose_action(self, frames, latest_frame, available_actions):
        return ActionChoice(GameAction.ACTION1)

    def is_done(self, frames, latest_frame):
        return False


def test_engine_returning_no_frame_is_an_error_not_a_reportable_result() -> None:
    record = run_env(_OneActionAgent(), _DeadEngine(), "zz00-test", [5, 5])

    assert record.stop_reason == "engine_returned_none"
    assert record.error is not None and record.error.startswith("EngineReturnedNone:")
    assert record.trace == []
    # run_parallel derives the mode from the error; such a game must stay out of the clean mean.
    mode = f"PARTIAL:{record.error.split(':')[0]}"
    assert mode == "PARTIAL:EngineReturnedNone"
    assert not _is_reportable_result({"mode": mode})


def test_records_are_stamped_with_the_schedule_of_the_priced_model() -> None:
    stale = "public-list-2026-07-13"
    for model, expected in {
        "claude-opus-4-8": "public-list-2026-07-13",
        "gpt-5.6-sol": "public-list-2026-07-13",
        "claude-fable-5-2": "public-list-2026-11-14",
        "claude-opus-5-5": "public-list-2026-11-14",
    }.items():
        budget = {"model": model, "price_schedule": stale, "cost_usd": 1.0}
        stamped = _stamp_price_schedule(budget)
        assert stamped["price_schedule"] == expected
        assert stamped["cost_usd"] == 1.0
        assert budget["price_schedule"] == stale  # the agent's own dict is not mutated
    unknown = {"model": "mystery-model", "price_schedule": stale}
    assert _stamp_price_schedule(unknown) == unknown
    assert _stamp_price_schedule(None) is None


def _reasoning(action: str, tag: str) -> dict:
    return {"environment_action": {"action": action}, "tag": tag}


def test_replayed_step_takes_reasoning_from_first_source_that_matches_its_action() -> None:
    choice = ActionChoice(GameAction.ACTION2)
    newest = {0: _reasoning("ACTION2", "newest"), 1: _reasoning("ACTION1", "stale")}
    older = {0: _reasoning("ACTION2", "older"), 1: _reasoning("ACTION2", "older"),
             2: _reasoning("ACTION2", "older-only")}

    assert _first_matching_prior_reasoning(choice, [newest, older], 0)["tag"] == "newest"
    # The newer source describes another action here: fall through to the older one.
    assert _first_matching_prior_reasoning(choice, [newest, older], 1)["tag"] == "older"
    assert _first_matching_prior_reasoning(choice, [newest, older], 2)["tag"] == "older-only"
    assert _first_matching_prior_reasoning(choice, [newest, older], 3) is None
    # Only mismatching reasoning exists: the step is marked, never given a foreign transcript.
    marked = _first_matching_prior_reasoning(choice, [{0: _reasoning("ACTION1", "x")}], 0)
    assert marked["resume_reasoning_omitted"] is True


def _write_record(path, n_steps: int, wall: float, mtime: float) -> None:
    path.write_text(json.dumps({
        "wall_clock_s": wall, "env_score": float(n_steps), "levels_completed": n_steps,
        "trace": [{"turn": i + 1, "action": "ACTION1"} for i in range(n_steps)],
    }))
    os.utime(path, (mtime, mtime))


def test_resume_prefers_a_newer_partial_sidecar_over_an_older_final_record(tmp_path) -> None:
    final = tmp_path / "game_aa11.json"
    partial = tmp_path / ".partial_aa11.json"
    now = time.time()

    assert _prior_record_sources(final, partial) == ([], 0.0)

    # A record of an interrupted attempt, then a resumed worker that wrote a sidecar and was killed.
    _write_record(final, 3, wall=30.0, mtime=now - 100)
    _write_record(partial, 7, wall=70.0, mtime=now)
    sources, wall = _prior_record_sources(final, partial)
    assert sources == [str(partial), str(final)]
    assert wall == 70.0
    assert _latest_record(tmp_path, "aa11")["levels_completed"] == 7

    # A final record written after the sidecar wins, as before.
    _write_record(final, 9, wall=90.0, mtime=now + 100)
    sources, wall = _prior_record_sources(final, partial)
    assert sources == [str(final), str(partial)] and wall == 90.0
    assert _latest_record(tmp_path, "aa11")["levels_completed"] == 9

    # Unreadable or trace-less files are not sources.
    partial.write_text("{not json")
    final.write_text(json.dumps({"wall_clock_s": 5.0, "trace": []}))
    assert _prior_record_sources(final, partial) == ([], 5.0)


def test_journal_step_log_returns_reasoning_for_committed_steps_only(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    journal = GameJournal(tmp_path / "resume" / "aa11")
    journal.init_meta(game_id="aa11", fingerprint="f", context_mode="m")
    big = "world model source\n" * 100

    def commit(k: int, action: str) -> None:
        journal.record_step(k, action=action, x=None, y=None, frame_hash=k, level=0,
                            state="NOT_FINISHED", agent_snapshot={"k": k}, workspace_dir=workspace)

    for k in range(2):
        commit(k, "ACTION1")
        journal.record_step_reasoning(k, action="ACTION1", x=None, y=None, reasoning={
            "t": k, "llm_calls": [{"call_type": "freeform", "tokens_in": k + 1}],
            "workspace": {"contents": {"world_model.py": big, "note.md": "short"},
                          "files": ["world_model.py", "levels/0/turn_0001.txt"]},
        })
    # Reasoning without a matching commit (wrong action, or beyond the committed prefix) and
    # empty reasoning never surface.
    journal.record_step_reasoning(1, action="ACTION2", x=None, y=None, reasoning={"t": "wrong"})
    journal.record_step_reasoning(5, action="ACTION1", x=None, y=None, reasoning={"t": "future"})
    journal.record_step_reasoning(0, action="ACTION1", x=None, y=None, reasoning=None)
    with journal.step_log_path.open("a") as handle:
        handle.write("{torn line")

    restored = journal.step_reasoning()

    assert sorted(restored) == [0, 1]
    assert restored[1]["t"] == 1 and restored[1]["llm_calls"][0]["tokens_in"] == 2
    assert restored[0]["workspace"]["contents"] == {"world_model.py": big, "note.md": "short"}
    # The repeated file body is stored once, not once per step.
    assert len(list(journal.step_blob_dir.iterdir())) == 1
    assert big not in journal.step_log_path.read_text()
    # The checkpoint's own garbage collection leaves the step log alone.
    commit(2, "ACTION1")
    assert sorted(journal.step_reasoning()) == [0, 1]
