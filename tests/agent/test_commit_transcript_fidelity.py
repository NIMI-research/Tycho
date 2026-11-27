"""What the actor is told about committed sequences at boundaries, and about guards."""
from __future__ import annotations

import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from arcengine import GameAction

from tycho.agent.action_commit import (
    game_over_sequence_result_text,
    macro_result_text,
    previous_level_commit_note,
)


def _set_env(mode: str = "no_world_model") -> dict:
    old = dict(os.environ)
    os.environ.update({
        "LLM_MODEL": "dummy",
        "LLM_BACKEND": "openai",
        "LLM_BASE_URL": "http://127.0.0.1:9",
        "LLM_API_KEY": "dummy",
        "MPLCONFIGDIR": "/tmp",
        "TYCHO_MODE": mode,
        "TYCHO_VISION": "0",
        "TYCHO_TEXT_GRID": "full",
        "TYCHO_SANDBOX_RUNTIME": "host",
    })
    return old


def _restore_env(old: dict) -> None:
    os.environ.clear()
    os.environ.update(old)


def _frame(grid, *, levels_completed: int = 0, state: str = "NOT_FINISHED"):
    return SimpleNamespace(frame=[grid], levels_completed=levels_completed, state=state)


def _text(history: list[dict]) -> str:
    chunks = []
    for message in history:
        content = message.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            chunks.extend(part.get("text", "") for part in content if isinstance(part, dict))
        for result in message.get("results") or []:
            chunks.append(str(result.get("output", "")))
    return "\n".join(chunks)


def _commit_call(call_id: str, actions: list[str], guard: str = "none") -> dict:
    return {
        "id": call_id,
        "name": "commit_actions",
        "input": {"actions": [{"action": a} for a in actions], "guard": {"type": guard}},
    }


def _commit(guard: str, observations: list[dict], *, requested: int | None = None) -> dict:
    count = requested if requested is not None else len(observations)
    return {
        "id": "commit_00001",
        "guard": guard,
        "actions": [{"action": "ACTION1", "row": None, "col": None}] * count,
        "observations": observations,
        "next_index": len(observations),
        "stop_reason": None,
    }


def _obs(index: int, guard: dict, *, outcome: str = "ongoing", action: str = "ACTION1") -> dict:
    return {"index": index, "action": action, "row": None, "col": None, "outcome": outcome,
            "delta": {"changed": 2, "bbox": [0, 0, 0, 1]}, "guard": guard, "animation": {}}


# ---- guard reporting -------------------------------------------------------------------------

def test_guard_none_prints_no_guard_verdict_on_steps() -> None:
    text = macro_result_text(_commit("none", [_obs(0, {"ok": True}), _obs(1, {"ok": True})]))

    step_lines = text.splitlines()[1:]
    assert step_lines == ["1. ACTION1: changed=2 bbox=[0, 0, 0, 1].",
                          "2. ACTION1: changed=2 bbox=[0, 0, 0, 1]."]
    assert "guard" not in text
    assert text.splitlines()[0] == (
        "[committed sequence result] id=commit_00001 executed=2/2 stop=sequence_complete.")


def test_guard_that_raised_is_reported_unavailable_and_reason_is_short() -> None:
    raised = {"ok": False, "error": "FileNotFoundError: " + "x" * 500}

    line = macro_result_text(_commit("world_model", [_obs(0, raised)])).splitlines()[1]

    assert "guard=unavailable(FileNotFoundError: xxx" in line
    assert "MISMATCH" not in line
    assert len(line) < 200


def test_stop_after_a_guard_that_raised_is_not_called_a_mismatch() -> None:
    commit = _commit("world_model", [_obs(0, {"ok": False, "error": "OSError: gone"})], requested=3)
    commit["stop_reason"] = "world_model_mismatch"

    header = macro_result_text(commit).splitlines()[0]

    assert header == ("[committed sequence result] id=commit_00001 guard=world_model "
                      "executed=1/3 stop=world_model_guard_unavailable.")
    assert commit["stop_reason"] == "world_model_mismatch"  # recorded state is untouched


def test_real_guard_verdicts_keep_their_texts() -> None:
    passed = macro_result_text(_commit("sparse", [_obs(0, {"ok": True, "checked": 1})]))
    failed = macro_result_text(_commit("sparse", [_obs(0, {
        "ok": False, "mismatches": [{"row": 0, "col": 0, "expected": 1, "observed": 9}]})]))

    assert passed.splitlines()[0].startswith(
        "[committed sequence result] id=commit_00001 guard=sparse executed=1/1 ")
    failed_commit = _commit("sparse", [_obs(0, {"ok": False, "mismatch_cells": 3})], requested=2)
    failed_commit["stop_reason"] = "sparse_mismatch"
    assert "stop=sparse_mismatch." in macro_result_text(failed_commit)
    assert "guard=pass" in passed
    assert "guard=MISMATCH mismatches=[{'row': 0, 'col': 0, 'expected': 1, 'observed': 9}]" in failed


# ---- GAME_OVER inside a committed sequence -----------------------------------------------------

def test_game_over_sequence_text_names_the_fatal_step() -> None:
    commit = _commit("none", [
        _obs(0, {"ok": True}),
        _obs(1, {"ok": True}, outcome="game_over", action="ACTION2"),
    ], requested=4)
    commit["stop_reason"] = "game_over"

    text = game_over_sequence_result_text(commit)

    assert "executed=2/4 stop=game_over." in text
    assert "Action 2 (ACTION2) caused GAME_OVER." in text
    assert "The remaining 2 action(s) were not executed." in text
    assert text.startswith("Result of the committed sequence that ended in this GAME_OVER")


def test_game_over_sequence_text_names_fatal_step_when_its_result_was_not_recorded() -> None:
    commit = _commit("none", [_obs(0, {"ok": True})], requested=3)
    commit["next_index"] = 2
    commit["actions"] = [{"action": "ACTION1"}, {"action": "ACTION6", "row": 3, "col": 4},
                         {"action": "ACTION1"}]
    commit["stop_reason"] = "game_over"

    text = game_over_sequence_result_text(commit)

    assert "Action 2 (ACTION6(row=3,col=4)) caused GAME_OVER; its per-step result was not recorded." in text


def test_game_over_mid_sequence_reports_executed_steps_with_the_evidence() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                if self.calls == 0:
                    call = _commit_call("c1", ["ACTION1", "ACTION2", "ACTION3"])
                else:
                    call = _commit_call(f"c{self.calls + 1}", ["ACTION1"])
                return {"text": "", "tool_calls": [call]}

        with TemporaryDirectory() as td:
            actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
            agent = Stub()
            agent.reset("commit-game-over", actions, ws_root=td)
            start, moved, dead = [[0, 0], [0, 0]], [[1, 0], [0, 0]], [[1, 5], [5, 5]]

            first = agent.choose_action([], _frame(start), actions)
            second = agent.choose_action([], _frame(moved), actions)
            # The harness reports the fatal frame, records the death, then resets by itself.
            agent.note_final_observation(_frame(dead, state="GAME_OVER"), actions)
            agent.ws.record_game_over(level=0, turn_in_level=agent.turn_in_level, action="ACTION2",
                                      prev_grid=moved, game_over_grid=dead)
            agent.note_external_reset({"level": 0, "turn": agent.turn_in_level,
                                       "action": "ACTION2", "row": None, "col": None,
                                       "state": "GAME_OVER", "prev": moved, "next": dead})
            assert agent._pending_commit is None
            third = agent.choose_action([], _frame(start), actions)

            assert (first.action, second.action) == (GameAction.ACTION1, GameAction.ACTION2)
            assert third.action == GameAction.ACTION1 and agent.calls == 2
            message = agent.history[-3]["content"]
            texts = [part["text"] for part in message if "text" in part]
            assert texts[0].startswith("[GAME_OVER evidence]")
            assert texts[1].startswith("Result of the committed sequence that ended in this GAME_OVER")
            assert "executed=2/3 stop=game_over." in texts[1]
            assert "1. ACTION1: changed=1" in texts[1] and "2. ACTION2: changed=3" in texts[1]
            assert "Action 2 (ACTION2) caused GAME_OVER." in texts[1]
            assert "The remaining 1 action(s) were not executed." in texts[1]
            assert third.reasoning["previous_commit_result"]["stop_reason"] == "game_over"
            assert agent._game_over_commit_result is None
    finally:
        _restore_env(old)


def test_interrupted_sequence_result_survives_a_snapshot_taken_before_the_next_decision() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                return {"text": "", "tool_calls": [_commit_call("c", ["ACTION1", "ACTION2"])]}

        with TemporaryDirectory() as td:
            actions = [GameAction.ACTION1, GameAction.ACTION2]
            agent = Stub()
            agent.reset("commit-game-over-resume", actions, ws_root=td)
            agent.choose_action([], _frame([[0]]), actions)
            agent.note_final_observation(_frame([[7]], state="GAME_OVER"), actions)
            agent.note_external_reset()
            snapshot = agent.snapshot_state()

            restored = Stub()
            restored.reset("commit-game-over-resume", actions, ws_root=td, resume=True)
            restored.restore_state(snapshot)
            restored.choose_action([], _frame([[0]]), actions)

            assert "executed=1/2 stop=game_over." in _text(restored.history)
            assert "Action 1 (ACTION1) caused GAME_OVER." in _text(restored.history)
    finally:
        _restore_env(old)


def test_game_over_after_a_single_committed_action_adds_no_sequence_text() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                return {"text": "", "tool_calls": [_commit_call("c", ["ACTION1"])]}

        with TemporaryDirectory() as td:
            actions = [GameAction.ACTION1]
            agent = Stub()
            agent.reset("commit-game-over-single", actions, ws_root=td)
            agent.choose_action([], _frame([[0]]), actions)
            agent.note_final_observation(_frame([[7]], state="GAME_OVER"), actions)
            agent.note_external_reset()
            agent.choose_action([], _frame([[0]]), actions)

            assert agent._game_over_commit_result is None
            assert "committed sequence" not in _text(agent.history)
    finally:
        _restore_env(old)


# ---- level completed inside a committed sequence -----------------------------------------------

def test_previous_level_note_is_one_labelled_line() -> None:
    commit = _commit("none", [_obs(0, {"ok": True}), _obs(1, {"ok": True}, outcome="level_complete")],
                     requested=5)

    note = previous_level_commit_note(commit, level=3)

    assert note == ("[previous level] Level 3 was completed by action 2 of 5 in committed "
                    "sequence commit_00001; the remaining 3 queued action(s) were not executed.")


def test_level_summary_sees_the_completing_sequence_and_new_level_gets_one_line() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            summary_transcripts: list[str] = []

            def _chat(self, call_type, max_tokens=None):
                if call_type in {"level_summary", "level_boundary"}:
                    self.summary_transcripts.append(_text(self.history))
                    return {"text": "done", "tool_calls": []}
                if self.calls == 0:
                    call = _commit_call("c1", ["ACTION1", "ACTION2", "ACTION3"])
                else:
                    call = _commit_call(f"c{self.calls + 1}", ["ACTION1"])
                return {"text": "", "tool_calls": [call]}

        with TemporaryDirectory() as td:
            actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
            agent = Stub()
            agent.summary_transcripts = []
            agent.reset("commit-level-complete", actions, ws_root=td)

            agent.choose_action([], _frame([[0, 0], [0, 0]]), actions)
            second = agent.choose_action([], _frame([[1, 0], [0, 0]]), actions)
            agent.ws.record_solved(0, second.action.name)
            third = agent.choose_action([], _frame([[3, 3], [4, 4]], levels_completed=1), actions)

            assert second.action == GameAction.ACTION2 and third.action == GameAction.ACTION1
            assert len(agent.summary_transcripts) == 1
            seen_by_summary = agent.summary_transcripts[0]
            assert "executed=2/3 stop=level_complete." in seen_by_summary
            assert "The remaining 1 action(s) were not executed." in seen_by_summary

            new_level = _text(agent.history)
            assert "[committed sequence result]" not in new_level
            assert "1. ACTION1:" not in new_level
            note = ("[previous level] Level 0 was completed by action 2 of 3 in committed sequence "
                    "commit_00001; the remaining 1 queued action(s) were not executed.")
            assert new_level.count(note) == 1
            assert "=== Level 1, turn 0" in new_level
            assert third.reasoning["previous_commit_result"]["stop_reason"] == "level_complete"
            # Only the new level's own commitment is pending; the completing one is closed.
            assert agent._pending_commit["id"] == "commit_00002"
    finally:
        _restore_env(old)


# ---- tool calls in the same reply as a commitment ----------------------------------------------

_SIBLING_LABEL = (
    "[ran BEFORE the actions committed in this reply: state at level 0, turn 0]"
)


def _run_first_reply(replies: list[dict]):
    """Drive one decision through scripted replies; returns (agent history, choice)."""
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                return replies[min(self.calls, len(replies) - 1)]

        with TemporaryDirectory() as td:
            actions = [GameAction.ACTION1, GameAction.ACTION2]
            agent = Stub()
            agent.reset("commit-siblings", actions, ws_root=td)
            choice = agent.choose_action([], _frame([[0, 0], [0, 0]]), actions)
            return list(agent.history), choice
    finally:
        _restore_env(old)


def _tool_results(history: list[dict]) -> list[list[dict]]:
    return [message["results"] for message in history if message.get("role") == "tool"]


def test_sibling_tool_result_is_labelled_as_pre_commit_state() -> None:
    ls = {"id": "t1", "name": "ls", "input": {}}
    history, choice = _run_first_reply([
        {"text": "", "tool_calls": [ls, _commit_call("c1", ["ACTION1", "ACTION2"])]},
    ])

    (results,) = _tool_results(history)
    by_id = {result["id"]: result["output"] for result in results}
    assert choice.action == GameAction.ACTION1
    assert by_id["t1"].startswith(_SIBLING_LABEL + "\n")
    assert len(by_id["t1"]) > len(_SIBLING_LABEL) + 1  # the tool's own output follows the label
    assert by_id["c1"] == ("Action sequence committed. Its aggregate result is shown after "
                           "completion or guard interruption.")


def test_tool_results_without_an_accepted_commit_are_not_labelled() -> None:
    ls = {"id": "t1", "name": "ls", "input": {}}
    invalid = {"id": "c0", "name": "commit_actions",
               "input": {"actions": [{"action": "ACTION7"}], "guard": {"type": "none"}}}
    history, choice = _run_first_reply([
        {"text": "", "tool_calls": [ls]},
        {"text": "", "tool_calls": [dict(ls, id="t2"), invalid]},
        {"text": "", "tool_calls": [_commit_call("c1", ["ACTION1"])]},
    ])

    alone, with_invalid, committed = _tool_results(history)
    assert choice.action == GameAction.ACTION1
    assert "ran BEFORE" not in alone[0]["output"]
    assert all("ran BEFORE" not in result["output"] for result in with_invalid)
    assert with_invalid[1]["output"].startswith("Invalid commit_actions")
    assert [result["id"] for result in committed] == ["c1"]


def test_commit_tool_description_says_sibling_calls_run_first() -> None:
    from tycho.workspace.agent_tools import tool_specs

    for world_model_enabled in (True, False):
        spec = next(s for s in tool_specs("generic", world_model_enabled=world_model_enabled)
                    if s["name"] == "commit_actions")
        assert ("Other tool calls in the same reply run BEFORE the committed actions, so a call "
                "that reads the resulting state belongs in a later reply.") in spec["description"]


# ---- a reply with neither text nor a tool call --------------------------------------------------

def test_reply_without_text_or_tool_call_is_stored_with_a_placeholder() -> None:
    thinking = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    history, choice = _run_first_reply([
        {"text": "", "tool_calls": [], "raw_reasoning": thinking},
        {"text": "", "tool_calls": [_commit_call("c1", ["ACTION1"])]},
    ])

    assistants = [message for message in history if message["role"] == "assistant"]
    assert choice.action == GameAction.ACTION1
    assert assistants[0]["content"] == "(no visible reply)"
    assert assistants[0]["raw_reasoning"] == thinking
    # A turn that carries a tool call keeps its (empty) text: serialisers omit it there.
    assert assistants[1]["content"] == ""
