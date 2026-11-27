from __future__ import annotations

import pytest

import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from arcengine import GameAction

from tycho.agent.action_commit import validate_commit_request
from tycho.agent.agent import _decision_status_summary


def _set_env(mode: str = "no_world_model") -> dict:
    old = dict(os.environ)
    os.environ.update({
        "LLM_MODEL": "dummy",
        "LLM_BACKEND": "openai",
        "LLM_BASE_URL": "http://127.0.0.1:9",
        "LLM_API_KEY": "dummy",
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


def _frames(grids, *, levels_completed: int = 0, state: str = "NOT_FINISHED"):
    return SimpleNamespace(frame=grids, levels_completed=levels_completed, state=state)


def _history_text(history: list[dict]) -> str:
    chunks = []
    for message in history:
        content = message.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            chunks.extend(part.get("text", "") for part in content if isinstance(part, dict))
    return "\n".join(chunks)


def _commit_call(call_id: str, actions: list[dict], guard: str = "none") -> dict:
    return {
        "id": call_id,
        "name": "commit_actions",
        "input": {"actions": actions, "guard": {"type": guard}},
    }


def test_strict_provider_nulls_preserve_optional_commit_semantics() -> None:
    commit, error = validate_commit_request(
        {
            "actions": [{
                "action": "ACTION1", "row": None, "col": None, "expect": None,
            }],
            "guard": {"type": "none", "stop_on_eventful_transient": None},
        },
        available=["ACTION1"],
        last_control=None,
        world_model_enabled=False,
    )

    assert error == ""
    assert commit["stop_on_eventful_transient"] is False


def test_decision_status_summary_counts_tools_durations_and_flags() -> None:
    summary = _decision_status_summary([
        {"tool": "run_python", "duration_ms": 12.5},
        {"tool": "run_python", "duration_ms": 7.5},
        {"tool": "commit_actions", "committed": True, "final_commit": True},
        {"text": "model emitted text only"},
    ])

    assert summary["tool_counts"] == {
        "run_python": 2,
        "commit_actions": 1,
    }
    assert summary["tool_duration_ms"] == {"run_python": 20.0}
    assert summary["trace_flags"] == {
        "committed": 1,
        "final_commit": 1,
        "non_tool_entries": 1,
    }


def test_decision_status_summary_distinguishes_executable_model_edits_from_notes() -> None:
    summary = _decision_status_summary([
        {
            "tool": "write_file",
            "args": {"path": "world_model.py", "content": "def step(state, action): ..."},
        },
        {
            "tool": "edit_function",
            "args": {"path": "models/worldmodel.py", "name": "step", "code": "..."},
        },
        {
            "tool": "edit_file",
            "args": {"path": "notes/world_model.md", "old": "x", "new": "y"},
        },
        {
            "tool": "write_file",
            "args": {"path": "notes/actor_beliefs.md", "content": "hypothesis"},
        },
    ])

    assert summary["trace_flags"] == {
        "world_model_edit": 2,
        "world_model_note_write": 1,
    }


def test_reset_rejects_a_guard_that_would_never_receive_a_modeled_result() -> None:
    commit, error = validate_commit_request(
        {
            "actions": [{
                "action": "RESET", "expect": [{"row": 0, "col": 0, "value": 0}],
            }],
            "guard": {"type": "sparse"},
        },
        available=["RESET"],
        last_control=None,
        world_model_enabled=False,
    )

    assert commit is None
    assert "fresh attempt" in error and "guard.type=none" in error


def test_open_loop_sequence_skips_llm_then_returns_aggregate() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                if self.calls == 0:
                    call = _commit_call("c1", [
                        {"action": "ACTION1"}, {"action": "ACTION2"},
                    ])
                else:
                    call = _commit_call("c2", [{"action": "ACTION3"}])
                return {"text": "", "tool_calls": [call]}

        with TemporaryDirectory() as td:
            agent = Stub()
            actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
            agent.reset("commit-open-loop", actions, ws_root=td)

            first = agent.choose_action([], _frame([[0, 0], [0, 0]]), actions)
            history_after_decision = len(agent.history)
            second = agent.choose_action([], _frame([[1, 0], [0, 0]]), actions)

            assert first.action == GameAction.ACTION1
            assert second.action == GameAction.ACTION2
            assert second.reasoning["queued_action"] is True
            assert agent.calls == 1
            assert len(agent.history) == history_after_decision
            assert all(value == 0 for value in second.reasoning["token_delta"].values())
            assert agent.ws.turns[-1]["action"] == "ACTION1"

            third = agent.choose_action([], _frame([[1, 1], [0, 0]]), actions)
            text = _history_text(agent.history)
            assert third.action == GameAction.ACTION3
            assert agent.calls == 2
            assert third.reasoning["previous_commit_result"]["stop_reason"] == "sequence_complete"
            assert "executed=2/2 stop=sequence_complete" in text
            assert "1. ACTION1" in text and "2. ACTION2" in text
    finally:
        _restore_env(old)


def test_sparse_mismatch_cancels_suffix_before_next_environment_action() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                if self.calls == 0:
                    call = _commit_call("c1", [
                        {"action": "ACTION1", "expect": [{"row": 0, "col": 0, "value": 1}]},
                        {"action": "ACTION2", "expect": [{"row": 0, "col": 1, "value": 2}]},
                    ], guard="sparse")
                else:
                    call = _commit_call("c2", [{"action": "ACTION3"}])
                return {"text": "", "tool_calls": [call]}

        with TemporaryDirectory() as td:
            agent = Stub()
            actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
            agent.reset("commit-sparse", actions, ws_root=td)
            first = agent.choose_action([], _frame([[0, 0], [0, 0]]), actions)
            after_mismatch = agent.choose_action([], _frame([[9, 0], [0, 0]]), actions)

            assert first.action == GameAction.ACTION1
            assert after_mismatch.action == GameAction.ACTION3
            assert agent.calls == 2
            text = _history_text(agent.history)
            assert "executed=1/2 stop=sparse_mismatch" in text
            assert "observed': 9" in text
    finally:
        _restore_env(old)


def test_world_model_guard_compiles_in_sandbox_and_stops_on_mismatch() -> None:
    old = _set_env("single")
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                if self.calls == 0:
                    call = _commit_call("c1", [
                        {"action": "ACTION1"}, {"action": "ACTION2"},
                    ], guard="world_model")
                else:
                    call = _commit_call("c2", [{"action": "ACTION3"}])
                return {"text": "", "tool_calls": [call]}

        with TemporaryDirectory() as td:
            agent = Stub()
            actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
            agent.reset("commit-world-model", actions, ws_root=td)
            first = agent.choose_action([], _frame([[0, 0], [0, 0]]), actions)
            artifact = agent.ws.dir / ".tycho_commits" / "commit_00001.json"
            assert artifact.exists()
            second = agent.choose_action([], _frame([[0, 0], [0, 0]]), actions)
            third = agent.choose_action([], _frame([[0, 7], [0, 0]]), actions)

            assert first.action == GameAction.ACTION1
            assert second.action == GameAction.ACTION2
            assert third.action == GameAction.ACTION3
            assert not artifact.exists()
            assert "stop=world_model_mismatch" in _history_text(agent.history)
            # The guarded model is the untouched seed, and the result says so.
            assert (
                "world_model.py is still the unedited seed template; it models nothing yet."
                in _history_text(agent.history)
            )
    finally:
        _restore_env(old)


def test_unavailable_next_action_interrupts_open_loop_sequence() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                call = (
                    _commit_call("c1", [{"action": "ACTION1"}, {"action": "ACTION2"}])
                    if self.calls == 0 else
                    _commit_call("c2", [{"action": "ACTION1"}])
                )
                return {"text": "", "tool_calls": [call]}

        with TemporaryDirectory() as td:
            agent = Stub()
            initial = [GameAction.ACTION1, GameAction.ACTION2]
            agent.reset("commit-availability", initial, ws_root=td)
            first = agent.choose_action([], _frame([[0]]), initial)
            second = agent.choose_action([], _frame([[0]]), [GameAction.ACTION1])

            assert first.action == GameAction.ACTION1
            assert second.action == GameAction.ACTION1
            assert agent.calls == 2
            assert "stop=next_action_unavailable:ACTION2" in _history_text(agent.history)
    finally:
        _restore_env(old)


@pytest.mark.parametrize("numeric_text", [False, True])
def test_agent_can_stop_open_loop_sequence_on_eventful_transient(numeric_text) -> None:
    old = _set_env()
    if numeric_text:
        os.environ["TYCHO_ANIMATION_NUMERIC_TEXT"] = "1"
    else:
        os.environ.pop("TYCHO_ANIMATION_NUMERIC_TEXT", None)
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                if self.calls == 0:
                    call = _commit_call("c1", [
                        {"action": "ACTION1"}, {"action": "ACTION2"},
                    ])
                    call["input"]["guard"]["stop_on_eventful_transient"] = True
                else:
                    call = _commit_call("c2", [{"action": "ACTION3"}])
                return {"text": "", "tool_calls": [call]}

        with TemporaryDirectory() as td:
            agent = Stub()
            actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
            agent.reset("commit-animation", actions, ws_root=td)
            first = agent.choose_action([], _frame([[0] * 8 for _ in range(8)]), actions)
            transient = [
                [[0] * 8 for _ in range(8)],
                [[1] * 8 for _ in range(8)],
                [[2] * 8 for _ in range(8)],
            ]
            second = agent.choose_action([], _frames(transient), actions)

            assert first.action == GameAction.ACTION1
            assert second.action == GameAction.ACTION3
            assert agent.calls == 2
            text = _history_text(agent.history)
            # The stop itself is the same either way; only its description differs.
            assert second.reasoning["previous_commit_result"]["stop_reason"] == "eventful_transient"
            if numeric_text:
                assert "executed=1/2 stop=eventful_transient." in text
                assert "1. ACTION1: changed=64 bbox=[0, 0, 7, 7] animation=" in text
                assert "multi_frame_transition" not in text
            else:
                assert "executed=1/2 stop=multi_frame_transition." in text
                assert "1. ACTION1: changed=64 bbox=[0, 0, 7, 7] animation_frames=3." in text
                assert ("The sequence was stopped because action 1 produced a multi-frame "
                        "transition and you requested stop_on_eventful_transient; its frames are "
                        "saved for inspection.") in text
                assert "eventful_transient." not in text and "animation=" not in text
    finally:
        _restore_env(old)


def test_pending_sequence_round_trips_through_actor_snapshot() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                return {"text": "", "tool_calls": [_commit_call("c1", [
                    {"action": "ACTION1"}, {"action": "ACTION2"},
                ])]}

        with TemporaryDirectory() as td:
            actions = [GameAction.ACTION1, GameAction.ACTION2]
            original = Stub()
            original.reset("commit-resume", actions, ws_root=td)
            first = original.choose_action([], _frame([[0]]), actions)
            snapshot = original.snapshot_state()

            restored = Stub()
            restored.reset("commit-resume", actions, ws_root=td, resume=True)
            restored.restore_state(snapshot)
            second = restored.choose_action([], _frame([[1]]), actions)

            assert first.action == GameAction.ACTION1
            assert second.action == GameAction.ACTION2
            assert second.reasoning["commit_id"] == first.reasoning["commit_id"]
            assert restored.calls == original.calls == 1
    finally:
        _restore_env(old)


def test_parallel_commit_calls_are_rejected_before_any_action() -> None:
    old = _set_env()
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                if self.calls == 0:
                    calls = [
                        _commit_call("c1", [{"action": "ACTION1"}]),
                        _commit_call("c2", [{"action": "ACTION2"}]),
                    ]
                else:
                    calls = [_commit_call("c3", [{"action": "ACTION3"}])]
                return {"text": "", "tool_calls": calls}

        with TemporaryDirectory() as td:
            agent = Stub()
            actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
            agent.reset("commit-parallel-reject", actions, ws_root=td)
            choice = agent.choose_action([], _frame([[0]]), actions)

            assert choice.action == GameAction.ACTION3
            assert agent.calls == 2
            assert any(
                "submit exactly one commit_actions tool call" in item.get("result", "")
                for item in choice.reasoning["tool_trace"]
            )
            assert choice.reasoning["commit_id"] == "commit_00001"
    finally:
        _restore_env(old)


def test_step_that_returns_to_its_start_grid_is_not_called_a_no_op() -> None:
    """A step whose transition showed other frames is not reported as "blocked move or no-op"."""
    old = _set_env()
    os.environ["TYCHO_ANIMATION_SUMMARY"] = "0"
    try:
        from tycho.agent.agent import TychoAgent

        class Stub(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                if self.calls == 0:
                    call = _commit_call("c1", [{"action": "ACTION1"}, {"action": "ACTION2"}])
                else:
                    call = _commit_call("c2", [{"action": "ACTION3"}])
                return {"text": "", "tool_calls": [call]}

        with TemporaryDirectory() as td:
            agent = Stub()
            actions = [GameAction.ACTION1, GameAction.ACTION2, GameAction.ACTION3]
            agent.reset("commit-transient", actions, ws_root=td)
            start = [[0, 0], [0, 0]]

            agent.choose_action([], _frame(start), actions)
            # ACTION1: a piece moves out and snaps back; the last frame is the start grid again.
            agent.choose_action([], _frames([[[1, 0], [0, 0]], [[0, 1], [0, 0]], start]), actions)
            # ACTION2: one frame, identical to the grid before it.
            third = agent.choose_action([], _frame(start), actions)

            text = _history_text(agent.history)
            assert (
                "1. ACTION1: changed=0 (final grid equals the start grid; 2 intermediate frame(s) "
                "differed) animation_frames=3."
            ) in text
            assert "2. ACTION2: changed=0 (no cells changed: blocked move or no-op)." in text
            observations = third.reasoning["previous_commit_result"]["observations"]
            assert observations[0]["animation"]["frames_differing_from_final"] == 2
            assert observations[0]["delta"] == {"changed": 0, "bbox": None}
            assert not observations[1]["animation"]
    finally:
        _restore_env(old)


def test_unchanged_step_wording_depends_on_the_recorded_frames() -> None:
    from tycho.agent.action_commit import frames_differing_from, macro_result_text

    def line(animation) -> str:
        commit = {"id": "c1", "guard": "none", "actions": ["ACTION6"], "observations": [{
            "index": 0, "action": "ACTION6", "row": 3, "col": 4,
            "delta": {"changed": 0, "bbox": None}, "animation": animation,
        }]}
        return macro_result_text(commit).splitlines()[1]

    assert line({}) == "1. ACTION6(row=3,col=4): changed=0 (no cells changed: blocked move or no-op)."
    # Several returned frames, all equal to the final grid: still nothing observed to change.
    assert line({"original_frame_count": 4, "unique_frame_count": 1,
                 "frames_differing_from_final": 0}) == (
        "1. ACTION6(row=3,col=4): changed=0 (no cells changed: blocked move or no-op) "
        "animation_frames=4.")
    assert line({"original_frame_count": 8, "unique_frame_count": 8,
                 "frames_differing_from_final": 7}) == (
        "1. ACTION6(row=3,col=4): changed=0 (final grid equals the start grid; 7 intermediate "
        "frame(s) differed) animation_frames=8.")
    # A record written before the count existed still does not claim a no-op.
    assert line({"original_frame_count": 8, "unique_frame_count": 5}) == (
        "1. ACTION6(row=3,col=4): changed=0 (final grid equals the start grid; intermediate "
        "frames differed) animation_frames=8.")

    final = [[0, 0], [0, 0]]
    assert frames_differing_from([[[1, 0], [0, 0]], final, [[0, 0], [0, 2]], final], final) == 2
    assert frames_differing_from([final, final], final) == 0
