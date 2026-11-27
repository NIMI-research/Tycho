"""The [verify state] block handed to the world-model builder, run for real in a workspace."""

from __future__ import annotations

import ast
from textwrap import dedent

from tycho.agent.builder import _VERIFY_STATE_PROBE, _verify_state
from tycho.workspace.agent_tools import ToolExecutor
from tycho.workspace.sandbox import PythonSandbox, SandboxError
from tycho.workspace.workspace import GameWorkspace


_MODEL = dedent(
    """
    import numpy as np

    def init_state(grid, level):
        return int(np.asarray(grid)[0, 0])

    def actions(state):
        return [{"action": "ACTION1", "row": None, "col": None}]

    def transition(state, action):
        return state + 1

    def render(state):
        return np.asarray([[state]], dtype=np.int16)

    def outcome(state):
        return OUTCOME
    """
)


def _executor(tmp_path, outcome_expr: str):
    ws = GameWorkspace("verify-state", root=str(tmp_path), render=False,
                       available_actions=["ACTION1"])
    for turn in range(4):
        ws.record([[turn]], level=0, turn_in_level=turn,
                  action="ACTION1" if turn else None, available=["ACTION1"])
    ws.write_file("world_model.py", _MODEL.replace("OUTCOME", outcome_expr))
    return ToolExecutor(ws, wm_feedback_enabled=False,
                        python_sandbox=PythonSandbox(runtime="host"))


def test_verify_state_probe_script_compiles() -> None:
    ast.parse(_VERIFY_STATE_PROBE)


def test_false_level_complete_is_reported_before_any_terminal_is_observed(tmp_path) -> None:
    # Dynamics are exact, no level was finished and nothing died, but outcome() claims a win on
    # ordinary decision frames. The block must show the count the too-loose kickoff refers to.
    executor = _executor(tmp_path, '"level_complete" if state >= 2 else "ongoing"')
    text, coords = _verify_state(executor)

    assert coords is None
    assert "no level_complete or GAME_OVER terminal observed yet" in text
    assert "outcome channel (decision states only): decision-state false level_complete=0.50 (want 0.00)" in text
    assert "decision-state false game_over=0.00 (want 0.00)" in text
    assert "LEVEL_COMPLETE TOO LOOSE (labels a decision state as a win)" in text
    assert "outcome() says level_complete before the level ended: L0 turn 2" in text


def test_clean_outcome_before_any_terminal_reads_ok(tmp_path) -> None:
    text, _ = _verify_state(_executor(tmp_path, '"ongoing"'))
    assert ("outcome channel (decision states only): decision-state false level_complete=0.00 "
            "(want 0.00), decision-state false game_over=0.00 (want 0.00) — OK") in text
    assert "TOO LOOSE" not in text


def test_death_line_uses_the_attempt_frame_not_the_action_count(tmp_path) -> None:
    executor = _executor(tmp_path, '"game_over" if state >= 4 else "ongoing"')
    executor.ws.record_game_over(
        level=0, turn_in_level=17, action="ACTION1", prev_grid=[[3]], game_over_grid=[[9]],
    )
    text, _ = _verify_state(executor)
    assert "L0 ACTION1 from the turn 3 frame of its attempt -> GAME_OVER" in text
    assert "turn 17" not in text


def test_sandbox_failure_becomes_an_explanatory_line() -> None:
    class Broken:
        def _run_python(self, code, timeout=30):
            raise SandboxError("could not stop timed-out workspace container")

    text, coords = _verify_state(Broken())
    assert coords is None
    assert text.startswith("[verify state] unavailable: the verification probe could not be run "
                           "(SandboxError: could not stop timed-out workspace container).")
    assert "This says nothing about world_model.py" in text


def test_verify_script_and_save_feedback_label_a_death_with_the_attempt_frame(tmp_path) -> None:
    executor = _executor(tmp_path, '"game_over" if state >= 4 else "ongoing"')
    executor.ws.record_game_over(
        level=0, turn_in_level=17, action="ACTION1", prev_grid=[[3]], game_over_grid=[[9]],
    )
    verify_text = executor._run_python("python verify.py", timeout=60)
    feedback_text = ToolExecutor(
        executor.ws, python_sandbox=PythonSandbox(runtime="host")
    )._wm_feedback("world_model.py")
    for text in (verify_text, feedback_text):
        assert "L0 ACTION1 from the turn 3 frame of its attempt -> GAME_OVER" in text
        assert "turn 17" not in text
