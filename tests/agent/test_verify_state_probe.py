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
    assert "outcome() says level_complete before the level ended: L0 decision frame turn 2" in text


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


# A 16x16 board: row 0 shows a three-digit counter that ACTION1 advances; every other cell is 0.
_COUNTER_MODEL = dedent(
    """
    import numpy as np

    TRANSITION_RETURNS_NEW_STATE = True

    def init_state(grid, level):
        g = np.asarray(grid)
        return int(g[0, 0]) * 256 + int(g[0, 1]) * 16 + int(g[0, 2])

    def actions(state):
        return [{"action": "ACTION1", "row": None, "col": None}]

    def transition(state, action):
        return state + 1

    def render(state):
        g = np.zeros((16, 16), dtype=np.int16)
        g[0, 0], g[0, 1], g[0, 2] = state // 256, (state // 16) % 16, state % 16
        return g

    def outcome(state):
        return "level_complete" if state >= WIN_AT else "ongoing"
    """
)


def _counter_grid(value: int, extra: tuple[int, int, int] | None = None) -> list[list[int]]:
    grid = [[0] * 16 for _ in range(16)]
    grid[0][0], grid[0][1], grid[0][2] = value // 256, (value // 16) % 16, value % 16
    if extra is not None:
        row, col, colour = extra
        grid[row][col] = colour
    return grid


def _counter_executor(tmp_path, *, turns: int, glitch_at: int | None = None,
                      terminal_extra: bool = False, win_at: int = 10_000):
    ws = GameWorkspace("verify-rounding", root=str(tmp_path), render=False,
                       available_actions=["ACTION1"])
    for turn in range(turns + 1):
        extra = (15, 15, 9) if turn == glitch_at else None
        ws.record(_counter_grid(turn, extra), level=0, turn_in_level=turn,
                  action="ACTION1" if turn else None, available=["ACTION1"])
    if terminal_extra:
        ws.record_terminal(0, _counter_grid(turns + 1, (8, 8, 7)), action="ACTION1")
        ws.record_solved(0, "ACTION1")
    ws.write_file("world_model.py", _COUNTER_MODEL.replace("WIN_AT", str(win_at)))
    return ToolExecutor(ws, wm_feedback_enabled=False,
                        python_sandbox=PythonSandbox(runtime="host"))


def test_almost_perfect_dynamics_are_not_printed_as_one(tmp_path) -> None:
    """299 of 300 graded transitions match: 0.9967 is not shown as simulation_accuracy=1.00."""
    executor = _counter_executor(tmp_path, turns=300, glitch_at=150)

    kickoff, coords = _verify_state(executor)
    assert coords == (0, 150)
    assert ("[verify state] simulation_accuracy=<1.00; dynamics replay "
            "matched=299/evaluated=300/observed=300 current-attempt transitions") in kickoff
    assert "per-level: L0=<1.00" in kickoff
    assert "current level L0: simulation_accuracy=<1.00; matched=299/evaluated=300/observed=300" in kickoff
    assert "cell_accuracy=<1.000 strict full-grid diagnostic" in kickoff
    assert "simulation_accuracy=1.00" not in kickoff

    feedback = ToolExecutor(
        executor.ws, python_sandbox=PythonSandbox(runtime="host")
    )._wm_feedback("world_model.py")
    assert ("DYNAMICS_STATUS: fail (simulation_accuracy <1.00: matched 299 / evaluated 300 / "
            "observed 300 transitions; failing: L0=<1.00)") in feedback
    assert "simulation_accuracy 1.00" not in feedback

    verify = executor._run_python("python verify.py", timeout=60)
    assert ("DYNAMICS: simulation_accuracy=<1.00; matched=299/evaluated=300/observed=300 "
            "current-attempt transitions") in verify
    assert "simulation_accuracy <1.00  <- exact full-grid match rate; drive to 1.00" in verify
    assert "per-level: L0=<1.00" in verify


def test_exact_rates_are_still_printed_as_one_and_zero(tmp_path) -> None:
    executor = _counter_executor(tmp_path, turns=6)

    kickoff, coords = _verify_state(executor)
    assert coords is None
    assert ("[verify state] simulation_accuracy=1.00; dynamics replay "
            "matched=6/evaluated=6/observed=6 current-attempt transitions") in kickoff
    assert "decision-state false level_complete=0.00 (want 0.00)" in kickoff


def test_kickoff_terminal_mismatch_names_the_cells_and_does_not_round_to_one(tmp_path) -> None:
    """One of 256 terminal cells differs: `cell=1.00` hid it and the kickoff listed no cell."""
    executor = _counter_executor(tmp_path, turns=3, terminal_extra=True, win_at=4)

    kickoff, _ = _verify_state(executor)

    assert "TERMINAL RENDER MISMATCH" in kickoff
    assert "terminal render: exact=0.00 coverage=1.00 complete: render() claimed every cell cell=<1.00 —" in kickoff
    assert "    L0 pre-action frame turn 3: 1 claimed cell(s) differ: (8,8) predicted 0 observed 7" in kickoff
    assert "cell=1.00" not in kickoff

    feedback = ToolExecutor(
        executor.ws, python_sandbox=PythonSandbox(runtime="host")
    )._wm_feedback("world_model.py")
    # The edit feedback already listed the cells; the two reports now agree.
    assert "L0 pre-action frame turn 3: 1 claimed cell(s) differ: (8,8) predicted 0 observed 7" in feedback

    verify = executor._run_python("python verify.py", timeout=60)
    assert "OUTCOME terminal render: exact=0.00 (want 1.00)" in verify
    assert "cell=<1.00 — your modeled terminal differs" in verify
