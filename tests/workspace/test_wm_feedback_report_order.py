"""Automatic edit feedback leads with the current level and condenses every other level.

The verdicts themselves are unchanged; these tests pin only how they are presented.
"""

from __future__ import annotations

from textwrap import dedent

import numpy as np

from tycho.workspace.agent_tools import ToolExecutor
from tycho.workspace.sandbox import PythonSandbox
from tycho.workspace.workspace import GameWorkspace

ACTIONS = ["ACTION1"]


def _grid(pos: int, level: int) -> list[list[int]]:
    grid = np.zeros((6, 6), dtype=int)
    grid[0, :] = 5
    grid[5, level] = 3
    grid[2, pos] = 9
    return grid.tolist()


def _workspace(tmp_path, *, terminal_extra: bool = False,
               current_moves: tuple[int, ...] = (1, 2)) -> GameWorkspace:
    """Two solved levels and two moves on level 2; a marker moves right once per ACTION1."""
    ws = GameWorkspace("report-order", root=str(tmp_path), render=False, available_actions=ACTIONS)
    for level in (0, 1):
        ws.record(_grid(0, level), level=level, turn_in_level=0, available=ACTIONS)
        for turn in (1, 2, 3):
            ws.record(_grid(turn, level), level=level, turn_in_level=turn, action="ACTION1",
                      available=ACTIONS)
        terminal = np.array(_grid(4, level))
        if terminal_extra:
            terminal[4, 4] = 7
        ws.record_terminal(level=level, terminal_grid=terminal.tolist(), action="ACTION1")
        ws.record_solved(level=level, action="ACTION1")
        ws.new_level()
    ws.record(_grid(0, 2), level=2, turn_in_level=0, available=ACTIONS)
    for turn in current_moves:
        ws.record(_grid(turn, 2), level=2, turn_in_level=turn, action="ACTION1", available=ACTIONS)
    return ws


_HEAD = """
from dataclasses import dataclass
import numpy as np
import wmlib

@dataclass
class State:
    grid: np.ndarray
    level: int

def init_state(grid0, level):
    return State(grid=np.asarray(grid0).copy(), level=int(level))

def actions(state):
    return [{"action": "ACTION1", "row": None, "col": None}]

def render(state):
    return state.grid

def outcome(state):
    (r, c), = np.argwhere(state.grid == 9)
    return "level_complete" if c >= 4 else "ongoing"
"""
_MOVES_RIGHT = """
def transition(state, action):
    s = wmlib.clone(state)
    (r, c), = np.argwhere(s.grid == 9)
    if c + 1 < s.grid.shape[1]:
        s.grid[r, c] = 0; s.grid[r, c + 1] = 9
    return s
"""
_MOVES_DOWN = """
def transition(state, action):
    s = wmlib.clone(state)
    (r, c), = np.argwhere(s.grid == 9)
    if r + 1 < s.grid.shape[0]:
        s.grid[r, c] = 0; s.grid[r + 1, c] = 9
    return s
"""


def _feedback(ws: GameWorkspace, model: str) -> str:
    return ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host")).execute(
        "write_file", {"path": "world_model.py", "content": dedent(model)})


def test_wrong_model_reports_the_current_level_before_older_levels(tmp_path) -> None:
    feedback = _feedback(_workspace(tmp_path), _HEAD + _MOVES_DOWN)
    lines = feedback.split("[auto world-model feedback]\n", 1)[1].splitlines()

    assert lines[1] == "CURRENT_LEVEL: L2"
    assert "CURRENT_LEVEL_DYNAMICS_STATUS: fail — matched 0 / evaluated 2 / observed 2 transitions" in feedback
    current = feedback.index("    first divergence: L2 resulting frame turn 1 action ACTION1")
    all_levels = feedback.index("ALL_LEVELS (L0-L2): ")
    older = feedback.index("  first older-level divergence: L0 resulting frame turn 1 action ACTION1")
    assert current < all_levels < older

    # The all-level totals are one line; one divergence per scope, not one per level.
    assert (
        "DYNAMICS_STATUS: fail (simulation_accuracy 0.00: matched 0 / evaluated 8 / observed 8 "
        "transitions; failing: L0=0.00, L1=0.00, L2=0.00)"
    ) in feedback
    assert feedback.count("first divergence:") == 1
    assert feedback.count("first older-level divergence:") == 1
    assert "REPAIR_FOCUS: current_level_dynamics — " in feedback
    assert "PLANNER_STATUS: not_run_current_level_dynamics_failed" in feedback


def test_verified_model_condenses_all_levels_to_one_line(tmp_path) -> None:
    feedback = _feedback(_workspace(tmp_path), _HEAD + _MOVES_RIGHT)

    assert "CURRENT_LEVEL_DYNAMICS_STATUS: pass — matched 2 / evaluated 2 / observed 2 transitions" in feedback
    assert (
        "ALL_LEVELS (L0-L2): INITIAL_RENDER_STATUS: pass; DYNAMICS_STATUS: pass (simulation_accuracy 1.00: "
        "matched 8 / evaluated 8 / observed 8 transitions); OUTCOME_STATUS: pass (2 level_complete, 0 game_over "
        "terminal(s)); TERMINAL_RENDER_STATUS: pass"
    ) in feedback
    assert "older-level" not in feedback
    assert "NEXT_STEP_FOCUS: plan_or_act — " in feedback
    assert "PLANNER_STATUS: plan_found (length=2" in feedback
    assert "first_actions = ACTION1, ACTION1" in feedback


def test_fresh_level_focus_names_an_older_mismatch_only_when_one_exists(tmp_path) -> None:
    """Level 2 has no transition yet. Nothing fails on the older levels with the right model."""
    clean = _feedback(_workspace(tmp_path / "clean", current_moves=()), _HEAD + _MOVES_RIGHT)

    assert "CURRENT_LEVEL_DYNAMICS_STATUS: unobserved" in clean
    assert "DYNAMICS_STATUS: pass" in clean and "OUTCOME_STATUS: pass" in clean
    assert "TERMINAL_RENDER_STATUS: pass" in clean
    assert ("NEXT_STEP_FOCUS: explore_current_level — current level has no graded transition "
            "evidence yet; no older-level check fails") in clean
    assert "older-level mismatch remains visible" not in clean

    # The clause stays when an older level really fails, on any channel.
    wrong_dynamics = _feedback(_workspace(tmp_path / "dyn", current_moves=()), _HEAD + _MOVES_DOWN)
    assert "DYNAMICS_STATUS: fail" in wrong_dynamics
    assert ("NEXT_STEP_FOCUS: explore_current_level — current level has no graded transition "
            "evidence yet; older-level mismatch remains visible") in wrong_dynamics
    wrong_terminal = _feedback(
        _workspace(tmp_path / "term", terminal_extra=True, current_moves=()), _HEAD + _MOVES_RIGHT)
    assert "DYNAMICS_STATUS: pass" in wrong_terminal
    assert "TERMINAL_RENDER_STATUS: fail" in wrong_terminal
    assert ("NEXT_STEP_FOCUS: explore_current_level — current level has no graded transition "
            "evidence yet; older-level mismatch remains visible") in wrong_terminal


def test_terminal_render_failure_says_which_cells_differed(tmp_path) -> None:
    feedback = _feedback(_workspace(tmp_path, terminal_extra=True), _HEAD + _MOVES_RIGHT)

    assert "TERMINAL_RENDER_STATUS: fail" in feedback
    assert (
        "first older-level terminal-render mismatch: L0 pre-action frame turn 3: 1 claimed cell(s) differ: "
        "(4,4) predicted 0 observed 7 (+1 more level(s))"
    ) in feedback
    # An older-level render mismatch does not withhold the current-level planner result.
    assert "PLANNER_STATUS: plan_found" in feedback
    assert "PRIOR_LEVEL_WARNINGS:" in feedback


def test_verify_outcome_records_terminal_render_mismatch_cells(tmp_path, monkeypatch) -> None:
    import importlib.util
    import sys

    ws = _workspace(tmp_path, terminal_extra=True)
    (ws.dir / "world_model.py").write_text(dedent(_HEAD + _MOVES_RIGHT))
    monkeypatch.chdir(ws.dir)
    monkeypatch.syspath_prepend(str(ws.dir))
    for name in ("wmlib", "world_model"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    spec = importlib.util.spec_from_file_location("wmlib", ws.dir / "wmlib.py")
    wmlib = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "wmlib", wmlib)
    spec.loader.exec_module(wmlib)
    import world_model

    result = wmlib.verify_outcome(world_model)
    assert result["terminal_render_ok"] is False
    assert result["terminal_render_mismatches"] == [
        {"level": 0, "turn": 3, "n_cells": 1, "cells": [[4, 4, 0, 7]]},
        {"level": 1, "turn": 3, "n_cells": 1, "cells": [[4, 4, 0, 7]]},
    ]
    monkeypatch.delitem(sys.modules, "world_model", raising=False)
