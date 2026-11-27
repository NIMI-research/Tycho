"""plan.py as the model runs it: statuses, arguments, and what a run leaves on disk."""

from __future__ import annotations

from textwrap import dedent

import pytest

from tycho.workspace.agent_tools import ToolExecutor
from tycho.workspace.sandbox import PythonSandbox
from tycho.workspace.workspace import GameWorkspace

# ACTION1 advances a counter shown in the single cell; the level is complete at 2.
WORLD_MODEL = dedent(
    """
    from dataclasses import dataclass
    import numpy as np

    TRANSITION_RETURNS_NEW_STATE = True
    GOAL = 2

    @dataclass
    class State:
        pos: int

    def init_state(grid, level):
        return State(pos=int(np.asarray(grid)[0, 0]))

    def actions(state):
        return [{"action": "ACTION1", "row": None, "col": None}]

    def transition(state, action):
        return State(pos=state.pos + 1)

    def render(state):
        return np.asarray([[state.pos]], dtype=np.int16)

    def outcome(state):
        return "level_complete" if state.pos >= GOAL else "ongoing"

    def heuristic(state):
        return max(0, GOAL - state.pos)
    """
).strip()


@pytest.fixture
def workspace(tmp_path):
    ws = GameWorkspace("plan-script", root=str(tmp_path), render=False, available_actions=["ACTION1"])
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1"])
    ws.write_file("world_model.py", WORLD_MODEL)
    return ws


def _run(ws, *args: str):
    result = PythonSandbox(runtime="host").run_script(ws.dir, ws.dir / "plan.py", timeout=20, args=args)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _artifact(ws):
    return ws.dir / "notes" / "validated_plan.json"


@pytest.mark.parametrize("returned", ["[]", "None"])
def test_custom_planner_without_a_plan_has_its_own_status(workspace, returned) -> None:
    """An empty list read "rejected_by_canonical_replay ... 0/0 step(s)", None "no_plan_within_budget"."""
    workspace.write_file("planner.py", f"def plan(world_model, start_state):\n    return {returned}\n")

    out = _run(workspace, "auto")

    assert "PLANNER_STATUS: no_plan_custom_planner (elapsed_s=" in out
    assert ("Interpretation: planner.py's plan(world_model, start_state) returned no plan (None or "
            "an empty list). No generic search was run and no node budget was involved.") in out
    assert "rejected_by_canonical_replay" not in out
    assert "0/0 step(s)" not in out
    assert "no_plan_within_budget" not in out
    assert not _artifact(workspace).exists()


def test_custom_plan_that_misses_the_goal_is_still_rejected_by_replay(workspace) -> None:
    workspace.write_file(
        "planner.py", "def plan(world_model, start_state):\n    return [{'action': 'ACTION1'}]\n")

    out = _run(workspace)

    assert "PLANNER_STATUS: rejected_by_canonical_replay" in out
    assert "PLANNER_VALIDATION: goal_not_reached after 1/1 step(s)" in out


def test_empty_custom_plan_at_a_completed_state_is_not_a_failure(workspace) -> None:
    workspace.write_file("world_model.py", WORLD_MODEL.replace("GOAL = 2", "GOAL = 0"))
    workspace.write_file("planner.py", "def plan(world_model, start_state):\n    return []\n")

    assert "PLANNER_STATUS: already_at_level_complete according to outcome()" in _run(workspace)


def test_header_says_which_search_runs_and_whether_the_node_budget_applies(workspace) -> None:
    assert _run(workspace, "astar").splitlines()[0] == (
        "PLANNER_COMMAND: python plan.py astar (max_nodes=20000)")
    assert _run(workspace).splitlines()[0] == "PLANNER_COMMAND: python plan.py auto (max_nodes=20000)"

    workspace.write_file(
        "planner.py", "def plan(world_model, start_state):\n    return [{'action': 'ACTION1'}] * 2\n")
    custom = _run(workspace)
    assert custom.splitlines()[0] == (
        "PLANNER_COMMAND: python plan.py auto (custom planner.py; max_nodes does not apply)")
    assert "PLANNER_STATUS: plan_found" in custom
    # An explicit generic method still bypasses planner.py and has a node budget.
    assert _run(workspace, "bfs").splitlines()[0] == "PLANNER_COMMAND: python plan.py bfs (max_nodes=20000)"


@pytest.mark.parametrize("args", [("--help",), ("-h",), ("astar", "--help")])
def test_help_prints_the_usage_and_searches_nothing(workspace, args) -> None:
    _run(workspace)
    before = _artifact(workspace).read_text()

    out = _run(workspace, *args)

    assert out.startswith("Usage: python plan.py [auto|astar|bfs|subgoals]")
    assert "PLANNER_STATUS" not in out and "PLANNER_COMMAND" not in out
    assert _artifact(workspace).read_text() == before


@pytest.mark.parametrize("args", [("custom",), ("--max-nodes", "50000"), ("astar", "bfs"), ("",)])
def test_unknown_arguments_are_refused_instead_of_running_a_search(workspace, args) -> None:
    """They start no search and leave the plan on disk as it is."""
    _run(workspace)
    before = _artifact(workspace).read_text()

    out = _run(workspace, *args)

    assert out.splitlines()[0] == f"PLANNER_COMMAND: python plan.py {' '.join(args)}"
    assert ("PLANNER_STATUS: not_run_unknown_argument — nothing was searched and "
            "notes/validated_plan.json is unchanged") in out
    assert "Usage: python plan.py [auto|astar|bfs|subgoals]" in out
    assert "plan_found" not in out and "PLANNER_EXPANDED_NODES" not in out
    assert _artifact(workspace).read_text() == before


def test_importing_plan_runs_no_search(workspace) -> None:
    _run(workspace)
    before = _artifact(workspace).read_text()
    executor = ToolExecutor(workspace, wm_feedback_enabled=False,
                            python_sandbox=PythonSandbox(runtime="host"))

    out = executor.execute("run_python", {"code": "import plan\nprint('imported', plan.METHODS)"})

    assert out == "imported ('auto', 'astar', 'bfs', 'subgoals')\n"
    assert _artifact(workspace).read_text() == before
    # Run as a script, through the tool's `python plan.py` form, it still plans.
    assert "PLANNER_STATUS: plan_found" in executor.execute("run_python", {"code": "python plan.py"})


def test_a_run_says_when_it_discarded_the_previous_plan(workspace) -> None:
    first = _run(workspace)
    assert "PLANNER_STATUS: plan_found" in first
    assert "PLANNER_PREVIOUS_PLAN" not in first          # nothing to discard on the first run
    assert _artifact(workspace).exists()

    # The model changes so that no plan exists any more: the earlier plan is gone, and said so.
    workspace.write_file("world_model.py", WORLD_MODEL.replace(
        "return State(pos=state.pos + 1)", "return State(pos=state.pos)"))
    second = _run(workspace, "astar")

    assert second.splitlines()[1] == (
        "PLANNER_PREVIOUS_PLAN: discarded — notes/validated_plan.json from an earlier run was "
        "removed; a new one is written only if this run validates a plan")
    assert "PLANNER_STATUS: no_plan_exhausted" in second
    assert not _artifact(workspace).exists()
