"""Auto-feedback planner should stay usable for the current level.

Prior-level outcome mistakes should remain visible as warnings, but they should not suppress a
current-level planner probe when current-level dynamics are verified and current-level outcome evidence is
not falsified.
"""

from __future__ import annotations

from textwrap import dedent

from tycho.workspace.agent_tools import ToolExecutor
from tycho.workspace.sandbox import PythonSandbox
from tycho.workspace.workspace import GameWorkspace


WORLD_MODEL = dedent(
    """
    from dataclasses import dataclass
    import numpy as np

    @dataclass
    class State:
        level: int
        pos: int

    def init_state(grid, level):
        return State(level=int(level), pos=int(np.asarray(grid)[0, 0]))

    def actions(state):
        return [{"action": "ACTION1", "row": None, "col": None}]

    def transition(state, action):
        return State(level=state.level, pos=state.pos + 1)

    def render(state):
        return np.asarray([[state.pos]], dtype=np.int16)

    def outcome(state):
        if state.level == 0:
            return "ongoing"  # deliberately misses the already observed level-0 terminal
        return "level_complete" if state.pos >= 2 else "ongoing"
    """
).strip()


def test_auto_feedback_planner_runs_when_only_prior_level_outcome_failed(tmp_path, monkeypatch) -> None:
    ws = GameWorkspace(
        "planner-scope",
        root=str(tmp_path),
        render=False,
        available_actions=["ACTION1"],
    )
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1"])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=["ACTION1"])
    ws.record_terminal(level=0, terminal_grid=[[2]], action="ACTION1")
    ws.record_solved(level=0, action="ACTION1")
    ws.new_level()
    ws.record([[0]], level=1, turn_in_level=0, available=["ACTION1"])
    ws.record([[1]], level=1, turn_in_level=1, action="ACTION1", available=["ACTION1"])

    feedback = ToolExecutor(
        ws,
        python_sandbox=PythonSandbox(runtime="host"),
    ).execute("write_file", {"path": "world_model.py", "content": WORLD_MODEL})

    checks = {
        "global_outcome_failure_visible": "OUTCOME_STATUS: fail" in feedback,
        "current_outcome_not_falsified": "CURRENT_LEVEL_OUTCOME_STATUS: unobserved" in feedback,
        "current_level_focus": "NEXT_STEP_FOCUS: plan_or_act_on_current_level" in feedback,
        "prior_warning_present": "PRIOR_LEVEL_WARNINGS:" in feedback,
        "planner_still_runs": "PLANNER_PROBE:" in feedback and "PLANNER_STATUS: plan_found" in feedback,
        "planner_first_action": "PLANNER_FIRST_ACTION: ACTION1" in feedback,
    }
    assert all(checks.values()), {"checks": checks, "feedback": feedback}


UNBOUNDED_MODEL = dedent(
    """
    from dataclasses import dataclass
    import numpy as np

    @dataclass
    class State:
        pos: int
        steps: int

    def init_state(grid, level):
        return State(pos=int(np.asarray(grid)[0, 0]), steps=0)

    def actions(state):
        return [{"action": "ACTION1", "row": None, "col": None},
                {"action": "ACTION2", "row": None, "col": None}]

    def transition(state, action):
        # ACTION2 only advances a hidden counter, so the reachable state space never closes.
        if action["action"] == "ACTION1":
            return State(pos=state.pos + 1, steps=state.steps)
        return State(pos=state.pos, steps=state.steps + 1)

    def render(state):
        return np.asarray([[state.pos]], dtype=np.int16)

    def outcome(state):
        return "ongoing"
    """
).strip()


def _one_level_workspace(tmp_path) -> GameWorkspace:
    ws = GameWorkspace(
        "planner-limits", root=str(tmp_path), render=False, available_actions=["ACTION1", "ACTION2"]
    )
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1", "ACTION2"])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=["ACTION1", "ACTION2"])
    return ws


def test_planner_timeout_keeps_the_verification_report(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TYCHO_AUTO_PLAN_TIMEOUT_S", "1")
    monkeypatch.setenv("TYCHO_AUTO_PLAN_MAX_NODES", "100000000")
    feedback = ToolExecutor(
        _one_level_workspace(tmp_path), python_sandbox=PythonSandbox(runtime="host"),
    ).execute("write_file", {"path": "world_model.py", "content": UNBOUNDED_MODEL})

    assert "CURRENT_LEVEL_DYNAMICS_STATUS: pass" in feedback
    assert "max_nodes=100000000, timeout 1.0 s" in feedback
    assert "PLANNER_STATUS: planner_timeout" in feedback
    assert "run_python did not finish" not in feedback


def test_planner_is_skipped_when_verification_used_the_probe_budget(tmp_path, monkeypatch) -> None:
    import time

    import tycho.workspace.agent_tools as agent_tools

    executor = ToolExecutor(_one_level_workspace(tmp_path), python_sandbox=PythonSandbox(runtime="host"))
    # 5.3 s for the whole probe: less than the planner's exit margin plus a useful search.
    monkeypatch.setattr(agent_tools, "WM_FEEDBACK_TIMEOUT_S", 5.3)
    started = time.monotonic()
    feedback = executor.execute("write_file", {"path": "world_model.py", "content": UNBOUNDED_MODEL})

    assert time.monotonic() - started < 5.0
    assert "CURRENT_LEVEL_DYNAMICS_STATUS: pass" in feedback
    assert "PLANNER_STATUS: planner_timeout (elapsed_s=0.00)" in feedback
    assert "run_python did not finish" not in feedback


GOAL_AT_TWO_MODEL = WORLD_MODEL.replace(
    """    if state.level == 0:
        return "ongoing"  # deliberately misses the already observed level-0 terminal
""",
    "",
)
assert GOAL_AT_TWO_MODEL != WORLD_MODEL


def _artifact_workspace(tmp_path, name="planner-artifact"):
    ws = GameWorkspace(name, root=str(tmp_path), render=False, available_actions=["ACTION1"])
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1"])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=["ACTION1"])
    executor = ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"))
    return ws, executor, ws.dir / "notes" / "validated_plan.json"


# Fields that say where a recorded plan starts and what it was validated against.
_ANCHOR_FIELDS = (
    "schema_version", "status", "start", "world_model_sha256", "plan_length", "actions",
    "expected_grid_sha256", "validation",
)


def test_automatic_search_records_the_plan_it_finds_like_plan_py(tmp_path) -> None:
    """The search after an edit validates and records its plan; plan.py is not needed for that."""
    import json

    ws, executor, artifact = _artifact_workspace(tmp_path)

    feedback = executor.execute("write_file", {"path": "world_model.py", "content": GOAL_AT_TWO_MODEL})

    assert "PLANNER_STATUS: plan_found (length=1" in feedback
    assert "PLANNER_VALIDATION: canonical_replay=pass; final_outcome=level_complete" in feedback
    assert ("PLANNER_ARTIFACT: notes/validated_plan.json — recorded by this automatic search "
            "(generic astar search), 1 action(s) from L0 turn 1; the file holds the whole plan. It "
            "replaces any earlier recorded plan, and the plan-tracking hints follow it. Run python "
            "plan.py only for a different search or a custom planner.py.") in feedback
    assert "does not validate or record a plan" not in feedback
    recorded = json.loads(artifact.read_text())
    assert recorded["method"] == "astar"
    assert recorded["recorded_by"] == "automatic search after a world_model.py edit"
    # The plan-tracking hint follows the artifact without a plan.py run.
    assert ws.validated_plan_hint([[1]], level=0, turn=1, available=["ACTION1"]) == (
        "Validated plan continuation: observed trajectory matches 0/1 action(s); next action is "
        "ACTION1. Stop and re-plan on any later divergence.")

    # plan.py writes the same artifact: same anchor, same model hash, same plan and predictions.
    planned = executor.execute("run_python", {"code": "python plan.py astar"})
    assert "PLANNER_ARTIFACT: notes/validated_plan.json" in planned
    by_plan_py = json.loads(artifact.read_text())
    assert {k: by_plan_py[k] for k in _ANCHOR_FIELDS} == {k: recorded[k] for k in _ANCHOR_FIELDS}
    assert set(recorded) - set(by_plan_py) == {"recorded_by"}
    assert "recorded_by" not in by_plan_py


def test_recorded_plan_names_the_generic_search_when_a_custom_planner_exists(tmp_path) -> None:
    ws, executor, artifact = _artifact_workspace(tmp_path)
    ws.write_file("planner.py", "def plan(world_model, start_state):\n    return None\n")

    feedback = executor.execute("write_file", {"path": "world_model.py", "content": GOAL_AT_TWO_MODEL})

    assert ("recorded by this automatic search (generic astar search; the planner.py in this "
            "workspace was not used), 1 action(s) from L0 turn 1;") in feedback
    assert artifact.exists()


def test_automatic_search_only_reports_when_recording_is_switched_off(tmp_path, monkeypatch) -> None:
    """TYCHO_AUTO_PLAN_RECORD=0: the earlier behaviour and its wording."""
    monkeypatch.setenv("TYCHO_AUTO_PLAN_RECORD", "0")
    ws, executor, artifact = _artifact_workspace(tmp_path)

    feedback = executor.execute("write_file", {"path": "world_model.py", "content": GOAL_AT_TWO_MODEL})

    assert "PLANNER_STATUS: plan_found (length=1" in feedback
    assert not artifact.exists()
    assert "PLANNER_VALIDATION" not in feedback
    assert ("PLANNER_ARTIFACT: none — search result only; this automatic search does not validate "
            "or record a plan, and notes/validated_plan.json is unchanged. Run python plan.py to "
            "validate a plan and record it.") in feedback

    planned = executor.execute("run_python", {"code": "python plan.py"})

    assert "PLANNER_STATUS: plan_found" in planned
    assert "PLANNER_ARTIFACT: notes/validated_plan.json" in planned
    assert artifact.exists()


def test_workspace_with_an_earlier_wmlib_keeps_the_report_only_search(tmp_path) -> None:
    """A resumed workspace keeps its wmlib.py; without the recording helper nothing is recorded."""
    ws, executor, artifact = _artifact_workspace(tmp_path)
    wmlib_path = ws.dir / "wmlib.py"
    wmlib_path.write_text(
        wmlib_path.read_text()
        + "\ndel _write_validated_plan, _discard_validated_plan_of_earlier_model\n")

    feedback = executor.execute("write_file", {"path": "world_model.py", "content": GOAL_AT_TWO_MODEL})

    assert "PLANNER_STATUS: plan_found (length=1" in feedback
    assert "this automatic search does not validate or record a plan" in feedback
    assert not artifact.exists()


# No plan exists in this model: the level never completes.
NEVER_COMPLETE_MODEL = GOAL_AT_TWO_MODEL.replace("state.pos >= 2", "state.pos >= 2 and False")
assert NEVER_COMPLETE_MODEL != GOAL_AT_TWO_MODEL
# Wrong on the recorded transition, so verification fails and no search is run.
WRONG_DYNAMICS_MODEL = GOAL_AT_TWO_MODEL.replace("state.pos + 1", "state.pos + 5")
assert WRONG_DYNAMICS_MODEL != GOAL_AT_TWO_MODEL


def test_search_without_a_plan_removes_a_plan_validated_against_an_earlier_model(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("TYCHO_AUTO_PLAN_MAX_NODES", "200")   # the state space never closes
    ws, executor, artifact = _artifact_workspace(tmp_path)
    executor.execute("write_file", {"path": "world_model.py", "content": GOAL_AT_TWO_MODEL})
    assert artifact.exists()

    feedback = executor.execute(
        "write_file", {"path": "world_model.py", "content": NEVER_COMPLETE_MODEL})

    assert "PLANNER_STATUS: no_plan_within_budget" in feedback
    assert ("PLANNER_ARTIFACT: no plan recorded by this search; the earlier "
            "notes/validated_plan.json was removed, because it was validated against an earlier "
            "world_model.py and is out of date") in feedback
    assert not artifact.exists()
    assert ws.validated_plan_hint([[1]], level=0, turn=1, available=["ACTION1"]) is None


def test_search_without_a_plan_keeps_a_plan_validated_against_the_current_model(
    tmp_path, monkeypatch
) -> None:
    ws, executor, artifact = _artifact_workspace(tmp_path)
    goal_at_three = GOAL_AT_TWO_MODEL.replace("state.pos >= 2", "state.pos >= 3")
    assert goal_at_three != GOAL_AT_TWO_MODEL
    monkeypatch.setenv("TYCHO_AUTO_PLAN_MAX_NODES", "1")   # too small for the two-action plan
    first = executor.execute("write_file", {"path": "world_model.py", "content": goal_at_three})
    assert "PLANNER_STATUS: no_plan_within_budget" in first
    assert "PLANNER_ARTIFACT" not in first                  # nothing recorded, nothing to report
    assert "PLANNER_STATUS: plan_found" in executor.execute("run_python", {"code": "python plan.py"})
    before = artifact.read_text()

    again = executor._wm_feedback("world_model.py")         # same model, same small budget

    assert "PLANNER_STATUS: no_plan_within_budget" in again
    assert ("PLANNER_ARTIFACT: no plan recorded by this search; the earlier "
            "notes/validated_plan.json was validated against the current world_model.py and is "
            "left unchanged") in again
    assert artifact.read_text() == before


def test_failed_verification_leaves_a_recorded_plan_untouched(tmp_path) -> None:
    """No search runs when the model fails verification; the probe does not touch the artifact."""
    ws, executor, artifact = _artifact_workspace(tmp_path)
    executor.execute("write_file", {"path": "world_model.py", "content": GOAL_AT_TWO_MODEL})
    before = artifact.read_text()

    feedback = executor.execute(
        "write_file", {"path": "world_model.py", "content": WRONG_DYNAMICS_MODEL})

    assert "PLANNER_PROBE: not run" in feedback
    assert "PLANNER_ARTIFACT" not in feedback
    assert artifact.read_text() == before
    # The plan-tracking hint already reports such a plan as out of date.
    assert ws.validated_plan_hint([[1]], level=0, turn=1, available=["ACTION1"]) == (
        "Validated plan paused: world_model.py changed after validation; re-plan before continuing.")


def test_auto_plan_record_setting_is_registered_and_recorded(monkeypatch) -> None:
    from tycho.config.run_config import BUILTIN_CONFIG_KEYS, _BY_ENV, _flatten, recorded_config
    from tycho.config.settings import TychoSettings
    from tycho.workspace.agent_tools import auto_plan_settings

    name = "TYCHO_AUTO_PLAN_RECORD"
    monkeypatch.delenv(name, raising=False)
    assert TychoSettings.from_env().auto_plan_record is True
    assert auto_plan_settings()[name] == "1"
    key = _BY_ENV[name]
    assert key.default == "1" and key.boolean and key.section == "orchestration"
    assert key in BUILTIN_CONFIG_KEYS
    assert _flatten({"orchestration": {"auto_plan_record": False}}) == {name: False}
    recorded = recorded_config()
    assert recorded["by_section"]["orchestration"][name] == {"value": "1", "source": "default"}

    monkeypatch.setenv(name, "off")
    assert TychoSettings.from_env().auto_plan_record is False
    assert auto_plan_settings()[name] == "0"


NO_CANDIDATES_MODEL = dedent(
    """
    from dataclasses import dataclass
    import numpy as np

    TRANSITION_RETURNS_NEW_STATE = True

    @dataclass
    class State:
        pos: int

    def init_state(grid, level):
        return State(pos=int(np.asarray(grid)[0, 0]))

    def actions(state):
        return []   # no candidates: the planner falls back to its default action set

    def transition(state, action):
        return State(pos=state.pos + (1 if action["action"] == "ACTION1" else 0))

    def render(state):
        return np.asarray([[state.pos]], dtype=np.int16)

    def outcome(state):
        return "level_complete" if state.pos >= 2 else "ongoing"
    """
).strip()


def test_planner_says_when_it_searched_its_default_actions(tmp_path) -> None:
    """actions() returns nothing, yet a plan is found: the output has to say where it came from."""
    ws = GameWorkspace(
        "planner-default-actions", root=str(tmp_path), render=False, available_actions=["ACTION1"]
    )
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1"])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=["ACTION1"])
    executor = ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"))
    note = ("PLANNER_DEFAULT_ACTIONS: actions(state) returned no candidate actions at 1 expanded "
            "state(s); the search used the default set ACTION1-ACTION4 there instead of candidates "
            "from your actions()")

    feedback = executor.execute("write_file", {"path": "world_model.py", "content": NO_CANDIDATES_MODEL})

    # Unchanged: the fallback still finds the plan.
    assert "PLANNER_STATUS: plan_found (length=1" in feedback
    assert "PLANNER_FIRST_ACTION: ACTION1" in feedback
    # New: the fallback is named, and the candidate scan no longer reads "none among 0".
    assert f"  {note}" in feedback
    assert ("MODEL_GAME_OVER_ACTIONS: nothing checked — actions(state) returned no candidate "
            "action from current_state.") in feedback
    assert "none among 0 model candidate action(s)" not in feedback

    for method in ("astar", "bfs", "subgoals"):
        planned = executor.execute("run_python", {"code": f"python plan.py {method}"})
        assert "PLANNER_STATUS: plan_found" in planned, method
        assert f"\n{note}\n" in planned, method


def test_planner_is_silent_about_default_actions_when_the_model_names_candidates(tmp_path) -> None:
    ws = GameWorkspace(
        "planner-own-actions", root=str(tmp_path), render=False, available_actions=["ACTION1"]
    )
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1"])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=["ACTION1"])
    executor = ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"))

    feedback = executor.execute("write_file", {"path": "world_model.py", "content": GOAL_AT_TWO_MODEL})
    planned = executor.execute("run_python", {"code": "python plan.py astar"})

    assert "PLANNER_STATUS: plan_found" in feedback and "PLANNER_STATUS: plan_found" in planned
    assert "PLANNER_DEFAULT_ACTIONS" not in feedback + planned
    assert "MODEL_GAME_OVER_ACTIONS: none among 1 model candidate action(s) from current_state." in feedback
