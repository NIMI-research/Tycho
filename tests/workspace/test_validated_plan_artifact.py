from __future__ import annotations

import hashlib
import json
from textwrap import dedent

import numpy as np

from tycho.workspace.sandbox import PythonSandbox
from tycho.workspace.workspace import GameWorkspace


WORLD_MODEL = dedent(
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
        return [{"action": "ACTION1", "row": None, "col": None}]

    def transition(state, action):
        return State(pos=state.pos + 1)

    def render(state):
        return np.asarray([[state.pos]], dtype=np.int16)

    def outcome(state):
        return "level_complete" if state.pos >= 2 else "ongoing"

    def heuristic(state):
        return max(0, 2 - state.pos)
    """
).strip()


def test_plan_script_writes_start_anchored_canonical_artifact(tmp_path) -> None:
    ws = GameWorkspace(
        "validated-plan",
        root=str(tmp_path),
        render=False,
        available_actions=["ACTION1"],
    )
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1"])
    ws.write_file("world_model.py", WORLD_MODEL)

    result = PythonSandbox(runtime="host").run_script(
        ws.dir,
        ws.dir / "plan.py",
        timeout=10,
        args=("auto",),
    )

    assert result.returncode == 0, result.stderr
    assert "PLANNER_VALIDATION: canonical_replay=pass" in result.stdout
    assert "PLANNER_PLAN_LEN: 2" in result.stdout
    artifact = json.loads((ws.dir / "notes" / "validated_plan.json").read_text())
    assert artifact["status"] == "validated"
    assert artifact["method"] == "astar"
    assert artifact["start"]["level"] == 0
    assert artifact["start"]["turn"] == 0
    expected_grid_hash = hashlib.sha256(
        np.asarray([[0]], dtype=np.int16).tobytes()
    ).hexdigest()
    assert artifact["start"]["grid_sha256"] == expected_grid_hash
    assert artifact["plan_length"] == 2
    assert artifact["actions"] == [
        {"action": "ACTION1", "row": None, "col": None},
        {"action": "ACTION1", "row": None, "col": None},
    ]

    assert artifact["expected_grid_sha256"] == [
        hashlib.sha256(np.asarray([[1]], dtype=np.int16).tobytes()).hexdigest(),
        hashlib.sha256(np.asarray([[2]], dtype=np.int16).tobytes()).hexdigest(),
    ]

    start_hint = ws.validated_plan_hint(
        [[0]], level=0, turn=0, available=["ACTION1"]
    )
    assert "matches 0/2 action(s); next action is ACTION1" in start_hint
    continuation = ws.validated_plan_hint(
        [[1]], level=0, turn=1, available=["ACTION1"]
    )
    assert "matches 1/2 action(s); next action is ACTION1" in continuation
    assert "diverged after 1/2" in ws.validated_plan_hint(
        [[9]], level=0, turn=1, available=["ACTION1"]
    )
    assert "matched all 2 action(s)" in ws.validated_plan_hint(
        [[2]], level=0, turn=2, available=["ACTION1"]
    )

    ws.write_file("world_model.py", WORLD_MODEL + "\n# changed after validation\n")
    assert "world_model.py changed" in ws.validated_plan_hint(
        [[1]], level=0, turn=1, available=["ACTION1"]
    )


def _planned_workspace(tmp_path, world_model: str, start, *, level: int = 0):
    ws = GameWorkspace(
        "validated-plan",
        root=str(tmp_path),
        render=False,
        available_actions=["ACTION1"],
    )
    ws.record(start, level=level, turn_in_level=0, available=["ACTION1"])
    ws.write_file("world_model.py", world_model)
    result = PythonSandbox(runtime="host").run_script(
        ws.dir, ws.dir / "plan.py", timeout=10, args=("auto",),
    )
    assert result.returncode == 0, result.stderr
    assert (ws.dir / "notes" / "validated_plan.json").exists()
    return ws


def test_level_reset_invalidates_the_validated_plan(tmp_path) -> None:
    ws = _planned_workspace(tmp_path, WORLD_MODEL, [[0]])
    assert "next action is ACTION1" in ws.validated_plan_hint(
        [[0]], level=0, turn=0, available=["ACTION1"]
    )

    # The plan was followed, ended in GAME_OVER, and the level reset to the same start frame.
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=["ACTION1"])
    ws.record_game_over(
        level=0, turn_in_level=2, action="ACTION1", prev_grid=[[1]], game_over_grid=[[9]],
    )
    ws.reset_level(0, reason="game_over")
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1"])

    assert not (ws.dir / "notes" / "validated_plan.json").exists()
    assert ws.validated_plan_hint([[0]], level=0, turn=0, available=["ACTION1"]) is None
    assert ws.validated_plan_hint([[1]], level=0, turn=1, available=["ACTION1"]) is None


def test_actor_reset_invalidates_the_plan_but_other_levels_keep_theirs(tmp_path) -> None:
    ws = _planned_workspace(tmp_path, WORLD_MODEL, [[0]])
    ws.reset_level(3, reason="actor_reset")          # a different level: not this plan's attempt
    assert (ws.dir / "notes" / "validated_plan.json").exists()

    ws.reset_level(0, reason="actor_reset")
    assert not (ws.dir / "notes" / "validated_plan.json").exists()

    # An unreadable handoff is dropped rather than left to be misread later.
    ws.write_file("notes/validated_plan.json", "{not json")
    ws.reset_level(0, reason="actor_reset")
    assert not (ws.dir / "notes" / "validated_plan.json").exists()


PARTIAL_RENDER_MODEL = WORLD_MODEL.replace(
    "return np.asarray([[state.pos]], dtype=np.int16)",
    "return np.asarray([[state.pos, -1]], dtype=np.int16)   # second cell is not modeled",
)


def test_hint_compares_only_the_cells_the_model_claimed(tmp_path) -> None:
    ws = _planned_workspace(tmp_path, PARTIAL_RENDER_MODEL, [[0, 7]])
    artifact = json.loads((ws.dir / "notes" / "validated_plan.json").read_text())

    # Schema is unchanged apart from one optional pointer to the predicted grids.
    assert artifact["schema_version"] == 1
    assert artifact["expected_grid_sha256"] == [
        hashlib.sha256(np.asarray([[1, -1]], dtype=np.int16).tobytes()).hexdigest(),
        hashlib.sha256(np.asarray([[2, -1]], dtype=np.int16).tobytes()).hexdigest(),
    ]
    assert artifact["expected_grids_file"] == "notes/validated_plan_expected.npz"

    # The unclaimed cell may hold anything; the claimed cell must match.
    assert "matches 1/2 action(s); next action is ACTION1" in ws.validated_plan_hint(
        [[1, 7]], level=0, turn=1, available=["ACTION1"]
    )
    assert "matches 1/2 action(s)" in ws.validated_plan_hint(
        [[1, 3]], level=0, turn=1, available=["ACTION1"]
    )
    assert "matched all 2 action(s)" in ws.validated_plan_hint(
        [[2, 7]], level=0, turn=2, available=["ACTION1"]
    )
    assert "diverged after 1/2" in ws.validated_plan_hint(
        [[5, 7]], level=0, turn=1, available=["ACTION1"]
    )
    # A different shape is a divergence, never a partial match.
    assert "diverged after 1/2" in ws.validated_plan_hint(
        [[1, 7, 0]], level=0, turn=1, available=["ACTION1"]
    )

    # Without the predicted grids the hint falls back to the strict hash comparison.
    (ws.dir / "notes" / "validated_plan_expected.npz").unlink()
    assert "diverged after 1/2" in ws.validated_plan_hint(
        [[1, 7]], level=0, turn=1, available=["ACTION1"]
    )


def test_predicted_grids_from_another_plan_are_not_trusted(tmp_path) -> None:
    ws = _planned_workspace(tmp_path, PARTIAL_RENDER_MODEL, [[0, 7]])
    np.savez_compressed(
        ws.dir / "notes" / "validated_plan_expected.npz",
        step_0=np.asarray([[-1, -1]], dtype=np.int16),
        step_1=np.asarray([[-1, -1]], dtype=np.int16),
    )
    assert "diverged after 1/2" in ws.validated_plan_hint(
        [[5, 7]], level=0, turn=1, available=["ACTION1"]
    )


def test_fully_claimed_plan_writes_no_side_file(tmp_path) -> None:
    ws = _planned_workspace(tmp_path, WORLD_MODEL, [[0]])
    artifact = json.loads((ws.dir / "notes" / "validated_plan.json").read_text())
    assert "expected_grids_file" not in artifact
    assert not (ws.dir / "notes" / "validated_plan_expected.npz").exists()


def _handwritten_plan(tmp_path, actions, grids, *, start=None):
    """A workspace whose validated-plan artifact is written directly (no planner run)."""
    start = [[0]] if start is None else start
    ws = GameWorkspace(
        "plan-following", root=str(tmp_path), render=False, available_actions=["ACTION1", "ACTION6"],
    )
    ws.record(start, level=0, turn_in_level=0, available=["ACTION1", "ACTION2", "ACTION6"])
    ws.write_file("world_model.py", WORLD_MODEL)

    def sha(grid):
        return hashlib.sha256(np.asarray(grid, dtype=np.int16).tobytes()).hexdigest()

    ws.write_file("notes/validated_plan.json", json.dumps({
        "schema_version": 1,
        "status": "validated",
        "start": {"level": 0, "turn": 0, "grid_sha256": sha(start)},
        "world_model_sha256": hashlib.sha256((ws.dir / "world_model.py").read_bytes()).hexdigest(),
        "plan_length": len(actions),
        "actions": actions,
        "expected_grid_sha256": [sha(grid) for grid in grids],
    }))
    return ws


_A1 = {"action": "ACTION1", "row": None, "col": None}
_AVAILABLE = ["ACTION1", "ACTION2", "ACTION6"]


def test_hint_says_once_that_the_plan_was_not_followed_instead_of_diverged(tmp_path) -> None:
    ws = _handwritten_plan(tmp_path, [_A1, _A1, _A1], [[[1]], [[2]], [[3]]])
    # The actor does something else than the plan: ACTION2 where the plan says ACTION1.
    ws.record([[7]], level=0, turn_in_level=1, action="ACTION2", available=_AVAILABLE)

    hint = ws.validated_plan_hint([[7]], level=0, turn=1, available=_AVAILABLE)

    assert hint == (
        "Validated plan not followed: the executed action(s) differ from the plan from action "
        "1/3 on, so its remaining actions no longer apply; re-plan from the current frame if you "
        "still want a plan."
    )
    assert "diverged" not in hint
    # Said once per plan, not on every later turn.
    ws.record([[8]], level=0, turn_in_level=2, action="ACTION2", available=_AVAILABLE)
    assert ws.validated_plan_hint([[7]], level=0, turn=1, available=_AVAILABLE) is None
    assert ws.validated_plan_hint([[8]], level=0, turn=2, available=_AVAILABLE) is None


def test_other_actions_are_not_reported_as_a_continuation_when_the_frame_happens_to_match(tmp_path) -> None:
    ws = _handwritten_plan(tmp_path, [_A1, _A1], [[[1]], [[2]]])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION2", available=_AVAILABLE)

    hint = ws.validated_plan_hint([[1]], level=0, turn=1, available=_AVAILABLE)

    assert hint.startswith("Validated plan not followed:")
    assert "continuation" not in hint


def test_deviation_names_the_first_planned_action_that_was_not_executed(tmp_path) -> None:
    ws = _handwritten_plan(tmp_path, [_A1, _A1, _A1], [[[1]], [[2]], [[3]]])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=_AVAILABLE)
    assert "matches 1/3 action(s); next action is ACTION1" in ws.validated_plan_hint(
        [[1]], level=0, turn=1, available=_AVAILABLE)
    ws.record([[5]], level=0, turn_in_level=2, action="ACTION2", available=_AVAILABLE)

    assert "differ from the plan from action 2/3 on" in ws.validated_plan_hint(
        [[5]], level=0, turn=2, available=_AVAILABLE)


def test_followed_plan_keeps_the_divergence_and_continuation_hints(tmp_path) -> None:
    ws = _handwritten_plan(tmp_path, [_A1, _A1], [[[1]], [[2]]])
    ws.record([[9]], level=0, turn_in_level=1, action="ACTION1", available=_AVAILABLE)

    # The planned action was executed and the frame is not the predicted one: a real divergence,
    # reported on every turn as before.
    for _ in range(2):
        assert ws.validated_plan_hint([[9]], level=0, turn=1, available=_AVAILABLE) == (
            "Validated plan paused: observed frame diverged after 1/2 planned action(s); "
            "inspect the new evidence and re-plan."
        )
    assert ws.validated_plan_hint([[1]], level=0, turn=1, available=_AVAILABLE) == (
        "Validated plan continuation: observed trajectory matches 1/2 action(s); next action is "
        "ACTION1. Stop and re-plan on any later divergence."
    )


def test_click_targets_are_part_of_following_the_plan(tmp_path) -> None:
    click = {"action": "ACTION6", "row": 3, "col": 4}
    ws = _handwritten_plan(tmp_path / "same", [click, _A1], [[[1]], [[2]]])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION6", row=3, col=4, available=_AVAILABLE)
    assert "matches 1/2 action(s)" in ws.validated_plan_hint(
        [[1]], level=0, turn=1, available=_AVAILABLE)

    other = _handwritten_plan(tmp_path / "other", [click, _A1], [[[1]], [[2]]])
    other.record([[1]], level=0, turn_in_level=1, action="ACTION6", row=3, col=5,
                 available=_AVAILABLE)
    assert other.validated_plan_hint([[1]], level=0, turn=1, available=_AVAILABLE).startswith(
        "Validated plan not followed:")


def test_builder_owned_modes_are_told_the_plan_is_out_of_date_not_to_re_plan(tmp_path) -> None:
    def hint(ws, grid, turn):
        return ws.validated_plan_hint(
            grid, level=0, turn=turn, available=_AVAILABLE, actor_can_replan=False)

    followed = _handwritten_plan(tmp_path / "followed", [_A1, _A1], [[[1]], [[2]]])
    followed.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=_AVAILABLE)
    assert hint(followed, [[1]], 1) == (
        "Validated plan continuation: observed trajectory matches 1/2 action(s); next action is "
        "ACTION1. Stop on any later divergence."
    )
    assert hint(followed, [[9]], 1) == (
        "Validated plan is out of date: observed frame diverged after 1/2 planned action(s); do "
        "not follow its remaining actions and inspect the new evidence."
    )

    ignored = _handwritten_plan(tmp_path / "ignored", [_A1, _A1], [[[1]], [[2]]])
    ignored.record([[7]], level=0, turn_in_level=1, action="ACTION2", available=_AVAILABLE)
    assert hint(ignored, [[7]], 1) == (
        "Validated plan is out of date: the executed action(s) differ from the plan from action "
        "1/2 on, so its remaining actions no longer apply."
    )
    assert hint(ignored, [[7]], 1) is None

    stale = _handwritten_plan(tmp_path / "stale", [_A1, _A1], [[[1]], [[2]]])
    stale.write_file("world_model.py", WORLD_MODEL + "\n# changed after validation\n")
    assert hint(stale, [[0]], 0) == (
        "Validated plan is out of date: world_model.py changed after the plan was validated; do "
        "not follow it."
    )
    for text in (hint(followed, [[1]], 1), hint(followed, [[9]], 1), hint(stale, [[0]], 0)):
        assert "re-plan" not in text


def test_plan_position_reports_each_state_the_hint_and_a_plan_reference_act_on(tmp_path) -> None:
    """validated_plan_position is the one staleness check behind the hint and `plan` commits."""
    ws = _handwritten_plan(tmp_path, [_A1, _A1, _A1], [[[1]], [[2]], [[3]]])

    start = ws.validated_plan_position([[0]], level=0, turn=0)
    assert start["status"] == "current" and start["offset"] == 0 and start["plan_length"] == 3
    assert start["actions"] == [_A1, _A1, _A1]

    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=_AVAILABLE)
    assert ws.validated_plan_position([[1]], level=0, turn=1)["offset"] == 1
    diverged = ws.validated_plan_position([[9]], level=0, turn=1)
    assert (diverged["status"], diverged["offset"]) == ("diverged", 1)

    # Asking does not consume the hint's once-only "not followed" notice.
    ws.record([[5]], level=0, turn_in_level=2, action="ACTION2", available=_AVAILABLE)
    for _ in range(2):
        position = ws.validated_plan_position([[5]], level=0, turn=2)
        assert (position["status"], position["deviation"]) == ("not_followed", 2)
    assert ws.validated_plan_hint([[5]], level=0, turn=2, available=_AVAILABLE).startswith(
        "Validated plan not followed:")

    other_level = ws.validated_plan_position([[0]], level=1, turn=0)
    assert other_level["status"] == "none"
    assert other_level["reason"] == (
        "the recorded plan was validated on level 0, not on the current level 1")
    outside = ws.validated_plan_position([[0]], level=0, turn=9)
    assert outside["status"] == "none" and "turn 9 is outside it" in outside["reason"]

    ws.write_file("world_model.py", WORLD_MODEL + "\n# changed after validation\n")
    assert ws.validated_plan_position([[1]], level=0, turn=1)["status"] == "model_changed"

    (ws.dir / "notes" / "validated_plan.json").unlink()
    missing = ws.validated_plan_position([[0]], level=0, turn=0)
    assert missing == {
        "status": "none",
        "reason": "no validated plan is recorded (notes/validated_plan.json does not exist)",
    }


def test_plan_position_is_complete_after_the_last_planned_action(tmp_path) -> None:
    ws = _handwritten_plan(tmp_path, [_A1, _A1], [[[1]], [[2]]])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=_AVAILABLE)
    ws.record([[2]], level=0, turn_in_level=2, action="ACTION1", available=_AVAILABLE)

    position = ws.validated_plan_position([[2]], level=0, turn=2)

    assert (position["status"], position["plan_length"]) == ("complete", 2)
    assert "actions" not in position
