"""The harness says so when a consulted world_model.py is still the unedited seed template."""

from __future__ import annotations

from types import SimpleNamespace

from tycho.agent.action_commit import macro_result_text
from tycho.prompts.render import render_prompt
from tycho.workspace.agent_tools import ToolExecutor
from tycho.workspace.sandbox import PythonSandbox
from tycho.workspace.workspace import SEED_MODEL_NOTE, GameWorkspace


def _workspace(tmp_path, **kwargs) -> GameWorkspace:
    ws = GameWorkspace(
        "seed-note", root=str(tmp_path), render=False, available_actions=["ACTION1"], **kwargs
    )
    ws.record([[0, 0]], level=0, turn_in_level=0, available=["ACTION1"])
    return ws


def test_seed_detection_ignores_comments_and_sees_real_edits(tmp_path) -> None:
    ws = _workspace(tmp_path)
    model = ws.dir / "world_model.py"
    assert ws.world_model_is_seed()

    model.write_text(model.read_text() + "\n# a note to self\n")
    assert ws.world_model_is_seed()

    model.write_text(model.read_text().replace('return "ongoing"', 'return "level_complete"'))
    assert not ws.world_model_is_seed()

    model.write_text("def broken(:\n")
    assert not ws.world_model_is_seed()


def test_seed_detection_survives_resume_and_is_off_without_a_model(tmp_path) -> None:
    ws = _workspace(tmp_path / "a")
    resumed = GameWorkspace(
        "seed-note", root=str(tmp_path / "a"), render=False,
        available_actions=["ACTION1"], resume=True,
    )
    assert resumed.world_model_is_seed()

    none = _workspace(tmp_path / "c", seed_world_model=False, wm_variant="none")
    assert not none.world_model_is_seed()
    assert ws.world_model_is_seed()


def test_plan_on_the_seed_template_names_the_seed(tmp_path) -> None:
    ws = _workspace(tmp_path)
    executor = ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"))

    on_seed = executor.execute("run_python", {"code": "python plan.py"})
    assert "PLANNER_STATUS: no_plan_exhausted" in on_seed
    assert on_seed.rstrip().endswith(SEED_MODEL_NOTE)

    # An authored model that still finds no plan gets the planner's own interpretation only.
    model = ws.dir / "world_model.py"
    model.write_text(model.read_text().replace("return 0", "return 1"))
    authored = executor.execute("run_python", {"code": "python plan.py"})
    assert "PLANNER_STATUS: no_plan_exhausted" in authored
    assert SEED_MODEL_NOTE not in authored

    # Ordinary run_python output is never annotated.
    assert SEED_MODEL_NOTE not in executor.execute("run_python", {"code": "print(1)"})


def test_level_start_message_names_the_seed_only_when_flagged() -> None:
    def render(**extra) -> str:
        return render_prompt(
            "actor.user", header="=== Level 1, turn 0 ===", level=1, turn_in_level=0,
            frame_boundary="level_start", ld="level_1", grid_text="0 0", wm_variant="single",
            show_grid=False, show_diff=False, diff="", no_op=False,
            last_action=None, completed_sequence_length=0, plan_hint=None, turn3="000", **extra,
        )

    seeded = render(wm_is_seed=True)
    assert SEED_MODEL_NOTE in seeded
    assert "reliable world model" not in seeded
    assert "If notes/level_0_insights.md exists, read it." in seeded
    # The reminder was read as "the file is reset at every level"; it now says it is not.
    assert (SEED_MODEL_NOTE + " The file persists across levels and is only changed by your own "
            "edits.\n") in seeded

    for authored in (render(wm_is_seed=False), render()):
        assert SEED_MODEL_NOTE not in authored
        assert "If you have derived a reliable world model" in authored
        assert "whether init_state(grid0, level) still holds for it." in authored


def test_level_start_message_in_builder_owned_modes_says_who_has_not_written_the_model() -> None:
    from tycho.workspace.workspace import SEED_MODEL_NOTE_BUILDER

    def render(variant: str, **extra) -> str:
        return render_prompt(
            "actor.user", header="=== Level 1, turn 0 ===", level=1, turn_in_level=0,
            frame_boundary="level_start", ld="level_1", grid_text="0 0", wm_variant=variant,
            show_grid=False, show_diff=False, diff="", no_op=False,
            last_action=None, completed_sequence_length=0, plan_hint=None, turn3="000", **extra,
        )

    for variant in ("orch", "trigger"):
        seeded = render(variant, wm_is_seed=True)
        # the wording of the guard-stop note for these modes
        assert f"read it. {SEED_MODEL_NOTE_BUILDER}\n" in seeded
        assert SEED_MODEL_NOTE not in seeded
        assert "If you have derived a reliable world model" not in seeded
        assert "your own edits" not in seeded

        written = render(variant, wm_is_seed=False)
        assert "seed template" not in written
        assert "whether init_state(grid0, level) still holds for it." in written


def _stopped_commit(*, is_seed: bool, actor_writes_wm: bool, reason: str = "world_model_mismatch"):
    from tycho.agent.agent import TychoAgent

    commit = {
        "id": "commit_00001", "guard": "world_model", "stop_reason": None,
        "actions": [{"action": "ACTION1"}, {"action": "ACTION1"}],
        "observations": [{
            "index": 0, "action": "ACTION1", "delta": {"changed": 1},
            "guard": {"ok": False, "mismatch_cells": [[0, 1]]},
        }],
    }
    fake = SimpleNamespace(
        _pending_commit=commit,
        ws=SimpleNamespace(world_model_is_seed=lambda: is_seed),
        _mode_spec=SimpleNamespace(actor_writes_wm=actor_writes_wm),
    )
    fake._world_model_is_seed = lambda: TychoAgent._world_model_is_seed(fake)
    TychoAgent._stop_pending_commit(fake, reason)
    return commit


def test_guard_mismatch_on_the_seed_template_names_the_seed() -> None:
    owned = macro_result_text(_stopped_commit(is_seed=True, actor_writes_wm=True))
    assert "stop=world_model_mismatch" in owned
    assert owned.splitlines()[-1] == SEED_MODEL_NOTE

    # An actor that cannot edit the model is told who has not written it.
    delegated = macro_result_text(_stopped_commit(is_seed=True, actor_writes_wm=False))
    assert delegated.splitlines()[-1] == (
        "world_model.py is still the unedited seed template; the builder has not written a model yet."
    )

    authored = macro_result_text(_stopped_commit(is_seed=False, actor_writes_wm=True))
    assert "seed template" not in authored

    other_stop = macro_result_text(
        _stopped_commit(is_seed=True, actor_writes_wm=True, reason="sparse_mismatch")
    )
    assert "seed template" not in other_stop
