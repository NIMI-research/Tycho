"""Per-decision tool-step allowance, no-op repeat feedback and seeded note files."""
from __future__ import annotations

from tempfile import TemporaryDirectory
from types import SimpleNamespace

from arcengine import GameAction

from tycho.agent.agent import TychoAgent
from tycho.harness.actions import actor_actions
from tycho.prompts.render import render_prompt
from tycho.workspace.workspace import GameWorkspace


def _set_env(monkeypatch) -> None:
    monkeypatch.setenv("LLM_MODEL", "dummy")
    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    monkeypatch.setenv("TYCHO_MODE", "no_world_model")
    monkeypatch.setenv("TYCHO_VISION", "0")
    monkeypatch.setenv("TYCHO_TEXT_GRID", "full")
    monkeypatch.setenv("TYCHO_SANDBOX_RUNTIME", "host")


def _frame_data(value: int = 0):
    return SimpleNamespace(frame=[[[value, 0], [0, 0]]], levels_completed=0, state="NOT_FINISHED")


def _commit(action: str) -> dict:
    return {
        "text": "",
        "tool_calls": [{
            "id": "commit",
            "name": "commit_actions",
            "input": {"actions": [{"action": action}], "guard": {"type": "none"}},
        }],
    }


def test_max_tool_steps_issues_one_soft_reminder_and_keeps_tools(monkeypatch) -> None:
    _set_env(monkeypatch)
    monkeypatch.setenv("TYCHO_MAX_TOOL_STEPS", "2")

    class Stub(TychoAgent):
        def __init__(self):
            super().__init__()
            self.call_types: list[str] = []

        def _chat(self, call_type, max_tokens=None):
            self.call_types.append(call_type)
            if len(self.call_types) == 3:
                return _commit("ACTION1")
            return {"text": "continue investigating", "tool_calls": []}

    with TemporaryDirectory() as td:
        agent = Stub()
        actions = actor_actions([GameAction.ACTION1])
        agent.reset("tool-steps", [GameAction.ACTION1], ws_root=td)
        choice = agent.choose_action([], _frame_data(), actions)
        reminders = [
            message["content"] for message in agent.history
            if message.get("role") == "user" and isinstance(message.get("content"), str)
            and "allowance is exhausted" in message["content"]
        ]

    assert choice.action is GameAction.ACTION1
    assert agent.call_types == ["freeform", "freeform", "freeform"]
    assert reminders == [
        "The usual per-turn tool-step allowance is exhausted. Keep your normal reasoning effort "
        "and all tools available, but spend further analysis only on evidence that can change the "
        "next control. When ready, use commit_actions for the smallest evidence-supported control "
        "or control sequence. No fallback environment action will be chosen for you."
    ]
    assert any(
        "normal reasoning and tools remain available" in item.get("text", "")
        for item in choice.reasoning["tool_trace"]
    )


def _frame(**ctx) -> str:
    base = dict(header="=== Level 0, turn 3 (state=NOT_FINISHED; available actions=[ACTION1]) ===", level=0,
                turn_in_level=3, frame_boundary=None, ld="level_0", grid_text="", wm_variant="none",
                show_grid=False, show_diff=False, vision=True, diff="no cells changed",
                no_op=True, last_action="ACTION5", completed_sequence_length=0, plan_hint=None, turn3="003")
    base.update(ctx)
    return render_prompt("actor.user", **base)


def test_no_op_repeat_count_is_reported_from_the_second_repeat() -> None:
    plain = _frame()
    assert "produced no visible cell changes" in plain
    assert "has now produced no visible change" not in plain
    repeated = _frame(no_op_repeats=3)
    assert "ACTION5 has now produced no visible change 3 times on this level" in repeated
    assert "has now produced" not in _frame(no_op_repeats=1)


def test_notes_files_named_by_the_prompts_are_seeded(tmp_path) -> None:
    modeled = GameWorkspace("ls20-test", root=str(tmp_path / "a"))
    assert (modeled.dir / "notes" / "actor_beliefs.md").read_text().startswith("# Actor beliefs")
    assert (modeled.dir / "notes" / "world_model.md").read_text().startswith("# World-model notes")
    direct = GameWorkspace("ls20-test", root=str(tmp_path / "b"), wm_variant="none")
    assert (direct.dir / "notes" / "actor_beliefs.md").exists()
    assert not (direct.dir / "notes" / "world_model.md").exists()
