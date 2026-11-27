"""The validated-plan hint is worded for who can act on it.

The actor of the single policy owns world_model.py and the planner, so a stale plan is something
it can re-plan. In the builder-owned policies it can do neither, and is told the plan is out of
date instead.
"""

from __future__ import annotations

import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from arcengine import GameAction


def _first_prompt(monkeypatch, mode: str) -> str:
    for key, value in {
        "LLM_MODEL": "dummy", "LLM_BACKEND": "openai", "LLM_BASE_URL": "http://127.0.0.1:9",
        "LLM_API_KEY": "dummy", "MPLCONFIGDIR": "/tmp", "TYCHO_MODE": mode,
        "TYCHO_VISION": "0",
        "TYCHO_TEXT_GRID": "full", "TYCHO_ANIMATION_SUMMARY": "0",
        "TYCHO_SANDBOX_RUNTIME": "host",
    }.items():
        monkeypatch.setenv(key, value)
    from tycho.agent.agent import TychoAgent

    class StubTycho(TychoAgent):
        prompts: list[str]

        def _chat(self, call_type, max_tokens=None):
            content = self.history[-1].get("content") if self.history else ""
            if isinstance(content, list):
                content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
            self.prompts.append(content if isinstance(content, str) else "")
            return {"text": "act", "tool_calls": [
                {"id": "a1", "name": "take_action", "input": {"action": "ACTION1"}},
            ]}

    with TemporaryDirectory() as td:
        agent = StubTycho()
        agent.prompts = []
        agent.reset("plan-hint-modes", [GameAction.ACTION1], ws_root=td)
        # A plan validated against an earlier version of world_model.py.
        agent.ws.write_file("notes/validated_plan.json", json.dumps({
            "schema_version": 1, "status": "validated",
            "start": {"level": 0, "turn": 0, "grid_sha256": "0" * 64},
            "world_model_sha256": "1" * 64,
            "plan_length": 1,
            "actions": [{"action": "ACTION1", "row": None, "col": None}],
            "expected_grid_sha256": ["2" * 64],
        }))
        frame = SimpleNamespace(frame=[[[0, 0], [1, 1]]], levels_completed=0, state="NOT_FINISHED")
        agent.choose_action([], frame, [GameAction.ACTION1])
        return agent.prompts[0]


def test_single_actor_is_asked_to_re_plan_a_stale_plan(monkeypatch) -> None:
    prompt = _first_prompt(monkeypatch, "single")

    assert ("Validated plan paused: world_model.py changed after validation; re-plan before "
            "continuing.") in prompt


@pytest.mark.parametrize("mode", ["orchestrator", "trigger"])
def test_builder_owned_actor_is_told_a_stale_plan_is_out_of_date(monkeypatch, mode) -> None:
    prompt = _first_prompt(monkeypatch, mode)

    assert ("Validated plan is out of date: world_model.py changed after the plan was validated; "
            "do not follow it.") in prompt
    assert "re-plan" not in prompt
