"""Trigger-mode builder dispatch, driven with synthetic frames and no model calls.

Covers which harness events fire the builder (a real level completion vs. a reset back to turn 0 of
a level above 0), what a probe without a verdict does, and the turn label of GAME_OVER evidence.
"""

from __future__ import annotations

import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from arcengine import GameAction

from tycho.workspace.sandbox import SandboxError, SandboxResult


@pytest.fixture
def trigger_agent():
    old = dict(os.environ)
    os.environ.update({
        "LLM_MODEL": "dummy",
        "LLM_BACKEND": "openai",
        "LLM_BASE_URL": "http://127.0.0.1:9",
        "LLM_API_KEY": "dummy",
        "MPLCONFIGDIR": "/tmp",
        "TYCHO_MODE": "trigger",
        "TYCHO_VISION": "0",
        "TYCHO_TEXT_GRID": "full",
        "TYCHO_ANIMATION_SUMMARY": "0",
        "TYCHO_SANDBOX_RUNTIME": "host",
    })
    try:
        from tycho.agent.agent import TychoAgent

        class StubTycho(TychoAgent):
            def __init__(self):
                super().__init__()
                self.builder_reasons: list[str] = []
                self.action_prompts: list[str] = []

            def _invoke_builder(self, reason: str, *, reserve_calls: int = 0) -> str:
                self.builder_reasons.append(reason)
                return "World-model builder report (stub): confidence: high"

            def _chat(self, call_type, max_tokens=None):
                content = self.history[-1].get("content") if self.history else ""
                if isinstance(content, list):
                    content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
                self.action_prompts.append(content if isinstance(content, str) else "")
                return {"text": "act", "tool_calls": [
                    {"id": "a1", "name": "take_action", "input": {"action": "ACTION1"}},
                ]}

        with TemporaryDirectory() as td:
            agent = StubTycho()
            agent.reset("trigger_dispatch", [GameAction.ACTION1], ws_root=td)
            yield agent
    finally:
        os.environ.clear()
        os.environ.update(old)


def _frame(grid, levels_completed=0):
    return SimpleNamespace(frame=[grid], levels_completed=levels_completed, state="NOT_FINISHED")


def _step(agent, grid, levels_completed=0):
    return agent.choose_action([], _frame(grid, levels_completed), [GameAction.ACTION1])


def _probe_says(agent, stdout="DYN:ACCURATE\nOUTCOME:ok\n", **kwargs):
    result = stdout if isinstance(stdout, BaseException) else SandboxResult(
        stdout, "", kwargs.get("returncode", 0), timed_out=kwargs.get("timed_out", False)
    )

    def run(code, timeout=15):
        if isinstance(result, BaseException):
            raise result
        return result

    agent.exec._run_python_result = run


def _reach_level_one(agent):
    """Solve level 0 with one action and take the first action of level 1."""
    _probe_says(agent)
    first = _step(agent, [[0, 0], [1, 1]])
    agent.ws.record_solved(0, first.action.name)
    agent.ws.record_terminal(0, [[0, 0], [2, 2]], action=first.action.name)
    _step(agent, [[3, 3], [4, 4]], levels_completed=1)
    assert agent.level == 1 and agent.turn_in_level == 1


def test_level_start_fires_once_for_a_completed_level(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    assert len(agent.builder_reasons) == 1
    assert "level 1 just started" in agent.builder_reasons[0]
    assert "just-finished level is now an observed terminal" in agent.builder_reasons[0]


def test_actor_reset_on_a_later_level_does_not_fire_level_start(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    agent.builder_reasons.clear()

    agent.note_actor_reset()
    choice = _step(agent, [[3, 3], [4, 4]], levels_completed=1)

    assert (agent.level, agent.turn_in_level) == (1, 1)
    assert agent.builder_reasons == []
    assert "wm_probe" not in choice.reasoning   # turn 0: no transition, no probe


def test_game_over_reset_on_a_later_level_fires_only_the_game_over_cause(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    _step(agent, [[3, 3], [5, 5]], levels_completed=1)
    agent.builder_reasons.clear()

    agent.note_external_reset({
        "level": 1, "turn": 7, "level_action_count": 7, "action": "ACTION1",
        "row": None, "col": None, "state": "GAME_OVER",
    })
    _step(agent, [[3, 3], [4, 4]], levels_completed=1)

    assert len(agent.builder_reasons) == 1
    assert "GAME_OVER RESET" in agent.builder_reasons[0]
    assert "fresh start of the SAME level, not a new level" in agent.builder_reasons[0]
    assert "just started" not in agent.builder_reasons[0]

    # the attempt after the reset is ordinary play again: nothing fires on an accurate model
    agent.builder_reasons.clear()
    _step(agent, [[3, 3], [5, 5]], levels_completed=1)
    assert agent.builder_reasons == []


def test_game_over_evidence_names_the_frame_of_the_failed_attempt(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    _step(agent, [[3, 3], [5, 5]], levels_completed=1)      # acts from the turn 1 frame
    # The harness count includes earlier attempts and resets and matches no frame of this attempt.
    agent.note_external_reset({
        "level": 1, "turn": 7, "level_action_count": 7, "action": "ACTION1",
        "row": None, "col": None, "state": "GAME_OVER",
    })
    assert agent._pending_game_over_event["attempt_turn"] == 1
    assert agent._pending_game_over_event["turn"] == 7
    _step(agent, [[3, 3], [4, 4]], levels_completed=1)

    texts = [
        part.get("text", "")
        for message in agent.history if isinstance(message.get("content"), list)
        for part in message["content"] if isinstance(part, dict)
    ]
    evidence = next(text for text in texts if "[GAME_OVER evidence]" in text)
    assert ("caused API GAME_OVER on level 1, committed from the turn 1 frame of that attempt. "
            in evidence)
    assert "turn 7" not in evidence
    assert "level_1/death_007.json" in evidence     # evidence files keep their recorded names


def test_recorded_attempt_turn_takes_precedence_over_the_agent_fallback(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    agent.note_external_reset({"level": 1, "turn": 9, "action": "ACTION1", "attempt_turn": 0})
    assert agent._pending_game_over_event["attempt_turn"] == 0


@pytest.mark.parametrize(
    ("probe", "kwargs", "status"),
    [
        ("", {"returncode": -1, "timed_out": True}, "timeout"),
        ("partial garbage", {}, "unparsable"),
        (SandboxError("container runtime is not available"), {}, "error"),
    ],
)
def test_probe_without_verdict_does_not_fire_and_is_recorded(
    trigger_agent, probe, kwargs, status
) -> None:
    agent = trigger_agent
    _probe_says(agent)
    _step(agent, [[0, 0], [1, 1]])
    _probe_says(agent, probe, **kwargs)

    choice = _step(agent, [[0, 0], [2, 2]])       # must not raise, must not fire

    assert agent.builder_reasons == []
    assert choice.action.name == "ACTION1"
    assert choice.reasoning["wm_probe"]["probe_status"] == status
    assert choice.reasoning["wm_probe"]["fired"] is False
    assert agent.dispatcher.probe_status_counts == {status: 1}
    assert agent.snapshot_state()["dispatcher"]["probe_status_counts"] == {status: 1}


def test_mismatch_verdict_fires_with_what_was_checked(trigger_agent) -> None:
    agent = trigger_agent
    _probe_says(agent)
    _step(agent, [[0, 0], [1, 1]])
    _step(agent, [[0, 0], [2, 2]])
    _probe_says(
        agent,
        'DETAIL:{"reason":"mismatch","level":0,"turn":1,"action":"ACTION1",'
        '"matched":1,"evaluated":2}\nDYN:INACCURATE\nOUTCOME:skip\n',
    )

    choice = _step(agent, [[0, 0], [3, 3]])

    assert len(agent.builder_reasons) == 1
    assert "the first failing transition is level 0 turn 1 (action ACTION1)" in agent.builder_reasons[0]
    assert choice.reasoning["wm_probe"] == {
        "probe_status": "ok", "dynamics_inaccurate": True,
        "outcome_divergence": None, "fired": True,
    }
