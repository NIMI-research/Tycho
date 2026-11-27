"""A decision cannot absorb an unbounded run of replies that carry no tool call.

A reply without a tool call executes nothing. The nudge that answers it escalates and, at a
configurable limit, the next call forces the action tool; a random legal control follows if that
call is ignored as well.
"""

from __future__ import annotations

from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from arcengine import GameAction

from tycho.agent.agent import TychoAgent
from tycho.config.run_config import BUILTIN_CONFIG_KEYS, _BY_ENV, _flatten, recorded_config
from tycho.config.settings import TychoSettings

ORDINARY = "Use a tool to investigate, or commit controls with commit_actions."
ACTIONS = [GameAction.ACTION1, GameAction.ACTION2]


def _set_env(monkeypatch, *, limit: str | None = None) -> None:
    monkeypatch.setenv("LLM_MODEL", "dummy")
    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    monkeypatch.setenv("MPLCONFIGDIR", "/tmp")
    monkeypatch.setenv("TYCHO_MODE", "no_world_model")
    monkeypatch.setenv("TYCHO_VISION", "0")
    monkeypatch.setenv("TYCHO_TEXT_GRID", "full")
    monkeypatch.setenv("TYCHO_SANDBOX_RUNTIME", "host")
    monkeypatch.setenv("TYCHO_MAX_LLM_CALLS", "200")
    if limit is None:
        monkeypatch.delenv("TYCHO_MAX_TEXT_ONLY_REPLIES", raising=False)
    else:
        monkeypatch.setenv("TYCHO_MAX_TEXT_ONLY_REPLIES", limit)


def _frame():
    return SimpleNamespace(frame=[[[0, 0], [1, 1]]], levels_completed=0, state="NOT_FINISHED")


def _commit(action: str = "ACTION2") -> dict:
    return {"text": "", "tool_calls": [{
        "id": "commit", "name": "commit_actions",
        "input": {"actions": [{"action": action}], "guard": {"type": "none"}},
    }]}


class _Scripted(TychoAgent):
    """Replies with prose until `script(agent)` returns something else."""

    def __init__(self, script):
        super().__init__()
        self._script = script
        self.chat_calls = 0
        self.forced: list[str | None] = []

    def _chat(self, call_type, max_tokens=None):
        self.chat_calls += 1
        self.forced.append(getattr(self, "_active_tool_choice", None))
        reply = self._script(self)
        if isinstance(reply, Exception):
            raise reply
        return reply if reply is not None else {"text": "still thinking", "tool_calls": []}


def _harness_nudges(agent) -> list[str]:
    return [
        m["content"] for m in agent.history
        if m.get("role") == "user" and isinstance(m.get("content"), str)
        and (m["content"] == ORDINARY or m["content"].startswith("[harness]")
             or m["content"].startswith("Use a workspace tool"))
    ]


def _run(agent, td):
    agent.reset("text-only-limit", ACTIONS, ws_root=td)
    return agent.choose_action([], _frame(), ACTIONS)


def test_setting_defaults_to_eight_and_is_recorded_with_the_run(monkeypatch) -> None:
    _set_env(monkeypatch)
    assert TychoSettings.from_env().max_text_only_replies == 8
    monkeypatch.setenv("TYCHO_MAX_TEXT_ONLY_REPLIES", "0")
    assert TychoSettings.from_env().max_text_only_replies == 0
    monkeypatch.setenv("TYCHO_MAX_TEXT_ONLY_REPLIES", "-1")
    with pytest.raises(ValueError, match="max_text_only_replies"):
        TychoSettings.from_env()

    key = _BY_ENV["TYCHO_MAX_TEXT_ONLY_REPLIES"]
    assert key.default == "8" and key.section == "reasoning"
    assert key in BUILTIN_CONFIG_KEYS
    assert _flatten({"reasoning": {"max_text_only_replies": 5}})["TYCHO_MAX_TEXT_ONLY_REPLIES"] == 5

    monkeypatch.setenv("TYCHO_MAX_TEXT_ONLY_REPLIES", "5")
    recorded = recorded_config()
    assert recorded["by_section"]["reasoning"]["TYCHO_MAX_TEXT_ONLY_REPLIES"] == {
        "value": "5", "source": "env"}
    monkeypatch.delenv("TYCHO_MAX_TEXT_ONLY_REPLIES")
    recorded = recorded_config()
    assert recorded["by_section"]["reasoning"]["TYCHO_MAX_TEXT_ONLY_REPLIES"] == {
        "value": "8", "source": "default"}


def test_nudge_escalates_then_the_action_tool_is_forced(monkeypatch) -> None:
    _set_env(monkeypatch)

    def script(agent):
        return _commit() if agent.forced[-1] == "commit_actions" else None

    with TemporaryDirectory() as td:
        agent = _Scripted(script)
        choice = _run(agent, td)

    nudges = _harness_nudges(agent)
    assert nudges[:2] == [ORDINARY, ORDINARY]
    for count in (3, 4, 5, 6, 7):
        text = nudges[count - 1]
        assert text.startswith(f"[harness] Your last {count} replies contained no tool call.")
        assert "Prose-only replies do not advance the game" in text
        assert "commit RESET alone with guard `none`" in text
    assert nudges[7].startswith("[harness] 8 consecutive replies contained no tool call")
    assert "Your next reply must be a `commit_actions` call" in nudges[7]
    assert len(nudges) == 8
    # eight unforced prose replies, then exactly one forced call that the model answers itself
    assert agent.chat_calls == 9
    assert agent.forced == [None] * 8 + ["commit_actions"]
    assert agent._active_tool_choice is None
    assert choice.action == GameAction.ACTION2
    assert agent.token_stats["decision_text_only_limits"] == 1
    assert agent.token_stats["decision_forced_commits"] == 1
    assert "decision_random_fallbacks" not in agent.token_stats
    trace = choice.reasoning.get("tool_trace") or []
    assert any(t.get("text_only_replies") == 8 and t.get("limit") == 8 for t in trace)
    assert any(t.get("text") == "text-only reply limit reached; forcing the action tool" for t in trace)


def test_random_legal_control_when_the_forced_call_is_also_ignored(monkeypatch) -> None:
    _set_env(monkeypatch, limit="4")

    with TemporaryDirectory() as td:
        agent = _Scripted(lambda agent: None)
        choice = _run(agent, td)

    assert agent.chat_calls == 5  # four prose replies and the ignored forced call; never unbounded
    assert agent.forced == [None] * 4 + ["commit_actions"]
    assert choice.action in ACTIONS
    assert agent.token_stats["decision_random_fallbacks"] == 1


def test_random_legal_control_when_the_forced_call_fails(monkeypatch) -> None:
    _set_env(monkeypatch, limit="4")

    def script(agent):
        return RuntimeError("tool_choice unsupported") if agent.forced[-1] else None

    with TemporaryDirectory() as td:
        agent = _Scripted(script)
        choice = _run(agent, td)

    assert choice.action in ACTIONS
    assert agent.token_stats["decision_forced_commit_errors"] == 1
    assert agent.token_stats["decision_random_fallbacks"] == 1


def test_counter_resets_on_any_reply_with_a_tool_call(monkeypatch) -> None:
    _set_env(monkeypatch, limit="4")

    def script(agent):
        # prose, prose, prose, tool, prose, prose, prose, commit: never four in a row
        if agent.chat_calls == 4:
            return {"text": "", "tool_calls": [{
                "id": "v", "name": "set_verbosity", "input": {"mode": "diff"}}]}
        if agent.chat_calls == 8:
            return _commit("ACTION1")
        return None

    with TemporaryDirectory() as td:
        agent = _Scripted(script)
        choice = _run(agent, td)

    assert choice.action == GameAction.ACTION1
    assert agent.forced == [None] * 8
    assert "decision_text_only_limits" not in agent.token_stats
    nudges = _harness_nudges(agent)
    assert len(nudges) == 6
    assert [n.startswith("[harness] Your last 3 replies") for n in nudges] == [
        False, False, True, False, False, True]


def test_zero_disables_the_limit_but_keeps_the_plain_wording(monkeypatch) -> None:
    _set_env(monkeypatch, limit="0")

    def script(agent):
        return _commit() if agent.chat_calls == 30 else None

    with TemporaryDirectory() as td:
        agent = _Scripted(script)
        choice = _run(agent, td)

    assert choice.action == GameAction.ACTION2
    assert agent.forced == [None] * 30
    assert "decision_text_only_limits" not in agent.token_stats
    assert _harness_nudges(agent)[-1].startswith("[harness] Your last 29 replies contained no tool call.")


