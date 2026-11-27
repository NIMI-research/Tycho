from __future__ import annotations

from tempfile import TemporaryDirectory
from types import SimpleNamespace

from arcengine import GameAction

from tycho.agent.agent import TychoAgent
from tycho.harness.harness import TraceStep, _attach_terminal_reflection_to_trace


def _set_env(monkeypatch, *, enabled: bool = True) -> None:
    monkeypatch.setenv("LLM_MODEL", "dummy")
    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    monkeypatch.setenv("MPLCONFIGDIR", "/tmp")
    monkeypatch.setenv("TYCHO_MODE", "no_world_model")
    monkeypatch.setenv("TYCHO_VISION", "0")
    monkeypatch.setenv("TYCHO_TEXT_GRID", "full")
    monkeypatch.setenv("TYCHO_SANDBOX_RUNTIME", "host")
    monkeypatch.setenv("TYCHO_META_REFLECT", "1" if enabled else "0")


def _frame():
    return SimpleNamespace(state="WIN", levels_completed=3)


def test_terminal_reflection_uses_live_history_and_fixed_path(monkeypatch) -> None:
    _set_env(monkeypatch)

    class Stub(TychoAgent):
        def __init__(self):
            super().__init__()
            self.observed_history = None
            self.call_types: list[str] = []

        def _chat(self, call_type, max_tokens=None):
            self.call_types.append(call_type)
            self.observed_history = list(self.history)
            return {
                "text": "",
                "tool_calls": [{
                    "id": "reflection",
                    "name": "record_meta_reflection",
                    "input": {
                        "content": "The transition feedback was difficult to connect to the frame.",
                    },
                }],
                "usage": {
                    "in": 100,
                    "out": 20,
                    "cache_read": 30,
                    "cache_write": 0,
                },
                "latency_ms": 25,
            }

    with TemporaryDirectory() as td:
        agent = Stub()
        agent.reset("terminal-reflection", [GameAction.ACTION1], ws_root=td)
        agent.history.append({"role": "assistant", "content": "live actor context"})

        result = agent.finalize_meta_reflection(
            stop_reason="win",
            latest_frame=_frame(),
        )
        repeated = agent.finalize_meta_reflection(
            stop_reason="win",
            latest_frame=_frame(),
        )
        note = (agent.ws.dir / "notes" / "actor_meta_reflection.md").read_text()

    assert result == repeated
    assert result == {
        "status": "recorded",
        "path": "notes/actor_meta_reflection.md",
        "used_tool": True,
    }
    assert agent.call_types == ["terminal_meta_reflection"]
    assert any(
        item.get("content") == "live actor context"
        for item in agent.observed_history
    )
    assert "Gameplay has ended." in agent.observed_history[-1]["content"]
    assert (
        "Gameplay and workspace tools are intentionally unavailable in this final turn; do not "
        "report their absence as friction."
    ) in agent.observed_history[-1]["content"]
    assert note == "The transition feedback was difficult to connect to the frame.\n"
    assert agent.calls == 1
    assert agent.token_stats["tokens_in"] == 100
    assert agent.token_stats["tokens_out"] == 20
    assert agent.token_stats["cache_read"] == 30


def test_terminal_reflection_disabled_is_a_noop(monkeypatch) -> None:
    _set_env(monkeypatch, enabled=False)

    class Stub(TychoAgent):
        def _chat(self, call_type, max_tokens=None):
            raise AssertionError("disabled reflection must not call the model")

    with TemporaryDirectory() as td:
        agent = Stub()
        agent.reset("terminal-reflection-off", [GameAction.ACTION1], ws_root=td)
        result = agent.finalize_meta_reflection(latest_frame=_frame())

        assert result == {"status": "disabled"}
        assert not (agent.ws.dir / "notes" / "actor_meta_reflection.md").exists()
        assert agent.calls == 0


def test_terminal_reflection_failure_does_not_escape(monkeypatch) -> None:
    _set_env(monkeypatch)

    class Stub(TychoAgent):
        def _chat(self, call_type, max_tokens=None):
            raise RuntimeError("provider unavailable")

    with TemporaryDirectory() as td:
        agent = Stub()
        agent.reset("terminal-reflection-error", [GameAction.ACTION1], ws_root=td)
        result = agent.finalize_meta_reflection(
            stop_reason="exception",
            latest_frame=_frame(),
        )

    assert result["status"] == "error"
    assert "provider unavailable" in result["error"]
    assert agent.calls == 0


def test_terminal_reflection_is_attached_to_last_viewable_trace_step(monkeypatch) -> None:
    _set_env(monkeypatch)

    with TemporaryDirectory() as td:
        agent = TychoAgent()
        agent.reset("terminal-reflection-trace", [GameAction.ACTION1], ws_root=td)
        agent.ws.write_file(
            "notes/actor_meta_reflection.md",
            "Animation metadata was not actionable.",
        )
        trace = [
            TraceStep(
                turn=1,
                action="ACTION1",
                x=None,
                y=None,
                state="GameState.WIN",
                levels_completed=1,
                frame_changed=True,
                frame_key=1,
                frame=[[0]],
                reasoning={"t": 0},
            )
        ]

        _attach_terminal_reflection_to_trace(
            trace,
            agent,
            {
                "status": "recorded",
                "path": "notes/actor_meta_reflection.md",
                "used_tool": True,
            },
        )

        attached = trace[-1].reasoning["terminal_meta_reflection"]
        assert attached["content"] == "Animation metadata was not actionable."
        assert "notes/actor_meta_reflection.md" in trace[-1].reasoning["workspace"]["files"]
