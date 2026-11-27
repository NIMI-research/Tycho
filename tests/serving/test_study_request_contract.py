"""Expected request bodies of the sixteen study configurations.

Each configuration in ``configs/paper`` of the updated study is applied to a clean environment and
the transport's request for a fixed conversation is checked field by field: output-token limit,
reasoning controls, tool definitions, system-prompt placement, cache breakpoints and headers. The
expected values are written out here rather than derived from the transport.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tycho.config import run_config
from tycho.serving import public_backends as backends
from tycho.workspace.agent_tools import tool_specs

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ("no_world_model", "single", "orchestrator", "trigger")
SYSTEM = "You are the actor."
PNG = b"\x89PNG\r\n\x1a\nfake"

# stem -> (API model id, effort, output-token limit for the 24,000-token answer budget)
RESPONSES = {
    "gpt62_sol_max": ("gpt-6.2-sol", "max", 24000 + 56000),
    "gpt62_astra_high": ("gpt-6.2-astra", "high", 24000 + 24000),
}
MESSAGES = {
    "fable52_medium": ("claude-fable-5-2", "medium", 24000 + 16000),
    "opus55_high": ("claude-opus-5-5", "high", 24000 + 24000),
}


@pytest.fixture
def study_env(monkeypatch):
    """Apply one study configuration to an environment without any registered setting."""
    saved = dict(os.environ)
    for key in run_config.CONFIG_KEYS:
        monkeypatch.delenv(key.env, raising=False)
    monkeypatch.delenv("ANTHROPIC_VERSION", raising=False)
    monkeypatch.delenv("TYCHO_SYSTEM_AS_DEVELOPER", raising=False)

    def apply(name: str) -> dict:
        return run_config.apply_config_file(ROOT / "configs" / "paper" / f"{name}.yaml")

    yield apply
    os.environ.clear()
    os.environ.update(saved)


def _conversation(reasoning_key: str, reasoning_value) -> list[dict]:
    return [
        {"role": "user", "content": [{"text": "Frame 0."}, {"image_png": PNG}]},
        {"role": "assistant", "content": "Inspecting.", reasoning_key: reasoning_value,
         "tool_calls": [{"id": "c1", "name": "run_python", "input": {"code": "print(1)"}}]},
        {"role": "tool", "results": [{"id": "c1", "name": "run_python", "output": "1", "image_png": PNG}]},
    ]


def _cfg(model: str):
    return SimpleNamespace(model=model, base_url="https://example.invalid/v1", api_key="test-key")


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("stem", sorted(RESPONSES))
def test_responses_request_of_a_study_configuration(study_env, stem: str, policy: str) -> None:
    model, effort, limit = RESPONSES[stem]
    applied = study_env(f"{stem}_{policy}")
    assert applied["LLM_BACKEND"] == "openai_responses" and applied["LLM_MODEL"] == model
    assert applied["TYCHO_EFFORT"] == effort and applied["TYCHO_MAX_TOKENS"] == "24000"

    tools = tool_specs("generic", include_builder=True, include_edit_func=True)
    item = {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []}
    history = _conversation("reasoning_items", [item])
    body = backends.responses_request(history, tools, _cfg(model), SYSTEM, 24000, effort)

    assert set(body) == {"model", "input", "max_output_tokens", "tools", "tool_choice",
                         "reasoning", "store", "include"}
    assert body["model"] == model
    assert body["max_output_tokens"] == limit
    assert body["reasoning"] == {"effort": effort, "context": "all_turns"}
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["tool_choice"] == "auto"
    # Tools carry the harness schemas unchanged, with strict mode switched off explicitly.
    assert body["tools"] == [
        {"type": "function", "name": t["name"], "description": t["description"],
         "parameters": t["schema"], "strict": False}
        for t in tools
    ]
    # The system prompt is the first developer message; the opaque reasoning item is replayed
    # before the output it belongs to; a tool-result image follows as a user image.
    assert body["input"][0] == {"role": "developer", "content": SYSTEM}
    assert [entry.get("type") or entry.get("role") for entry in body["input"][1:]] == [
        "user", "reasoning", "assistant", "function_call", "function_call_output", "user",
    ]
    assert body["input"][2] == item
    assert body["input"][6]["content"][0]["type"] == "input_image"

    first = backends.responses_request(history[:1], tools, _cfg(model), SYSTEM, 24000, effort)
    assert first["reasoning"] == {"effort": effort, "context": "current_turn"}
    # A side call with a small answer budget still gets the full reasoning allowance.
    side = backends.responses_request(history, tools, _cfg(model), SYSTEM, 700, effort)
    assert side["max_output_tokens"] == limit - 24000 + 4000


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("stem", sorted(MESSAGES))
def test_messages_request_of_a_study_configuration(study_env, stem: str, policy: str) -> None:
    model, effort, limit = MESSAGES[stem]
    applied = study_env(f"{stem}_{policy}")
    assert applied["LLM_BACKEND"] == "anthropic" and applied["LLM_MODEL"] == model
    assert applied["TYCHO_EFFORT"] == effort and applied["TYCHO_MAX_TOKENS"] == "24000"

    tools = tool_specs("claude", include_builder=True, include_edit_func=True)
    block = {"type": "thinking", "thinking": "summary", "signature": "sig"}
    history = _conversation("raw_reasoning", [block])
    body = backends.anthropic_request(history, tools, _cfg(model), SYSTEM, 24000, effort,
                                      cache_anchor_index=0)

    assert set(body) == {"model", "messages", "max_tokens", "tools", "system", "thinking",
                         "output_config"}
    assert body["model"] == model
    assert body["max_tokens"] == limit
    assert body["output_config"] == {"effort": effort}
    thinking = {"type": "adaptive", "display": "summarized"}
    if stem.startswith("fable52"):
        thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
    assert body["thinking"] == thinking

    marker = {"type": "ephemeral"}
    assert body["system"] == [{"type": "text", "text": SYSTEM, "cache_control": marker}]
    assert [
        {k: v for k, v in tool.items() if k != "cache_control"} for tool in body["tools"]
    ] == [{"name": t["name"], "description": t["description"], "input_schema": t["schema"]}
          for t in tools]
    assert [("cache_control" in tool) for tool in body["tools"]] == [False] * (len(tools) - 1) + [True]

    messages = body["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [b["type"] for b in messages[0]["content"]] == ["text", "image"]
    # The thinking block is replayed unchanged before the text and the tool call of its turn.
    assert messages[1]["content"][0] == block
    assert [b["type"] for b in messages[1]["content"]] == ["thinking", "text", "tool_use"]
    result = messages[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "c1"
    assert [b["type"] for b in result["content"]] == ["text", "image"]
    # Message breakpoints: the newest message and the message before the last assistant turn.
    assert result["cache_control"] == marker
    assert messages[0]["content"][-1]["cache_control"] == marker
    assert all("cache_control" not in b for b in messages[1]["content"])

    headers = backends.anthropic_headers("test-key")
    assert headers["anthropic-version"] == "2023-06-01"
    assert headers["x-api-key"] == "test-key"
    if stem.startswith("fable52"):
        assert headers["anthropic-beta"] == "thinking-binding-controls-2026-08-01"
    else:
        assert "anthropic-beta" not in headers

    # A side call with a small answer budget still gets the full reasoning allowance.
    side = backends.anthropic_request(history, tools, _cfg(model), SYSTEM, 700, effort)
    assert side["max_tokens"] == limit - 24000 + 4000


def test_strict_responses_tools_are_opt_in(monkeypatch) -> None:
    tools = [{"name": "act", "description": "Act.", "schema": {
        "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        "required": ["a"]}}]
    monkeypatch.delenv("OPENAI_STRICT_TOOLS", raising=False)
    assert backends.responses_tools(tools) == [
        {"type": "function", "name": "act", "description": "Act.", "parameters": tools[0]["schema"],
         "strict": False}
    ]
    monkeypatch.setenv("OPENAI_STRICT_TOOLS", "1")
    (strict,) = backends.responses_tools(tools)
    assert strict["strict"] is True
    assert strict["parameters"]["required"] == ["a", "b"]
    assert strict["parameters"]["properties"]["b"]["type"] == ["integer", "null"]
    assert strict["parameters"]["additionalProperties"] is False


def test_adaptive_thinking_settings(monkeypatch) -> None:
    for name in ("ANTHROPIC_THINKING", "ANTHROPIC_THINKING_DISPLAY", "ANTHROPIC_EFFORT",
                 "ANTHROPIC_THINKING_PREFIX_MISMATCH", "ANTHROPIC_BETA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TYCHO_PROMPT_CACHING", "0")
    history = [{"role": "user", "content": "frame"}]

    def request(effort="high", max_tokens=24000):
        return backends.anthropic_request(history, [], _cfg("m"), "", max_tokens, effort)

    # Without the setting no thinking field is sent and the limit is the answer budget.
    off = request()
    assert "thinking" not in off and off["max_tokens"] == 24000
    assert off["output_config"] == {"effort": "high"}

    monkeypatch.setenv("ANTHROPIC_THINKING", "adaptive")
    assert request()["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert request()["max_tokens"] == 48000
    assert request(effort="", max_tokens=4000)["max_tokens"] == 16000
    assert request(effort="xhigh")["max_tokens"] == 64000

    monkeypatch.setenv("ANTHROPIC_THINKING_DISPLAY", "omitted")
    assert request()["thinking"] == {"type": "adaptive", "display": "omitted"}
    monkeypatch.setenv("ANTHROPIC_THINKING_DISPLAY", "default")
    assert request()["thinking"] == {"type": "adaptive"}

    monkeypatch.setenv("ANTHROPIC_THINKING_PREFIX_MISMATCH", "error")
    monkeypatch.setenv("ANTHROPIC_BETA", "other-beta")
    assert request()["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "error"}
    assert backends.anthropic_headers("k")["anthropic-beta"] == (
        "other-beta,thinking-binding-controls-2026-08-01"
    )

    # A fixed thinking budget keeps its own rule and gets neither display nor binding fields.
    monkeypatch.setenv("ANTHROPIC_THINKING", "enabled")
    fixed = request(max_tokens=4000)
    assert fixed["thinking"] == {"type": "enabled", "budget_tokens": 2000}
    assert fixed["max_tokens"] == 4000
    assert backends.anthropic_headers("k")["anthropic-beta"] == "other-beta"
