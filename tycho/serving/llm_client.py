"""Provider-neutral LLM client for Tycho.

Tycho supports Anthropic Messages, OpenAI Responses, and OpenAI-compatible Chat Completions.

A module named in ``TYCHO_LLM_PLUGIN`` can add backends without changing agent policy. It
provides ``LLMConfig`` (a dataclass with ``from_env()``) and ``chat_tools`` with the keyword
contract of this module's ``chat_tools``, and it serves the ``LLM_BACKEND`` values that are not
built in. Optional hooks: ``reasoning_kind_for``, ``response_id_continuity_enabled``,
``_is_retryable`` and the call-recording functions ``start_recording`` / ``set_system_prompt`` /
``take_recording`` / ``stop_recording``.
"""

from __future__ import annotations

import importlib
import json
import os
import random
import threading
import time
import urllib.error
from dataclasses import MISSING, asdict, dataclass, field

from .public_backends import (
    anthropic_tools,
    resolve_one_shot_tail,
    openai_chat_tools,
    openai_responses_tools,
)


PLUGIN_ENV = "TYCHO_LLM_PLUGIN"
BACKENDS = {"anthropic", "openai", "openai_responses"}


@dataclass
class LLMConfig:
    model: str
    backend: str = "openai"
    base_url: str = ""
    api_key: str = "EMPTY"
    reasoning_effort: str = ""
    provider_options: dict = field(default_factory=dict)   # settings of a plugin backend

    @classmethod
    def from_env(cls) -> "LLMConfig":
        backend = os.environ.get("LLM_BACKEND", "openai").lower()
        model = os.environ.get("LLM_MODEL", "")
        effort = os.environ.get("LLM_EFFORT", "")
        if not model:
            raise SystemExit("set LLM_MODEL")
        plugin = _plugin()
        if _plugin_handles(plugin, backend):
            return _client_config(plugin.LLMConfig.from_env(), cls)
        if backend == "anthropic":
            key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("LLM_API_KEY", "")
            if not key:
                raise SystemExit("anthropic backend needs ANTHROPIC_API_KEY (or LLM_API_KEY)")
            base = (
                os.environ.get("ANTHROPIC_BASE_URL")
                or os.environ.get("LLM_BASE_URL")
                or "https://api.anthropic.com/v1"
            )
            return cls(
                model,
                backend,
                base.rstrip("/"),
                key,
                reasoning_effort=effort,
            )
        if backend == "openai_responses":
            key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY", "")
            if not key:
                raise SystemExit("openai_responses backend needs OPENAI_API_KEY (or LLM_API_KEY)")
            base = os.environ.get("OPENAI_BASE_URL") or os.environ.get("LLM_BASE_URL") \
                or "https://api.openai.com/v1"
            return cls(
                model,
                backend,
                base.rstrip("/"),
                key,
                reasoning_effort=effort,
            )
        if backend == "openai":
            base = os.environ.get("LLM_BASE_URL", "")
            if not base:
                raise SystemExit("openai backend needs LLM_BASE_URL")
            return cls(
                model, backend, base.rstrip("/"), os.environ.get("LLM_API_KEY", "EMPTY"),
                reasoning_effort=effort,
            )
        raise SystemExit(
            f"unknown LLM_BACKEND={backend!r}; use anthropic, openai_responses, openai, "
            "or configure TYCHO_LLM_PLUGIN"
        )


def _client_config(external, config_class=LLMConfig) -> LLMConfig:
    """Copy a plugin backend's config into the client's config class."""
    cls = config_class
    known = {
        name: getattr(external, name)
        for name in cls.__dataclass_fields__
        if name != "provider_options" and hasattr(external, name)
    }
    known["provider_options"] = {
        name: getattr(external, name)
        for name in getattr(external, "__dataclass_fields__", {})
        if name not in cls.__dataclass_fields__
    }
    return cls(**known)


def run_identity(cfg: LLMConfig | None = None) -> dict[str, str]:
    """The backend name and model identifier recorded with a run."""
    resolved = cfg or LLMConfig.from_env()
    return {"backend": resolved.backend, "model": resolved.model}


_REC = threading.local()


def _plugin():
    """The backend plugin named in TYCHO_LLM_PLUGIN, or None."""
    module_name = os.environ.get(PLUGIN_ENV, "").strip()
    return importlib.import_module(module_name) if module_name else None


def _plugin_handles(plugin, backend: str) -> bool:
    """A plugin serves the backends that are not built in."""
    return plugin is not None and backend not in BACKENDS


def _plugin_config(cfg: LLMConfig, extension):
    fields = extension.LLMConfig.__dataclass_fields__
    if hasattr(cfg, "__dataclass_fields__"):
        values = asdict(cfg)
    else:
        values = {name: getattr(cfg, name) for name in fields if hasattr(cfg, name)}
    options = values.pop("provider_options", {}) or {}
    required = {}
    for name, definition in fields.items():
        if name in values:
            required[name] = values[name]
        elif name in options:
            required[name] = options[name]
        elif definition.default is not MISSING:
            required[name] = definition.default
        elif definition.default_factory is not MISSING:
            required[name] = definition.default_factory()
        else:
            required[name] = ""
    return extension.LLMConfig(**required)


def start_recording() -> None:
    _REC.buf = []
    extension = _plugin()
    if extension is not None:
        extension.start_recording()


def set_system_prompt(text: str) -> None:
    """Kept for callers and transport plugins. Call records carry the system prompt that was
    sent with each call (see _record_call); no batch-level prompt is attached to them."""
    extension = _plugin()
    if extension is not None:
        extension.set_system_prompt(text)


def take_recording() -> list:
    """Calls recorded since the last take, as recorded: each keeps the system prompt of its own
    call, also when that was empty."""
    out = list(getattr(_REC, "buf", None) or [])
    if hasattr(_REC, "buf") and _REC.buf is not None:
        _REC.buf.clear()
    extension = _plugin()
    if extension is not None:
        out.extend(extension.take_recording())
    return out


def stop_recording() -> None:
    _REC.buf = None
    extension = _plugin()
    if extension is not None:
        extension.stop_recording()


_CONTEXT_MARKERS = (
    "context length", "context window", "maximum context", "max context", "input length",
    "too many tokens", "token limit", "prompt is too long", "prompt too long",
    "exceeds maximum", "exceeded maximum", "max_model_len", "request too large",
)


def is_context_limit_error(error: Exception) -> bool:
    body = getattr(error, "_tycho_body", "") or ""
    text = f"{type(error).__name__}: {error} {body}".lower()
    return any(marker in text for marker in _CONTEXT_MARKERS)


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 409, 429) or 500 <= error.code < 600
    if isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return True
    extension = _plugin()
    if extension is not None and hasattr(extension, "_is_retryable"):
        return bool(extension._is_retryable(error))
    return False


def _with_retry(
    fn,
    *,
    base: float = 4.0,
    cap: float = 30.0,
    is_retryable=None,
):
    retryable = is_retryable or _is_retryable
    budget = float(os.environ.get("LLM_RETRY_BUDGET_S", "1200"))
    started = time.monotonic()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 - provider-neutral retry boundary
            elapsed = time.monotonic() - started
            if not retryable(error) or elapsed >= budget:
                raise
            delay = min(cap, base * (2 ** min(attempt, 5))) * random.uniform(0.75, 1.25)
            if elapsed + delay > budget:
                raise
            time.sleep(delay)
            attempt += 1


def _latest_input_digest(history: list[dict]) -> str:
    if not history:
        return ""
    message = history[-1]
    if message.get("role") == "tool":
        return "\n".join(
            f"[{result.get('name', 'tool')} result]\n{result.get('output', '')}"
            for result in message.get("results", [])
        )
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "[image]") for part in content)


def _latest_has_image(history: list[dict]) -> bool:
    if not history:
        return False
    message = history[-1]
    if message.get("role") == "tool":
        return any(result.get("image_png") is not None for result in message.get("results", []))
    content = message.get("content")
    return isinstance(content, list) and any("image_png" in part for part in content)


def _calls_digest(calls: list[dict]) -> str:
    if not calls:
        return ""
    return "\n" + "\n".join(
        f"[tool] {call['name']}({json.dumps(call.get('input', {}), sort_keys=True)})" for call in calls
    )


def reasoning_kind_for(backend: str) -> str:
    if backend == "openai":
        return "trace"
    if backend == "anthropic":
        return "summary"
    if backend == "openai_responses":
        return "none"
    extension = _plugin()
    if extension is not None:
        return extension.reasoning_kind_for(backend)
    return "none"


def response_id_continuity_enabled(cfg: LLMConfig) -> bool:
    """Whether this transport should retain opaque model state through response IDs."""
    if cfg.backend == "openai_responses":
        return os.environ.get("OPENAI_REASONING_CONTINUITY", "") in ("1", "on", "true")
    extension = _plugin()
    if extension is not None and hasattr(extension, "response_id_continuity_enabled"):
        return bool(extension.response_id_continuity_enabled(_plugin_config(cfg, extension)))
    return False


def _record_call(
    history,
    tools,
    cfg,
    system,
    effort,
    call_type,
    reply,
    latency_ms,
) -> None:
    buf = getattr(_REC, "buf", None)
    if buf is None:
        return
    usage = reply.get("usage") or {}
    entry = {
        "call_type": call_type,
        "model": cfg.model,
        "effort": effort or "",
        "prompt": _latest_input_digest(history),
        "system_prompt": system or "",
        "reasoning_text": reply.get("reasoning", ""),
        "reasoning_kind": reasoning_kind_for(cfg.backend),
        "reasoning_summary": reply.get("reasoning", ""),
        "response": (reply.get("text", "") or "") + _calls_digest(reply.get("tool_calls", [])),
        "has_image": _latest_has_image(history),
        "latency_ms": latency_ms,
        "tokens_in": usage.get("in", 0),
        "tokens_out": usage.get("out", 0),
        "reasoning_tokens": int(reply.get("reasoning_tokens") or 0),
        "cache_read": usage.get("cache_read", 0),
        "cache_write": usage.get("cache_write", 0),
    }
    if not any(item.get("tools") and item.get("call_type") == call_type for item in buf):
        entry["tools"] = [
            {"name": tool["name"], "description": tool.get("description", ""), "schema": tool.get("schema")}
            for tool in tools
        ]
    buf.append(entry)


def _note_status(start: float, call_type: str, cfg: LLMConfig, reply: dict | None, error=None) -> None:
    try:
        from tycho.harness.run_status import process_status_store
        from tycho.serving.pricing import reply_usage, usage_cost_usd

        store = process_status_store()
        if store is None:
            return
        if error is not None:
            store.note_llm_failed(call_type=call_type or "llm", error=type(error).__name__)
        elif reply is not None:
            usage = reply_usage(reply)
            store.note_llm_finished(
                call_type=call_type or "llm",
                response=(reply.get("text", "") or "") + _calls_digest(reply.get("tool_calls", [])),
                usage=usage,
                model=cfg.model,
                cost_usd=usage_cost_usd(usage, cfg.model),
            )
    except Exception:  # noqa: BLE001 - telemetry must never affect inference
        return


def chat_tools(history: list[dict], tools: list[dict], cfg: LLMConfig | None = None, *,
               system: str = "", max_tokens: int = 4096, timeout: int = 600,
               effort: str | None = None, call_type: str = "", prev_response_id: str | None = None,
               since: int = 0, cache_anchor_index: int | None = None,
               tool_choice: str | None = None,
               one_shot_tail: int | None = None) -> dict:
    """`one_shot_tail`: for a call that is never continued, the number of trailing history
    messages that are its own (see public_backends.ONE_SHOT_CALL_TYPES)."""
    cfg = cfg or LLMConfig.from_env()
    effort = effort or cfg.reasoning_effort
    if tool_choice is not None:
        tool_names = {tool.get("name") for tool in tools}
        if tool_choice not in tool_names:
            raise ValueError(f"tool_choice {tool_choice!r} is not present in the active tool schema")
        if cfg.backend != "openai":
            raise ValueError(f"the {cfg.backend} backend does not support a named tool choice")
    timeout = max(timeout, int(os.environ.get("LLM_HTTP_TIMEOUT", "0") or 0))
    started = time.monotonic()
    try:
        from tycho.harness.run_status import process_status_store
        store = process_status_store()
        if store is not None:
            store.note_llm_started(call_type=call_type or "llm")
    except Exception:  # noqa: BLE001
        pass
    try:
        extension = _plugin()
        if _plugin_handles(extension, cfg.backend):
            return extension.chat_tools(
                history, tools, _plugin_config(cfg, extension), system=system,
                max_tokens=max_tokens, timeout=timeout, effort=effort, call_type=call_type,
                prev_response_id=prev_response_id, since=since,
                cache_anchor_index=cache_anchor_index,
                tool_choice=tool_choice,
                one_shot_tail=one_shot_tail,
            )
        retry = _with_retry
        if cfg.backend == "anthropic":
            reply = anthropic_tools(
                history, tools, cfg, system, max_tokens, timeout, effort, retry,
                cache_anchor_index,
                one_shot_tail=resolve_one_shot_tail(call_type, one_shot_tail),
            )
        elif cfg.backend == "openai_responses":
            reply = openai_responses_tools(
                history, tools, cfg, system, max_tokens, timeout, effort, retry,
                prev_response_id, since,
            )
        elif cfg.backend == "openai":
            reply = openai_chat_tools(
                history, tools, cfg, system, max_tokens, timeout, effort, retry,
                tool_choice=tool_choice,
            )
        else:
            raise RuntimeError(f"no transport plugin for backend {cfg.backend!r}")
    except Exception as error:
        _note_status(started, call_type, cfg, None, error)
        raise
    latency_ms = int((time.monotonic() - started) * 1000)
    reply["latency_ms"] = latency_ms
    _record_call(
        history,
        tools,
        cfg,
        system,
        effort,
        call_type,
        reply,
        latency_ms,
    )
    _note_status(started, call_type, cfg, reply)
    return reply


def chat(messages: list[dict], cfg: LLMConfig | None = None, *, max_tokens: int = 4096,
         timeout: int = 600, effort: str | None = None, call_type: str = "") -> str:
    history = [message for message in messages if message.get("role") != "system"]
    system = "\n".join(
        str(message.get("content", "")) for message in messages if message.get("role") == "system"
    )
    return chat_tools(
        history, [], cfg, system=system, max_tokens=max_tokens, timeout=timeout,
        effort=effort, call_type=call_type,
    )["text"]


def extract_code(text: str) -> str:
    for fence in ("```python", "```py", "```"):
        if fence in text:
            return text.split(fence, 1)[1].split("```", 1)[0].strip()
    return text.strip()
