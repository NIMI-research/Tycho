"""Public model protocols and transports used by Tycho.

The harness speaks a small provider-neutral tool protocol.  This module translates it to
Anthropic Messages, OpenAI Responses, or an OpenAI-compatible Chat Completions endpoint.  It is
deliberately transport-only: orchestration, history retention, and action policy remain in the
agent.
"""

from __future__ import annotations

import base64
import copy
import json
import os
import re
import urllib.error
import urllib.request
from typing import Callable


Retry = Callable[[Callable[[], dict]], dict]

# Stands in for an assistant turn that has neither visible text nor a tool call (a reply that was
# reasoning only). Providers reject an empty text block, and a reasoning item must be followed by
# the output it belongs to, so such a turn is serialised with this minimal text instead.
EMPTY_ASSISTANT_PLACEHOLDER = "(no visible reply)"

# Calls whose conversation is never continued: a cache breakpoint on their own trailing messages
# would only buy a cache write that nothing reads back. Each such call says how many trailing
# messages are its own (`one_shot_tail`). Everything before them is the actor's conversation, and
# the only message breakpoint goes on its last message, so an already cached actor prefix is read
# and the call's own messages are billed as ordinary input. A tail of 0 means the call shares no
# cacheable prefix with the actor (it changes the tool list or the system prompt) and gets no
# message breakpoint at all; that is the default for these call types.
ONE_SHOT_CALL_TYPES = frozenset({"animation_summary", "terminal_meta_reflection"})

def is_one_shot_call(call_type: str | None) -> bool:
    return (call_type or "") in ONE_SHOT_CALL_TYPES


def resolve_one_shot_tail(call_type: str | None, one_shot_tail: int | None) -> int | None:
    """Trailing messages owned by a one-shot call; None for an ordinary, continued call."""
    if one_shot_tail is not None:
        return max(0, int(one_shot_tail))
    return 0 if is_one_shot_call(call_type) else None


def has_visible_text(content) -> bool:
    return isinstance(content, str) and bool(content.strip())


def strict_tool_specs(tools: list[dict]) -> list[dict]:
    """Return strict-mode schemas for Responses tools without changing optional-field semantics."""

    def strict_schema(schema: dict) -> dict:
        if not isinstance(schema, dict):
            return schema
        out = copy.deepcopy(schema)
        if isinstance(out.get("items"), dict):
            out["items"] = strict_schema(out["items"])
        for branch_key in ("anyOf", "oneOf", "allOf"):
            if isinstance(out.get(branch_key), list):
                out[branch_key] = [strict_schema(branch) for branch in out[branch_key]]
        if out.get("type") != "object":
            return out
        properties = out.get("properties") or {}
        originally_required = set(out.get("required") or [])
        for name, prop in list(properties.items()):
            prop = strict_schema(prop)
            if name not in originally_required and isinstance(prop, dict) and "type" in prop:
                types = prop["type"] if isinstance(prop["type"], list) else [prop["type"]]
                if "null" not in types:
                    prop["type"] = [*types, "null"]
            properties[name] = prop
        out["properties"] = properties
        out["required"] = list(properties)
        out["additionalProperties"] = False
        return out

    normalized = copy.deepcopy(tools)
    for tool in normalized:
        tool["schema"] = strict_schema(tool.get("schema") or {})
    return normalized


def normalize_usage(usage: dict | None) -> dict:
    """Normalize provider usage into fresh input, output, cache-read, and cache-write tokens.

    Anthropic Messages API usage reports fresh input separately from cache reads and writes;
    Chat Completions usage reports a prompt total that includes the cached tokens.
    """
    usage = usage or {}
    cache_read = int(
        usage.get("cache_read_input_tokens")
        or ((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        or 0
    )
    cache_write = int(usage.get("cache_creation_input_tokens") or 0)
    if "input_tokens" in usage:
        fresh = int(usage.get("input_tokens") or 0)
    else:
        fresh = max(0, int(usage.get("prompt_tokens") or 0) - cache_read)
    return {
        "in": fresh,
        "out": int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
        "cache_read": cache_read,
        "cache_write": cache_write,
    }


def _post_json(url: str, body: dict, headers: dict, timeout: int, retry) -> dict:
    data = json.dumps(body).encode()

    def send() -> dict:
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            exc._tycho_body = detail  # type: ignore[attr-defined]
            if detail:
                exc.msg = f"{exc.reason}; provider response: {detail[:2000]}"
            raise

    return retry(send)


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


# Anthropic Messages ---------------------------------------------------------------------------


def _anthropic_part(part: dict) -> dict:
    if "text" in part:
        return {"type": "text", "text": part["text"]}
    if "image_png" in part:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": base64.b64encode(part["image_png"]).decode(),
            },
        }
    return {"type": "text", "text": ""}


def _anthropic_content(content, *, empty: str = "(elided)") -> list[dict]:
    """Content blocks for a plain message; never an empty or whitespace-only text block."""
    if isinstance(content, str):
        blocks = [{"type": "text", "text": content}]
    else:
        blocks = [_anthropic_part(part) for part in content or []]
    blocks = [
        block for block in blocks
        if not (block.get("type") == "text" and not str(block.get("text", "")).strip())
    ]
    return blocks or [{"type": "text", "text": empty}]


def _anthropic_cache_control() -> dict:
    control = {"type": "ephemeral"}
    ttl = os.environ.get("ANTHROPIC_CACHE_TTL", "")
    if ttl:
        control["ttl"] = ttl
    return control


def _anthropic_cache_on() -> bool:
    from tycho.agent.context_config import prompt_caching_on

    return prompt_caching_on()


def rolling_cache_breakpoint_index(n_messages: int, stable_upto: int | None = None) -> int | None:
    if not _anthropic_cache_on() or n_messages < 2:
        return None
    from tycho.agent.context_config import cache_rolling_every

    every = cache_rolling_every()
    if every <= 0:
        return None
    latest = n_messages - 2 if stable_upto is None else min(stable_upto, n_messages - 2)
    if latest < 0:
        return None
    return latest if every == 1 else max(0, (latest // every) * every)


def _anthropic_history(history: list[dict], cache_anchor_index: int | None,
                       *, one_shot_tail: int | None = None) -> list[dict]:
    messages = []
    for message in history:
        if message["role"] == "tool":
            results = []
            for result in message["results"]:
                content = [{"type": "text", "text": str(result.get("output", ""))}]
                if result.get("image_png") is not None:
                    content.append(_anthropic_part({"image_png": result["image_png"]}))
                results.append(
                    {"type": "tool_result", "tool_use_id": result["id"], "content": content}
                )
            messages.append({"role": "user", "content": results})
        elif message.get("tool_calls"):
            content = list(message.get("raw_reasoning") or [])
            if has_visible_text(message.get("content")):
                content.append({"type": "text", "text": message["content"]})
            content.extend(
                {
                    "type": "tool_use",
                    "id": call["id"],
                    "name": call["name"],
                    "input": call.get("input", {}),
                }
                for call in message["tool_calls"]
            )
            messages.append({"role": "assistant", "content": content})
        else:
            role = "assistant" if message["role"] == "assistant" else "user"
            content = list(message.get("raw_reasoning") or []) if role == "assistant" else []
            content.extend(_anthropic_content(
                message.get("content", ""),
                empty=EMPTY_ASSISTANT_PLACEHOLDER if role == "assistant" else "(elided)",
            ))
            messages.append({"role": role, "content": content})
    for index in cache_message_breakpoints(messages, cache_anchor_index, one_shot_tail=one_shot_tail):
        _mark_cache_breakpoint(messages, index)
    return messages


def cache_message_breakpoints(messages: list[dict], cache_anchor_index: int | None,
                              *, one_shot_tail: int | None = None) -> list[int]:
    """At most two message breakpoints: the frontier, then the previous call's frontier, then
    the stable anchor.

    Providers look back only about 20 content blocks from a breakpoint for an existing cache
    entry. A committed action sequence can append more than that, so the previous call's
    frontier (the message before the last assistant message) is marked explicitly.

    A one-shot call (`one_shot_tail` is not None, see ONE_SHOT_CALL_TYPES) gets at most one
    breakpoint, on the last message that is not its own, and none when its tail is 0.
    """
    if one_shot_tail is not None:
        return one_shot_breakpoints(
            len(messages), one_shot_tail,
            frontier=cache_frontier_index, anchor=rolling_cache_breakpoint_index,
            cache_anchor_index=cache_anchor_index,
        )
    anchor = rolling_cache_breakpoint_index(len(messages), cache_anchor_index)
    frontier = cache_frontier_index(len(messages))
    if frontier is None:
        return [] if anchor is None else [anchor]
    picks = [frontier]
    last_assistant = next(
        (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "assistant"),
        None,
    )
    previous = last_assistant - 1 if last_assistant is not None else None
    for candidate in (previous, anchor):
        if candidate is not None and candidate >= 0 and candidate not in picks and len(picks) < 2:
            picks.append(candidate)
    return picks


def one_shot_breakpoints(n_messages: int, one_shot_tail: int, *, frontier, anchor,
                         cache_anchor_index: int | None) -> list[int]:
    """Breakpoint for a one-shot call: the end of the conversation it was appended to.

    `frontier` and `anchor` are the caller's index helpers, so the same switches that disable
    message breakpoints for ordinary calls disable this one. With the frontier off, ordinary
    calls cache only up to the stable anchor, so that is the furthest point worth marking.
    """
    existing = n_messages - max(0, int(one_shot_tail))
    if one_shot_tail <= 0 or existing < 1:
        return []
    if frontier(existing) is not None:
        return [existing - 1]
    stable = anchor(n_messages, cache_anchor_index)
    return [] if stable is None else [min(stable, existing - 1)]


def cache_frontier_index(n_messages: int) -> int | None:
    """Last message: a within-turn cache breakpoint beyond the stable anchor.

    The stable anchor excludes recent turns that retention may still mutate, so without this
    breakpoint those turns are billed as fresh input on every call of a tool loop.
    TYCHO_CACHE_FRONTIER=0 disables it.
    """
    if os.environ.get("TYCHO_CACHE_FRONTIER", "1").strip().lower() in ("0", "off", "false"):
        return None
    if not _anthropic_cache_on() or n_messages < 2:
        return None
    from tycho.agent.context_config import cache_rolling_every

    return n_messages - 1 if cache_rolling_every() > 0 else None


def _mark_cache_breakpoint(messages: list[dict], index: int) -> None:
    """Mark the last cacheable block at or before `index` (never a thinking block)."""
    for message in reversed(messages[: index + 1]):
        for block in reversed(message.get("content") or []):
            if block.get("type") in ("text", "image", "tool_result", "tool_use"):
                block["cache_control"] = _anthropic_cache_control()
                return


# Reasoning shares the output-token limit with the visible reply on both APIs. The answer budget
# the harness asks for is therefore raised by an effort-dependent allowance, so that reasoning
# cannot crowd out the reply or truncate a tool call.
REASONING_ALLOWANCE = {"low": 8000, "medium": 16000, "high": 24000, "xhigh": 40000, "max": 56000}
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"


def output_limit_with_reasoning(max_tokens: int, effort: str) -> int:
    """Output-token limit for a call whose reasoning counts against the same limit."""
    if not effort:
        return max(max_tokens, 16000)
    return max(max_tokens, 4000) + REASONING_ALLOWANCE.get(effort, 24000)


def _anthropic_prefix_mismatch() -> str:
    """ANTHROPIC_THINKING_PREFIX_MISMATCH: error | drop_block; empty leaves the field unset."""
    value = os.environ.get("ANTHROPIC_THINKING_PREFIX_MISMATCH", "").strip().lower()
    return "" if value in ("", "off", "none", "0", "false") else value


def _anthropic_thinking(body: dict, effort: str, max_tokens: int) -> None:
    effort = (os.environ.get("ANTHROPIC_EFFORT") or effort or "").lower()
    if effort in ("off", "none", "0", "false"):
        effort = ""
    if effort:
        body["output_config"] = {"effort": effort}
    mode = os.environ.get("ANTHROPIC_THINKING", "off").lower()
    if mode in ("", "off", "none", "0", "false"):
        return
    if mode == "enabled":
        budget = int(
            os.environ.get(
                "ANTHROPIC_THINKING_BUDGET_TOKENS",
                str(min(max(max_tokens // 2, 1024), 16000)),
            )
        )
        body["max_tokens"] = max(body["max_tokens"], budget + 1024)
        body["thinking"] = {"type": "enabled", "budget_tokens": budget}
        return
    # Adaptive thinking: the model decides how much to think, steered by the effort level.
    # Thinking counts against max_tokens, so the limit gets the reasoning allowance. The display
    # setting controls only whether a readable summary is returned with each thinking block.
    thinking = {"type": "adaptive"}
    display = os.environ.get("ANTHROPIC_THINKING_DISPLAY", "summarized").strip().lower()
    if display not in ("", "default"):
        thinking["display"] = display
    mismatch = _anthropic_prefix_mismatch()
    if mismatch:
        thinking["block_binding"] = {"prefix_mismatch_behavior": mismatch}
    body["thinking"] = thinking
    body["max_tokens"] = output_limit_with_reasoning(max_tokens, effort)


def anthropic_headers(api_key: str) -> dict:
    """Request headers of a Messages call (pure; also used by transport contract tests)."""
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": os.environ.get("ANTHROPIC_VERSION", "2023-06-01"),
        "x-api-key": api_key,
    }
    betas = [item.strip() for item in os.environ.get("ANTHROPIC_BETA", "").split(",") if item.strip()]
    adaptive = os.environ.get("ANTHROPIC_THINKING", "off").lower() not in (
        "", "off", "none", "0", "false", "enabled",
    )
    if adaptive and _anthropic_prefix_mismatch() and THINKING_BINDING_BETA not in betas:
        # thinking.block_binding is accepted only together with this beta value.
        betas.append(THINKING_BINDING_BETA)
    if betas:
        headers["anthropic-beta"] = ",".join(betas)
    return headers


def anthropic_request(history, tools, cfg, system, max_tokens, effort,
                      cache_anchor_index=None, *, one_shot_tail: int | None = None) -> dict:
    """Build the Messages request body (pure; also used by transport contract tests)."""
    mapped_tools = [
        {"name": t["name"], "description": t["description"], "input_schema": t["schema"]}
        for t in tools
    ]
    if mapped_tools and _anthropic_cache_on():
        mapped_tools[-1]["cache_control"] = _anthropic_cache_control()
    body = {
        "model": cfg.model,
        "messages": _anthropic_history(history, cache_anchor_index, one_shot_tail=one_shot_tail),
        "max_tokens": max_tokens,
        "tools": mapped_tools,
    }
    if system:
        body["system"] = (
            [{"type": "text", "text": system, "cache_control": _anthropic_cache_control()}]
            if _anthropic_cache_on()
            else system
        )
    _anthropic_thinking(body, effort, max_tokens)
    return body


def anthropic_tools(history, tools, cfg, system, max_tokens, timeout, effort, retry,
                    cache_anchor_index=None, *, one_shot_tail: int | None = None) -> dict:
    body = anthropic_request(
        history, tools, cfg, system, max_tokens, effort, cache_anchor_index, one_shot_tail=one_shot_tail,
    )
    response = _post_json(
        f"{cfg.base_url}/messages", body, anthropic_headers(cfg.api_key), timeout, retry
    )
    text, reasoning, calls, raw_reasoning = "", [], [], []
    for block in response.get("content", []):
        kind = block.get("type")
        if kind == "text":
            text += block.get("text", "")
        elif kind == "tool_use":
            calls.append(
                {"id": block["id"], "name": block["name"], "input": block.get("input", {})}
            )
        elif kind in ("thinking", "redacted_thinking"):
            raw_reasoning.append(block)
            if block.get("thinking"):
                reasoning.append(block["thinking"])
    return {
        "text": text,
        "tool_calls": calls,
        "stop": response.get("stop_reason", ""),
        "reasoning": "\n".join(reasoning),
        "raw_reasoning": raw_reasoning or None,
        "usage": normalize_usage(response.get("usage")),
    }


# OpenAI Responses ------------------------------------------------------------------------------


def _responses_part(part: dict) -> dict:
    if "text" in part:
        return {"type": "input_text", "text": part["text"]}
    if "image_png" in part:
        return {"type": "input_image", "image_url": _data_url(part["image_png"])}
    return {"type": "input_text", "text": ""}


def responses_input(history: list[dict], *, since: int = 0, delta: bool = False) -> list[dict]:
    """Translate Tycho history to Responses items; also used by transport contract tests."""
    source = history[since:] if delta and since else history
    items = []
    for message in source:
        role = message["role"]
        if role == "tool":
            for result in message["results"]:
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": result.get("id", ""),
                        "output": str(result.get("output", "")),
                    }
                )
                if result.get("image_png") is not None:
                    items.append(
                        {"role": "user", "content": [_responses_part({"image_png": result["image_png"]})]}
                    )
        elif message.get("tool_calls"):
            items.extend(message.get("reasoning_items") or [])
            if message.get("content"):
                items.append({"role": "assistant", "content": message["content"]})
            for call in message["tool_calls"]:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": call["name"],
                        "arguments": json.dumps(call.get("input", {})),
                    }
                )
        elif message.get("reasoning_items"):
            items.extend(message["reasoning_items"])
            content = message.get("content")
            if role == "assistant" and not isinstance(content, list) \
                    and not has_visible_text(content):
                # A reasoning item must not be left directly before the next user message.
                content = EMPTY_ASSISTANT_PLACEHOLDER
            if content:
                items.append(
                    {
                        "role": role,
                        "content": [_responses_part(p) for p in content]
                        if isinstance(content, list)
                        else content,
                    }
                )
        elif isinstance(message.get("content"), list):
            items.append(
                {"role": role, "content": [_responses_part(p) for p in message["content"]]}
            )
        else:
            content = message.get("content", "")
            if role == "assistant" and not has_visible_text(content):
                content = EMPTY_ASSISTANT_PLACEHOLDER
            items.append({"role": role, "content": content})
    return items


_GPT_VERSION = re.compile(r"gpt-(\d+)(?:\.(\d+))?")


def system_goes_in_input(model: str) -> bool:
    """True when the system prompt must be the first developer message instead of `instructions`.

    TYCHO_SYSTEM_AS_DEVELOPER=on|off overrides; the default (auto) applies to GPT-6.2 and later."""
    mode = os.environ.get("TYCHO_SYSTEM_AS_DEVELOPER", "auto").strip().lower()
    if mode in ("1", "on", "true"):
        return True
    if mode in ("0", "off", "false"):
        return False
    m = _GPT_VERSION.search(model or "")
    return bool(m) and (int(m.group(1)), int(m.group(2) or 0)) >= (6, 2)


def responses_tools(tools: list[dict]) -> list[dict]:
    """Function tools of a Responses call.

    By default each tool carries its schema as the harness defines it, with ``strict: false``:
    optional arguments stay optional and the model omits the ones it does not use. The field is
    sent explicitly because a Responses request without it is converted to strict mode when the
    schema allows. OPENAI_STRICT_TOOLS=1 sends the tools in strict mode instead: every property
    becomes required, optional ones become nullable, and the arguments are guaranteed to match
    the schema.
    """
    if os.environ.get("OPENAI_STRICT_TOOLS", "").strip().lower() in ("1", "on", "true"):
        return [
            {
                "type": "function",
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["schema"],
                "strict": True,
            }
            for tool in strict_tool_specs(tools)
        ]
    return [
        {
            "type": "function",
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["schema"],
            "strict": False,
        }
        for tool in tools
    ]


def responses_request(history, tools, cfg, system, max_tokens, effort,
                      prev_response_id=None, since=0) -> dict:
    effort = (effort or "").lower()
    if effort in ("off", "none", "0", "false"):
        effort = ""
    stateless = os.environ.get("OPENAI_STATELESS_REASONING", "") in ("1", "on", "true")
    delta = not stateless and prev_response_id is not None
    body = {
        "model": cfg.model,
        "input": responses_input(history, since=since, delta=delta),
        "max_output_tokens": output_limit_with_reasoning(max_tokens, effort),
        "tools": responses_tools(tools),
        "tool_choice": "auto",
    }
    if not tools:
        body.pop("tools")
        body.pop("tool_choice")
    if system:
        if system_goes_in_input(cfg.model):
            # Models from GPT-6.2 on append top-level `instructions` after the input, outside every
            # cache breakpoint. Send the system prompt as the first developer message instead so the
            # prefix is cacheable. With a live stored chain the server already holds it.
            if not delta:
                body["input"] = [{"role": "developer", "content": system}] + list(body["input"])
        else:
            body["instructions"] = system
    if effort:
        body["reasoning"] = {"effort": effort}
    if stateless:
        body["store"] = False
        body["include"] = ["reasoning.encrypted_content"]
        has_prior = any(message.get("reasoning_items") for message in history)
        body.setdefault("reasoning", {})["context"] = "all_turns" if has_prior else "current_turn"
    elif prev_response_id is not None:
        body["store"] = True
        body["previous_response_id"] = prev_response_id
    elif os.environ.get("OPENAI_REASONING_CONTINUITY", "") in ("1", "on", "true"):
        body["store"] = True
    return body


def parse_responses(response: dict, *, keep_reasoning: bool) -> dict:
    text, calls, reasoning_items = "", [], []
    for item in response.get("output", []):
        kind = item.get("type")
        if kind == "function_call":
            calls.append(
                {
                    "id": item.get("call_id", item.get("id", "")),
                    "name": item["name"],
                    "input": json.loads(item.get("arguments") or "{}"),
                }
            )
        elif kind == "message":
            for block in item.get("content", []):
                if block.get("type") in ("output_text", "text"):
                    text += block.get("text", "")
        elif kind == "reasoning" and keep_reasoning:
            reasoning_items.append(item)
    usage = response.get("usage") or {}
    details = usage.get("input_tokens_details") or {}
    cache_read = int(details.get("cached_tokens") or 0)
    cache_write = int(details.get("cache_write_tokens") or 0)
    total_input = int(usage.get("input_tokens") or 0)
    return {
        "text": text,
        "tool_calls": calls,
        "stop": response.get("status", ""),
        "reasoning": "",
        "raw_reasoning": None,
        "usage": {
            "in": max(0, total_input - cache_read - cache_write),
            "out": int(usage.get("output_tokens") or 0),
            "cache_read": cache_read,
            "cache_write": cache_write,
        },
        "response_id": response.get("id"),
        "reasoning_items": reasoning_items,
    }


def openai_responses_tools(history, tools, cfg, system, max_tokens, timeout, effort, retry,
                           prev_response_id=None, since=0) -> dict:
    body = responses_request(
        history, tools, cfg, system, max_tokens, effort,
        prev_response_id=prev_response_id, since=since,
    )
    response = _post_json(
        f"{cfg.base_url}/responses",
        body,
        {"Content-Type": "application/json", "Authorization": f"Bearer {cfg.api_key}"},
        timeout,
        retry,
    )
    stateless = os.environ.get("OPENAI_STATELESS_REASONING", "") in ("1", "on", "true")
    return parse_responses(response, keep_reasoning=stateless)


# OpenAI-compatible Chat Completions -------------------------------------------------------------


def _openai_chat_template_kwargs(effort: str | None) -> dict:
    """Map Tycho reasoning controls to the chat-template arguments of OpenAI-compatible servers."""
    if effort is None:
        return {}
    if effort.strip().lower() in ("", "off", "none", "0", "false"):
        return {"enable_thinking": False}
    return {
        "enable_thinking": True,
        "preserve_thinking": True,
        "reasoning_effort": effort,
    }


def _openai_reasoning_content(message: dict) -> str:
    """Return the reasoning text from either field that OpenAI-compatible servers use."""
    value = message.get("reasoning_content")
    if value is None:
        value = message.get("reasoning")
    if value is None and isinstance(message.get("raw_reasoning"), str):
        value = message["raw_reasoning"]
    return str(value or "")


def _openai_preserve_reasoning(target: dict, source: dict) -> None:
    reasoning = _openai_reasoning_content(source)
    if reasoning:
        # OpenAI-compatible servers read one field name or the other; both are sent.
        target["reasoning_content"] = reasoning
        target["reasoning"] = reasoning


def openai_chat_tools(
    history,
    tools,
    cfg,
    system,
    max_tokens,
    timeout,
    effort,
    retry,
    *,
    tool_choice: str | None = None,
) -> dict:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    for message in history:
        if message["role"] == "tool":
            for result in message["results"]:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": result["id"],
                        "content": str(result.get("output", "")),
                    }
                )
                if result.get("image_png") is not None:
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Current frame:"},
                                {"type": "image_url", "image_url": {"url": _data_url(result["image_png"])}},
                            ],
                        }
                    )
        elif message.get("tool_calls"):
            assistant = {
                "role": "assistant",
                "content": message.get("content") or None,
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call.get("input", {})),
                        },
                    }
                    for call in message["tool_calls"]
                ],
            }
            _openai_preserve_reasoning(assistant, message)
            messages.append(assistant)
        elif isinstance(message.get("content"), list):
            content = []
            for part in message["content"]:
                if "text" in part:
                    content.append({"type": "text", "text": part["text"]})
                elif "image_png" in part:
                    content.append({"type": "image_url", "image_url": {"url": _data_url(part["image_png"])}})
            messages.append({"role": message["role"], "content": content})
        else:
            outgoing = {"role": message["role"], "content": message.get("content", "")}
            if message["role"] == "assistant":
                _openai_preserve_reasoning(outgoing, message)
            messages.append(outgoing)
    body = {
        "model": cfg.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["schema"],
                },
            }
            for tool in tools
        ],
    }
    if not tools:
        body.pop("tools")
    elif tool_choice is not None:
        tool_names = {tool.get("name") for tool in tools}
        if tool_choice not in tool_names:
            raise ValueError(f"tool_choice {tool_choice!r} is not present in the active tool schema")
        body["tool_choice"] = {
            "type": "function",
            "function": {"name": tool_choice},
        }
    template_kwargs = _openai_chat_template_kwargs(effort)
    if template_kwargs:
        body["chat_template_kwargs"] = template_kwargs
    response = _post_json(
        f"{cfg.base_url}/chat/completions",
        body,
        {"Content-Type": "application/json", "Authorization": f"Bearer {cfg.api_key}"},
        timeout,
        retry,
    )
    message = response["choices"][0]["message"]
    calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        try:
            arguments = json.loads(call["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            continue
        calls.append(
            {
                "id": call.get("id", f"call_{index}"),
                "name": call["function"]["name"],
                "input": arguments,
            }
        )
    reasoning = _openai_reasoning_content(message)
    raw_usage = response.get("usage") or {}
    reasoning_tokens = int(
        (raw_usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    )
    return {
        "text": message.get("content") or "",
        "tool_calls": calls,
        "stop": response["choices"][0].get("finish_reason", ""),
        "reasoning": reasoning,
        "raw_reasoning": reasoning or None,
        "usage": normalize_usage(raw_usage),
        "reasoning_tokens": reasoning_tokens,
    }
