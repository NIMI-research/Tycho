"""Tycho — Freeform agent: an unconstrained file-system agent harness.

Instead of reassembling a structured prompt and parsing a tool choice each turn, Tycho runs
ONE GROWING CONVERSATION per game in which the model freely:
  - reads the workspace (frames as hex + PNG, exact diffs, scene graphs) via base tools
    it's trained on (ls / read_file / run_python),
  - writes/revises beliefs to notes/actor_beliefs.md (notes/world_model.md in single mode);
    this prose is its durable reasoning record, and in orch/trigger mode it is also the
    actor-to-builder channel,
  - emits scored controls through guarded commit_actions sequences; the harness still submits
    one primitive control per engine callback.
No experiment/explore/plan scaffolding — the agent decides its own scientific flow.

Mechanics:
  - Native tool use through a provider-neutral `chat_tools` protocol.
  - The current frame's PNG is attached in-context each turn; older frames stay on disk,
    retrievable by tool. Hex grids older than TYCHO_GRID_KEEP turns are dropped from context
    (kept on disk + as diffs) so the 64x64 grids don't bloat the conversation.
  - One conversation spans the whole game. A committed sequence returns one aggregate result
    after it completes or is interrupted; every primitive frame remains durable in the workspace.

Env: LLM_BACKEND/LLM_MODEL, TYCHO_EFFORT (defaults LLM_EFFORT), TYCHO_MAX_TOOL_STEPS (ordinary
actor calls per turn before a soft action reminder; default 25), TYCHO_MAX_LLM_CALLS (whole-game
ceiling; default 1100 — on hit the agent STOPS cleanly via is_done, it does NOT autopilot),
TYCHO_MAX_INFERENCE_COST_PER_GAME / _PER_LEVEL (list-price cost in USD; 0 disables),
TYCHO_GRID_KEEP (turns of grid/image kept in context; default 3),
TYCHO_VISION (attach current-frame PNG; default on), TYCHO_MAX_TOKENS (default 24000),
TYCHO_TOOL_FLAVOR (tool naming: claude|gemini|generic; default auto from the model).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import shlex
from collections import Counter

from arcengine import GameAction

from tycho.harness.animation_evidence import (
    AnimationEvidenceConfig,
    analyze_frame_sequence,
    animation_signature,
    contact_sheet_png_bytes,
    numeric_animation_summary,
    numeric_animation_summary_text,
    selected_frame_gif_bytes,
    selected_frame_jpeg_bytes,
    selected_frame_png_bytes,
)
from tycho.harness.agent import ActionChoice, Agent
from tycho.harness.actions import normalize_game_actions
from tycho.harness.frame_stack import (  # engine frame-stack rule (single source)
    decision_frame,
    level_was_entered,
    terminal_frame,
)
from tycho.workspace import optional_channels
from tycho.workspace.workspace import (
    GameWorkspace,
    SEED_MODEL_NOTE,
    SEED_MODEL_NOTE_BUILDER,
    grid_text,
)
from tycho.workspace.agent_tools import tool_specs, ToolExecutor, ACTION_HINT, canonical
from tycho.serving.llm_client import (
    LLMConfig,
    chat_tools,
    is_context_limit_error,
    response_id_continuity_enabled,
)
from tycho.serving.public_backends import EMPTY_ASSISTANT_PLACEHOLDER
from tycho.serving.pricing import PRICE_SCHEDULE, price_for, reply_usage, usage_cost_usd

from tycho.agent.colors import COLORMAP as _COLORMAP  # shared with the builder (single source)

from tycho.agent.action_commit import (
    MAX_ACTION_REPEAT,
    committed_sequence_echo,
    compact_grid_delta,
    evaluate_sparse_prediction,
    evaluate_world_model_prediction,
    frames_differing_from,
    game_over_sequence_result_text,
    macro_result_text,
    plan_reference_rejection,
    previous_level_commit_note,
    validate_commit_request,
    world_model_compile_source,
)
from tycho.agent.modes import (  # orchestration MODES table (single source of truth)
    PLAN_TRACKING_VARIANTS,
    resolve_mode,
)
from tycho.agent.events import Event, AgentSpec, AgentKind, on_events, on_agent_done  # event-driven agent graph
from tycho.agent.context_config import resolve_context_config  # caching/history config (single source)
from tycho.agent.vision import vision_profile  # per-model render scale + image-fidelity facts (single source)
from tycho.config.settings import animation_numeric_text_enabled
from tycho.config import TychoSettings  # typed, validated agent-core config (single source; replaces inline env reads)
from tycho.prompts.render import render_prompt  # Jinja prompt assembly (all conditionals live in the .j2)

# The actor system prompt (actor.system.j2) selects the world-model paragraph variant (single/orch/
# trigger, via {% include %} of partials/wm_*.j2). Development meta-reflection is an explicit
# terminal callback so it cannot consume or distort an action decision.
# (The perception-sentence conditionals that used to live here as _perception_sys + anchor constants
# are now {% if show_grid %}/{% if lossless_cells %} blocks in actor.system.j2 — visible where edited.)

log = logging.getLogger("tycho.agent")


def _flavor_for(model: str) -> str:
    m = (model or "").lower()
    if "claude" in m or "opus" in m or "sonnet" in m or "fable" in m:
        return "claude"
    if "gemma" in m or "gemini" in m:
        return "gemini"
    # Every other model gets the generic names (read_file/write_file/edit_file/ls/run_python).
    return "generic"


# Recorded tool-result cap. A full 64x64 grid plus short analysis fits; head-preserving clipping keeps
# row 0 visible. The model-facing result uses a separate cap in `agent_tools._clip_ends`.
_TRACE_RESULT_CAP = 8000
_ELIDE_FRAME_TEXT_TRIGGER = 1500
_ELIDE_TOOL_TEXT_TRIGGER = 200


class _AnimationSummaryUnavailable(Exception):
    """The summary call answered without a usable plain-text summary."""


def _assistant_history_text(reply: dict) -> str:
    """Text stored for an assistant turn that made no tool call.

    A reply can consist of reasoning only. Stored with empty content it would be serialised as an
    empty text block (rejected by the Anthropic Messages API, and it would stay in history) or
    leave a reasoning item with no output before the next user message. Store a minimal
    placeholder instead; the reasoning blocks are kept unchanged beside it.
    """
    text = reply.get("text", "") or ""
    return text if str(text).strip() else EMPTY_ASSISTANT_PLACEHOLDER


def _clip_trace(s: str, cap: int = _TRACE_RESULT_CAP) -> str:
    """Head-preserving clip for the recorded trace (not the model-facing output, which is clipped in
    agent_tools._clip_ends). Keeps the start so a grid print shows row 0; appends an explicit
    elision marker so truncation is visible, never silent."""
    s = str(s)
    return s if len(s) <= cap else s[:cap] + f"… [+{len(s) - cap} chars; read the file for the rest]"


def _decision_status_summary(trace: list[dict]) -> dict:
    """Reduce a full tool trace to small counters suitable for live status telemetry."""
    tools: Counter[str] = Counter()
    durations: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    non_tool_entries = 0
    for item in trace:
        if not isinstance(item, dict):
            continue
        name = str(item.get("tool") or "")
        if not name:
            non_tool_entries += 1
            continue
        tools[name] += 1
        duration = item.get("duration_ms")
        if isinstance(duration, (int, float)) and duration >= 0:
            durations[name] += float(duration)
        for flag in ("invalid", "deferred", "final_commit", "committed"):
            if item.get(flag):
                flags[flag] += 1
        if item.get("skipped"):
            flags["skipped"] += 1
        if name in {"write_file", "edit_file", "edit_function"}:
            args = item.get("args")
            path = str(args.get("path") or "") if isinstance(args, dict) else ""
            basename = path.replace("\\", "/").rsplit("/", 1)[-1].lower()
            if basename in {"world_model.py", "worldmodel.py"}:
                flags["world_model_edit"] += 1
            elif basename in {"world_model.md", "worldmodel.md"}:
                flags["world_model_note_write"] += 1
    if non_tool_entries:
        flags["non_tool_entries"] = non_tool_entries
    return {
        "tool_counts": dict(tools),
        "tool_duration_ms": dict(durations),
        "trace_flags": dict(flags),
    }


def action_outcome_label(state: str, *, level_just_completed: bool) -> str:
    """Classify what an action produced: ``game_over`` / ``level_complete`` / ``ongoing``.

    ``state`` is the engine state with the ``GameState.`` prefix already stripped.
    """
    if state == "GAME_OVER":
        return "game_over"
    if level_just_completed or state == "WIN":
        return "level_complete"
    return "ongoing"


def action_endpoint_grid(frames, *, outcome: str, state: str, level_just_completed: bool):
    """The grid an action actually PRODUCED, selected out of the engine's frame stack.

    Single seam for every "what did that action result in?" read in this module, so the index rule
    cannot be open-coded twice and drift (it already had been, in two places).

    * ``ongoing`` -- the next playable board, always ``frame[-1]``.
    * terminal (``level_complete`` / ``game_over``) -- the goal-reached or death render. The engine
      appends renders in strict order, so that is ``frame[-2]`` when this action ENTERED a new level
      (the new level's opening board is appended after the terminal) and ``frame[-1]`` when it did
      not (final-level WIN, or a GAME_OVER that armed no advance).

    ``frame[0]`` is never the answer: it is the first decorative animation tick, which on a real
    advance can differ from the pre-action board by a single cell. Grading a model's prediction
    against it means grading against a near-copy of the model's own input -- precisely on the level
    wins that carry the most learning signal.

    The advance test is ``level_just_completed and state != "WIN"``, mirroring the engine's own
    branch (``next_level()`` arms the advance iff ``not is_last_level()``, else calls ``win()``), so
    it stays right when a game completes a level and dies in the same action: ``lose()`` does not
    disarm an advance already armed, so the stack still ends on the new level's board.

    Returns ``None`` for an empty or missing stack -- a post-terminal ``perform_action`` returns
    ``frame == []``. See ``tycho.harness.frame_stack`` for the full engine derivation.
    """
    if frames is None or not len(frames):
        return None
    if outcome == "ongoing":
        return decision_frame(frames)
    return terminal_frame(
        frames,
        level_advanced=level_was_entered(state, level_completed=level_just_completed),
    )


class TychoAgent(Agent):
    name = "tycho"
    _ctx_logged = False   # one-shot guard: log the resolved context config once per process, not per game

    def __init__(self, tools=None):
        self.cfg = LLMConfig.from_env()
        # Reasoning. The effort defaults to "medium" when unset, because an EMPTY effort disables
        # thinking on every backend. Set TYCHO_EFFORT="off" to disable it deliberately. Chat
        # templates differ in how they read effort (a binary enable_thinking toggle, or the
        # literal low/medium/high value); the OpenAI-compatible transport forwards both fields.
        # Agent-core config is resolved and validated once through the typed TychoSettings. Read
        # self.settings.<field> below. Backend knobs stay in llm_client; context/vision/mode keep
        # their own typed resolvers, composed further down.
        self.settings = TychoSettings.from_env()
        _eff = self.settings.effort
        # "off"/none/0/"" → disable thinking (the agent's policy on top of the raw resolution). Kept
        # here (not in Settings) because it's the agent's interpretation of effort, not a parse.
        self.effort = "" if _eff.lower() in ("", "off", "none", "0") else _eff
        self.max_tool_steps = self.settings.max_tool_steps
        # (level, action[, row, col]) -> no-visible-change results since that control last changed
        # the grid; a click is counted per target cell (see _noop_key)
        self._noop_tally: dict = {}
        self.level_summary_max_rounds = self.settings.level_summary_max_rounds
        # Trigger policy: whether a failed automatic model check also ends a sequence committed
        # without a world-model guard (the earlier behaviour) instead of deferring the builder.
        self.trigger_interrupt_unguarded = self.settings.trigger_interrupt_unguarded
        # commit_actions shorthand: a per-action repeat count and a reference to the recorded plan.
        self.commit_plan_reference = self.settings.commit_plan_reference
        self.max_calls = self.settings.max_calls
        self.max_inference_cost_per_game = self.settings.max_inference_cost_per_game
        self.max_inference_cost_per_level = self.settings.max_inference_cost_per_level
        self._inference_price = price_for(self.cfg.model)
        if (self.max_inference_cost_per_game > 0 or self.max_inference_cost_per_level > 0) and (
            self._inference_price is None or not any(self._inference_price)
        ):
            raise ValueError(
                "A dollar-denominated inference budget requires a positive frozen public price "
                f"for LLM_MODEL={self.cfg.model!r}; no such rate is registered."
            )
        self.grid_keep = self.settings.grid_keep
        # Replayable provider reasoning eviction: keep it only on the most recent N assistant
        # turns (the long-context-overflow fix; default = grid_keep, resolved in Settings).
        self.reasoning_keep = self.settings.reasoning_keep
        self.vision = self.settings.vision
        # Base output budget. OpenAI Responses adds reasoning headroom; a chat-completions
        # endpoint reasons within this budget.
        self.max_tokens = self.settings.max_tokens
        self.retry_max_tokens = self.settings.retry_max_tokens
        # TYCHO_TEXT_GRID (full|diff|none) sets the STARTING grid/diff toggles (show_grid/show_diff
        # are derived properties on Settings); the agent can flip them mid-game via set_verbosity.
        self.show_grid = self.settings.show_grid
        self.show_diff = self.settings.show_diff
        # An observation plugin may add a further channel to each frame message.
        self._plugin_channel = optional_channels.enabled()
        # PERCEPTION GUARD: the agent must be able to SEE the board through at least one channel —
        # the inline grid text, the rendered image (vision), or a plugin channel. With vision OFF,
        # TYCHO_TEXT_GRID=diff/none and no plugin channel, the prompt would describe an image/grid
        # that isn't there (worst on turn 0, which has no prior diff either) and the agent would be
        # blind. Force the full grid text on in that case — perception is non-negotiable; the text
        # grid is the always-available fallback. Log it so the silent override is visible.
        if not self.vision and not self.show_grid and not self._plugin_channel:
            import sys as _sys
            print(f"[tycho] vision off + TYCHO_TEXT_GRID={self.settings.text_grid} would leave NO board "
                  f"channel — forcing the full grid text ON (perception is required).", file=_sys.stderr)
            self.show_grid = True
            self.show_diff = True
        self.diff_mode = "on" if self.show_diff else "off"
        flavor = self.settings.tool_flavor or _flavor_for(self.cfg.model)
        self._flavor = flavor
        # Resolve the four policies through one declarative table. Model ownership, actor-invoked
        # delegation, and harness-triggered repair remain independent axes.
        self.mode = self.settings.mode
        self._mode_spec = resolve_mode(self.mode)
        # A config file may declare a multi-agent topology
        # (orchestration.agents) that env vars can't express. run_parallel passes the validated block
        # as JSON in TYCHO_AGENT_GRAPH; we parse it into AgentDecls here. None → fall back to the
        # MODES preset. A declared builder agent implies the dispatcher
        # even if the preset mode wouldn't — so a custom graph drives the build wiring, not TYCHO_MODE.
        self._agent_graph_decls = None
        if self.settings.agent_graph_json:
            import json as _json
            from tycho.agent.modes import resolve_agent_graph
            self._agent_graph_decls = resolve_agent_graph(_json.loads(self.settings.agent_graph_json))
        graph_has_builder_decl = bool(self._agent_graph_decls) and any(
            d.type == "builder" for d in self._agent_graph_decls)
        if graph_has_builder_decl and self._mode_spec.wm_variant == "none":
            raise ValueError(
                "TYCHO_AGENT_GRAPH declares a builder, but "
                f"TYCHO_MODE={self._mode_spec.name!r} disables the executable world-model loop. "
                "Use TYCHO_MODE=trigger/orchestrator or remove the builder graph.")
        if graph_has_builder_decl and self._mode_spec.include_builder:
            raise ValueError(
                "TYCHO_AGENT_GRAPH declares a harness-fired builder, but TYCHO_MODE is "
                f"{self._mode_spec.name!r} (actor-pull invoke_builder). Use TYCHO_MODE=trigger "
                "or remove the builder graph; the trigger+subagent hybrid is not wired.")
        # A declared graph with a BUILDER drives the build wiring even when TYCHO_MODE wasn't set to a
        # builder mode (a config may declare `orchestration.agents` with a builder but omit the scalar
        # `mode:`, which is all that flattens to TYCHO_MODE). Without this, the actor would keep the
        # single-mode prompt ("you write world_model.py inline") while the graph builder ALSO owns the
        # model — both think they own it. So when the graph adds a builder the preset didn't, switch
        # the actor's prompt/tooling to the harness-fired `trigger` semantics (builder owns the model;
        # actor consumes its report; no invoke tool). resolve_mode('trigger') is the canonical spec.
        if graph_has_builder_decl and not self._mode_spec.needs_builder:
            from tycho.agent.modes import resolve_mode as _resolve_mode
            self._mode_spec = _resolve_mode("trigger")
        # Keep the public agent mode label aligned with the canonical spec after graph-driven
        # normalization. A builder graph without an explicit scalar mode behaves as trigger, so
        # diagnostics/manifests should not continue to call the agent "single".
        self.mode = self._mode_spec.name
        # Kept as a derived convenience: many call sites still ask "is a builder in play?". It now
        # tracks include_builder (true for orchestrator; false for single AND for the future trigger
        # mode where the harness, not the actor's tool, fires the builder).
        self._orchestrator = self._mode_spec.include_builder
        # TYCHO_EDIT_FUNC=1 adds the function-granular edit_function tool to world-model actors.
        # Builders always receive it: their prompt asks for function-level refinement, while their
        # narrow tool set omits actor-only display controls such as set_verbosity.
        self._edit_func = self.settings.edit_func
        wm_prompt_enabled = self._world_model_enabled
        actor_edit_func = self._edit_func and wm_prompt_enabled
        self._tools_spec = tools or tool_specs(flavor, include_builder=self._orchestrator,
                                               include_edit_func=actor_edit_func,
                                               world_model_enabled=wm_prompt_enabled,
                                               harness_fires_builder=(
                                                   self._mode_spec.harness_fires_builder
                                               ),
                                               trigger_interrupt_unguarded=(
                                                   self.trigger_interrupt_unguarded
                                               ),
                                               commit_repeat_max=(
                                                   MAX_ACTION_REPEAT
                                                   if self.commit_plan_reference else 0
                                               ),
                                               commit_plan=self._plan_reference_offered())
        # PER-MODEL vision profile (single source of truth, vision.py): render scale + whether THIS
        # model's encoder sees the image losslessly per cell. Drives BOTH the PNG render scale and
        # the perception sentence — decoupled (lossless ⊥ text-inlined). lossless_cells is asserted
        # in the prompt only when vision is ON (no image → no fidelity claim).
        self._vision_profile = vision_profile(self.cfg.model)
        _img_lossless = self.vision and self._vision_profile.lossless_cells
        self._sys = render_prompt(
            "actor.system", colormap=_COLORMAP, wm_variant=self._mode_spec.wm_variant,
            vision=self.vision, show_grid=self.show_grid, show_diff=self.show_diff,
            lossless_cells=_img_lossless,
            meta_reflect=self.settings.meta_reflect,
            trigger_interrupt_unguarded=self.trigger_interrupt_unguarded,
            auto_plan_record=self.settings.auto_plan_record,
            commit_plan_reference=self.commit_plan_reference,
            # Only name edit_function where the actor is actually offered it.
            edit_func=actor_edit_func)
        self.animation_summary_enabled = self.settings.animation_summary and self.vision
        self.animation_summary_video_enabled = (
            self.settings.animation_summary_video and _supports_animation_video(self.cfg)
        )
        self.animation_summary_video_format = self.settings.animation_summary_video_format
        self.animation_summary_include_game_over = self.settings.animation_summary_include_game_over
        self.animation_summary_max_per_level = self.settings.animation_summary_max_per_level
        self.animation_evidence_keep_per_level = self.settings.animation_evidence_keep_per_level
        self.animation_summary_max_tokens = self.settings.animation_summary_max_tokens
        self._animation_evidence_config = AnimationEvidenceConfig(
            max_keyframes=self.settings.animation_summary_max_keyframes)
        self._animation_summary_scale = max(4, min(8, self._vision_profile.render_scale))
        self._animation_summary_video_scale = self._vision_profile.render_scale
        # Context-management + prompt-caching config — resolved through ONE source of truth
        # (tycho/agent/context_config.py) with orthogonal, self-describing switches and CACHE-FRIENDLY
        # DEFAULTS (prompt_caching ON, history=tail_evict). The older names TYCHO_CONTEXT_MODE and
        # LLM_PROMPT_CACHE still resolve; the resolved config is logged at startup and stamped in
        # the manifest, so a run without caching is immediately visible.
        self._ctx_cfg = resolve_context_config(grid_keep_default=self.grid_keep)
        # history structure: tail_evict (append-only, cache-friendly) | truncate (mutate old turns,
        # cache-hostile) | collapse (deprecated). Kept on self.context_mode for the consumers below.
        self.context_mode = self._ctx_cfg.history
        self.cache_image_keep = self._ctx_cfg.image_keep
        self.cache_image_evict_mult = self._ctx_cfg.image_evict_mult
        self.cache_text_keep = self._ctx_cfg.text_keep
        self.evict_each_llm_call = self._ctx_cfg.evict_each_llm_call
        self.context_emergency_compaction = self._ctx_cfg.emergency_compaction
        self.context_emergency_soft_tokens = self._ctx_cfg.emergency_soft_tokens
        self.context_emergency_keep_turns = self._ctx_cfg.emergency_keep_turns
        self.context_emergency_recent_actions = self._ctx_cfg.emergency_recent_actions
        self.context_emergency_tool_results = self._ctx_cfg.emergency_tool_results
        # Hard ceiling on images per request — it must not exceed the serving endpoint's per-request
        # image limit, or the request is rejected. Batched eviction is gated on a threshold that can
        # exceed this cap, so the cap is a non-negotiable backstop after the batched pass.
        self.cache_image_cap = self._ctx_cfg.image_cap
        # Log the fully-resolved context config ONCE (the agent is built per game; a class flag
        # prevents one line per game) so a no-cache/wrong-history run is visible on the first log
        # line. It is also stamped into the manifest (run_parallel), so the config is recoverable
        # from the result, not just the log.
        if not TychoAgent._ctx_logged:
            import sys as _sys
            print(f"[tycho ctx config] {self._ctx_cfg.resolved()}", file=_sys.stderr)
            for _w in self._ctx_cfg.warnings():
                print(f"[tycho ctx config] ⚠ {_w}", file=_sys.stderr)
            _vp = self._vision_profile
            print(f"[tycho vision] model={self.cfg.model} render_scale={_vp.render_scale} "
                  f"lossless_cells={_vp.lossless_cells} ({_vp.note})", file=_sys.stderr)
            TychoAgent._ctx_logged = True

    @property
    def _world_model_enabled(self) -> bool:
        """Whether this mode carries the executable world-model loop."""
        return self._mode_spec.wm_variant != "none"

    def reset(self, game_id, available_actions, ws_root=None, resume=False):
        # ws_root: durable workspace base (results/<run>/ws); default = ephemeral mkdtemp.
        # resume: keep the agent-authored world_model.py / notes already on disk (don't re-seed).
        wm_enabled = self._world_model_enabled
        self.ws = GameWorkspace(game_id, root=ws_root, render=self.vision,
                                available_actions=available_actions, resume=resume,
                                render_scale=self._vision_profile.render_scale,
                                seed_world_model=wm_enabled,
                                wm_variant=getattr(self._mode_spec, "wm_variant", "single"))
        self.exec = ToolExecutor(self.ws, wm_feedback_enabled=wm_enabled)
        self.history: list[dict] = []     # the one growing conversation
        self.calls = 0
        self.token_stats = {"tokens_in": 0, "tokens_out": 0, "cache_read": 0, "cache_write": 0,
                            "latency_ms": 0, "length_stops": 0, "max_tokens_out": 0,
                            "context_compactions": 0, "reasoning_chain_rollovers": 0,
                            "max_prompt_tokens": 0}
        self._budget_level = 0
        self._budget_level_start_usd = 0.0
        self._done_reason: str | None = None
        self._last_prompt_tokens = 0
        self._last_context_compaction_at: tuple[int, int] | None = None
        self._last_context_compaction_history_len = -1
        self._context_compaction_streak = 0
        self._reasoning_chain_rollover_pending = False
        # A declared graph may include a harness-fired builder regardless of the preset mode — detect
        # it so the builder object + dispatcher get constructed to match the graph, not just TYCHO_MODE.
        self._graph_has_builder = bool(self._agent_graph_decls) and any(
            d.type == "builder" for d in self._agent_graph_decls)
        self.builder = None
        # A builder OBJECT is constructed whether the actor PULLS it (orchestrator) or the HARNESS
        # fires it (trigger / a declared-graph builder) — all need the same subagent.
        if self._mode_spec.needs_builder or self._graph_has_builder:
            from tycho.agent.builder import WorldModelBuilder, builder_system_prompt
            # builder shares the workspace/executor; its own lean conversation. Its tool set
            # excludes invoke_builder + commit_actions (it neither recurses nor acts).
            self.builder = WorldModelBuilder(
                self.cfg, self.exec, tool_specs(self._flavor, include_builder=False,
                                                include_edit_func=True,
                                                include_actions=False,
                                                include_set_verbosity=False),
                effort=self.effort, max_tokens=self.max_tokens,
                system_prompt=builder_system_prompt(
                    auto_plan_record=self.settings.auto_plan_record,
                    # The automatic model check exists only where the harness fires the builder.
                    harness_fires_builder=(
                        self._mode_spec.harness_fires_builder or self._graph_has_builder)))
        # trigger mode: the harness-side scheduler that fires the builder on (action committed ∧
        # world model mispredicts), rate-limited. None in single/orchestrator (additive — those
        # modes never consult it).
        self.dispatcher = None
        if self._mode_spec.harness_fires_builder or self._graph_has_builder:
            from tycho.agent.dispatcher import TriggerDispatcher
            self.dispatcher = TriggerDispatcher()
        self.builder_invocations = 0
        self._turn_builder_runs: list = []   # builder runs recorded in the current turn
        self._turn_wm_probe: dict | None = None   # trigger-mode probe result of the current turn
        self._build_agent_graph()
        self.t = 0                        # global trace turn
        self.level = 0                    # current level
        self._meta_reflection_finalized = False
        self._meta_reflection_result: dict | None = None
        self.turn_in_level = 0            # turn counter WITHIN the level
        self.prev_levels_done = 0         # to detect a level completion
        self._last_committed_control: str | None = None
        self._pending_game_over_event: dict | None = None
        self._pending_frame_boundary: str | None = "game_start"
        self._reset_animation_summary_level_state()
        self._turn_animation_summaries: list = []
        self._last_tool_trace: list = []
        self._pending_commit: dict | None = None
        self._commit_sequence = 0
        self._completed_commit_result: dict | None = None
        self._game_over_commit_result: dict | None = None
        # Proprietary GPT reasoning is hidden, but Responses-backed transports can retain it behind
        # an opaque response ID. The chain is reset at level/reset boundaries and by context rescue.
        # Stored opaque reasoning can improve continuity, but its server-side context cannot be
        # edited by client retention. The generic capability hook keeps that tradeoff in the
        # transport rather than hard-coding provider names into the agent.
        self._reasoning_continuity = response_id_continuity_enabled(self.cfg)
        self._prev_response_id = None
        self._chain_sent_upto = 0   # # of history items the SERVER already holds (delta watermark)
        self._log_io = self.settings.log_io
        if self._log_io:
            from tycho.serving.llm_client import start_recording, set_system_prompt
            start_recording()
            set_system_prompt(self._sys)       # retained call; records carry the prompt per call

    # ---- resume support (see tycho/harness/resume.py) ----
    # We snapshot ONLY mutable per-game state; the prompt (_sys), config, tool specs, executor and
    # builder are reconstructed by reset() (they hold no recoverable cross-turn state). The actor's
    # `history` IS the conversation and round-trips verbatim — bit-exact in legacy/cache mode (the
    # only modes used; rolling is deprecated). The journal checkpoints the complete workspace in
    # parallel; this actor snapshot carries only in-memory agent state.
    def snapshot_state(self) -> dict:
        return {
            "history": self.history,
            "calls": self.calls, "t": self.t, "level": self.level,
            "meta_reflection_finalized": getattr(
                self, "_meta_reflection_finalized", False
            ),
            "meta_reflection_result": getattr(
                self, "_meta_reflection_result", None
            ),
            "turn_in_level": self.turn_in_level, "prev_levels_done": self.prev_levels_done,
            "builder_invocations": self.builder_invocations,
            "token_stats": self.token_stats,
            "budget_level": self._budget_level,
            "budget_level_start_usd": self._budget_level_start_usd,
            "done_reason": self._done_reason,
            "last_action": getattr(self, "_last_action", None),
            "last_committed_control": getattr(self, "_last_committed_control", None),
            "last_row": getattr(self, "_last_row", None),
            "last_col": getattr(self, "_last_col", None),
            "pending_game_over_event": getattr(self, "_pending_game_over_event", None),
            "pending_frame_boundary": getattr(self, "_pending_frame_boundary", None),
            "pending_commit": getattr(self, "_pending_commit", None),
            "game_over_commit_result": getattr(self, "_game_over_commit_result", None),
            "commit_sequence": getattr(self, "_commit_sequence", 0),
            "animation_summary_cache": getattr(self, "_animation_summary_cache", {}),
            "animation_summary_count_this_level": getattr(self, "_animation_summary_count_this_level", 0),
            "animation_summary_last_signature": getattr(self, "_animation_summary_last_signature", None),
            "last_prompt_tokens": getattr(self, "_last_prompt_tokens", 0),
            "last_context_compaction_at": getattr(self, "_last_context_compaction_at", None),
            "last_context_compaction_history_len": getattr(
                self, "_last_context_compaction_history_len", -1
            ),
            "context_compaction_streak": getattr(self, "_context_compaction_streak", 0),
            "show_grid": self.show_grid,
            "show_diff": self.show_diff,
            "diff_mode": self.diff_mode,
            "ws_prev_grid": self.ws.prev_grid,
            "ws_turns": self.ws.turns,
            # trigger-mode dispatcher state (per-level fire counts for the kickoff message); absent in other modes.
            "dispatcher": self.dispatcher.snapshot() if self.dispatcher is not None else None,
        }

    def restore_state(self, s: dict) -> None:
        """Re-seat mutable state AFTER reset() has rebuilt ws/exec/builder against the durable dir."""
        self.history = s["history"]
        self.calls = s["calls"]; self.t = s["t"]; self.level = s["level"]
        self._meta_reflection_finalized = bool(
            s.get("meta_reflection_finalized", False)
        )
        self._meta_reflection_result = s.get("meta_reflection_result")
        self.turn_in_level = s["turn_in_level"]; self.prev_levels_done = s["prev_levels_done"]
        self.builder_invocations = s.get("builder_invocations", 0)
        self.token_stats = s.get("token_stats", self.token_stats)
        self._budget_level = int(s.get("budget_level", self.level))
        self._budget_level_start_usd = float(s.get("budget_level_start_usd", 0.0))
        self._done_reason = s.get("done_reason")
        self._last_action = s.get("last_action")
        self._last_committed_control = s.get("last_committed_control")
        self._last_row = s.get("last_row"); self._last_col = s.get("last_col")
        self._pending_game_over_event = s.get("pending_game_over_event")
        self._pending_commit = s.get("pending_commit")
        self._game_over_commit_result = s.get("game_over_commit_result")
        self._commit_sequence = int(s.get("commit_sequence", 0))
        boundary = s.get("pending_frame_boundary")
        self._pending_frame_boundary = (
            boundary if boundary in ("game_start", "level_start", "attempt_restart") else None
        )
        self._animation_summary_cache = s.get("animation_summary_cache", {})
        self._animation_summary_count_this_level = s.get("animation_summary_count_this_level", 0)
        self._animation_summary_last_signature = s.get("animation_summary_last_signature")
        self._last_prompt_tokens = s.get("last_prompt_tokens", 0)
        self._last_context_compaction_at = s.get("last_context_compaction_at")
        self._last_context_compaction_history_len = int(
            s.get("last_context_compaction_history_len", -1)
        )
        self._context_compaction_streak = int(s.get("context_compaction_streak", 0))
        self.show_grid = bool(s.get("show_grid", self.show_grid))
        self.show_diff = bool(s.get("show_diff", self.show_diff))
        self.diff_mode = str(s.get("diff_mode", "on" if self.show_diff else "off"))
        if self.diff_mode not in ("on", "summary", "off"):
            self.diff_mode = "on" if self.show_diff else "off"
        self.show_diff = self.diff_mode != "off"
        self.ws.prev_grid = s.get("ws_prev_grid")
        self.ws.turns = s.get("ws_turns", [])
        if self.dispatcher is not None and s.get("dispatcher") is not None:
            self.dispatcher.restore(s["dispatcher"])
        # Response IDs are ephemeral server state — a resumed game can't reuse the prior chain.
        # Drop it; the next call re-establishes from the restored client history.
        self.reset_reasoning_chain()

    def is_done(self, frames, latest_frame) -> bool:
        """Stop cleanly at a call or inference-cost budget boundary.

        Cost limits are checked between environment actions. This preserves the actor's policy up
        to termination and bounds overshoot to the calls used to choose one action. A level advance
        resets the per-level meter before any next-level summary, builder, or actor call.

        Stop once the whole-game LLM-call budget is spent instead of committing an uninformed
        fallback action. The harness checks `is_done` before spending the next environment action."""
        # A queued suffix needs no further inference. Let it drain unless the outer harness reaches
        # an action or terminal boundary; those controls remain authoritative.
        if self.has_pending_control():
            self._done_reason = None
            return False
        cost = self.inference_cost_usd()
        levels_done = int(getattr(latest_frame, "levels_completed", self._budget_level) or 0)
        if levels_done > self._budget_level:
            self._budget_level = levels_done
            self._budget_level_start_usd = cost or 0.0

        if self.max_inference_cost_per_game > 0 and cost is not None \
                and cost >= self.max_inference_cost_per_game:
            self._done_reason = "inference_cost_game_limit"
            return True
        level_cost = None if cost is None else max(0.0, cost - self._budget_level_start_usd)
        if self.max_inference_cost_per_level > 0 and level_cost is not None \
                and level_cost >= self.max_inference_cost_per_level:
            self._done_reason = "inference_cost_level_limit"
            return True
        if self.calls >= self.max_calls:
            self._done_reason = "llm_call_limit"
            return True
        self._done_reason = None
        return False

    def has_pending_control(self) -> bool:
        return self._has_pending_commit_actions()

    def _has_pending_commit_actions(self) -> bool:
        commit = getattr(self, "_pending_commit", None)
        return bool(
            commit
            and not commit.get("stop_reason")
            and int(commit.get("next_index", 0)) < len(commit.get("actions") or [])
        )

    @property
    def done_reason(self) -> str | None:
        return self._done_reason

    def inference_cost_usd(self) -> float | None:
        return usage_cost_usd(self.token_stats, price=self._inference_price)

    def inference_budget_state(self) -> dict:
        cost = self.inference_cost_usd()
        level_cost = None if cost is None else max(0.0, cost - self._budget_level_start_usd)
        return {
            "price_schedule": PRICE_SCHEDULE,
            "model": self.cfg.model,
            "usage": {key: int(self.token_stats.get(key, 0)) for key in (
                "tokens_in", "tokens_out", "cache_read", "cache_write",
            )},
            "cost_usd": cost,
            "level_cost_usd": level_cost,
            "max_cost_per_game_usd": self.max_inference_cost_per_game,
            "max_cost_per_level_usd": self.max_inference_cost_per_level,
            "stop_reason": self._done_reason,
        }

    def choose_action(self, frames, latest_frame, available_actions) -> ActionChoice:
        _decision_token_stats_before = dict(self.token_stats)
        grid = latest_frame.frame[-1]
        avail = [a.name for a in available_actions]
        game_avail = [a.name for a in normalize_game_actions(available_actions)]
        self._current_available_actions = list(avail)
        self._current_game_actions = list(game_avail)
        self._active_tools_spec = self._tools_with_available_actions(avail)
        state = str(latest_frame.state).replace("GameState.", "")
        levels_done = latest_frame.levels_completed
        self._turn_animation_summaries = []
        self._turn_builder_runs = []
        self._turn_wm_probe = None

        # --- LEVEL TRANSITION: levels_completed rose since last turn → a level was just solved.
        # First consolidate the just-finished level while the old-level transcript is still present;
        # then reset history and present the next level as a fresh decision problem. ---
        level_just_completed = levels_done > self.prev_levels_done
        self._observe_pending_commit(latest_frame, level_just_completed=level_just_completed)
        previous_level_commit_note = ""
        if level_just_completed:
            self._stop_pending_commit("level_complete")
            # The level-completing sequence's result belongs to the level it completed: put it in
            # the old transcript BEFORE consolidation reads it, and carry only a one-line labelled
            # note into the next level's fresh transcript.
            previous_level_commit_note = self._close_level_completing_commit()
            self._consolidate_completed_level()
            self._reset_history_for_new_level()   # THEN clear the transcript: each level is faced fresh,
                                                  # carry-forward lives on disk (notes/ + world_model.py),
                                                  # which the fresh-level frame message points the agent to.
            self.level += 1
            self.turn_in_level = 0
            self._reset_animation_summary_level_state()
            self.ws.new_level()               # fresh grid; no cross-level diff
            self.reset_reasoning_chain()      # SERVER chain re-establishes from the (now-empty) history
            self._pending_frame_boundary = "level_start"
        self.prev_levels_done = levels_done

        # action is what PRODUCED this frame; the very first frame of a level had no action
        # (it's the initial/reset state) → record None, not a misleading "RESET".
        self.ws.record(grid, level=self.level, turn_in_level=self.turn_in_level,
                       action=getattr(self, "_last_action", None) if self.turn_in_level > 0 else None,
                       row=getattr(self, "_last_row", None), col=getattr(self, "_last_col", None),
                       state=state, available=avail)
        self.exec.cur_grid = [list(map(int, row)) for row in grid]  # back-compat; unused since zoom removed
        self.exec.available = game_avail  # world-model auto-feedback expands only frame-declared game actions

        # Trigger mode checks the executable model after every primitive result. A failed check
        # runs the builder before the actor's next decision; whether it also ends a queued
        # sequence depends on that sequence's guard (see _trigger_model_check).
        trigger_fire = False
        had_game_over_event = bool(getattr(self, "_pending_game_over_event", None))
        if self.dispatcher is not None and had_game_over_event and self.calls < self.max_calls:
            self._stop_pending_commit("game_over_reset")
        elif self.dispatcher is not None and self.turn_in_level > 0:
            trigger_fire = self._trigger_model_check(avail)

        # Structural availability can change after an action. Never submit a now-unavailable queued
        # control, even under guard=none.
        pending = getattr(self, "_pending_commit", None)
        if pending and self._has_pending_commit_actions():
            next_action = pending["actions"][pending["next_index"]]["action"]
            if next_action not in set(avail):
                self._stop_pending_commit(f"next_action_unavailable:{next_action}")

        can_continue_commit = self._has_pending_commit_actions() and not (
            getattr(self, "_pending_commit", None) or {}
        ).get("stop_reason")

        animation_parts: list[dict] = []
        if not had_game_over_event:
            animation_parts = self._animation_summary_parts(
                latest_frame.frame,
                action=getattr(self, "_last_action", None),
                row=getattr(self, "_last_row", None),
                col=getattr(self, "_last_col", None),
                terminal="nonterminal",
                level_just_completed=level_just_completed,
                summarize=not can_continue_commit,
            )

        if can_continue_commit:
            if self.dispatcher is not None:
                self._dispatch(Event.ACTION_SUBMITTED, {
                    "level": self.level, "wm_inaccuracy_fire": False,
                })
            choice = self._emit_pending_choice()
            return self._finalize_choice(
                choice,
                trace=[],
                token_stats_before=_decision_token_stats_before,
            )

        # Feed the new frame as a FRESH USER MESSAGE: the grid INLINE (space-separated) + the
        # within-level diff, plus the rendered PNG. The prior tool-use turn was already closed
        # with its tool result, so this user message is well-formed.
        # ROLLING mode: collapse the PRIOR turn (its grid/image + tool transcript) down to just
        # the committed action BEFORE adding the new frame, so the persistent prefix is
        # [system, a1..a_{N-1}] — byte-stable across turns → prefix-cache hit; only the new grid
        # below is uncached. (No-op on the first turn / in truncate mode.)
        if self.context_mode == "collapse":
            self._collapse_prev_turn()

        content = self._game_over_evidence_parts()
        game_over_commit_text = self._game_over_commit_result_text()
        if game_over_commit_text:
            # Directly after the GAME_OVER evidence text, before its animation/PNG attachments.
            content.insert(1 if content else 0, {"text": game_over_commit_text})
        if previous_level_commit_note:
            content.append({"text": previous_level_commit_note})
        completed_commit = getattr(self, "_pending_commit", None)
        if completed_commit is not None:
            if not completed_commit.get("stop_reason"):
                completed_commit["stop_reason"] = "sequence_complete"
            content.append({"text": macro_result_text(completed_commit)})
            self._completed_commit_result = copy.deepcopy(completed_commit)
            self._discard_pending_commit()
        if not had_game_over_event:
            content.extend(animation_parts)
        frame_boundary = getattr(self, "_pending_frame_boundary", None)
        png = self.ws.current_png(self.level, self.turn_in_level) if self.vision else None
        if self.vision and not png:
            raise RuntimeError(
                f"Vision is enabled but the current observation PNG is missing "
                f"(level {self.level}, turn {self.turn_in_level})"
            )
        content.append({
            "text": self._frame_message(
                grid,
                state,
                avail,
                frame_boundary,
                completed_commit=completed_commit,
                image_attached=bool(png),
            )
        })
        self._pending_frame_boundary = None
        if png is not None:
            content.append({"image_png": png})
        # Parts of an observation plugin, if one is active. Only the latest frame carries them;
        # history retention drops older copies.
        if self._plugin_channel:
            content.extend(optional_channels.frame_parts(grid))
        self.history.append({"role": "user", "content": content})

        # truncate edits OLD turns in place (cache-hostile); tail_evict only mutates old heavy
        # payloads when a threshold is crossed (cache-friendly); collapse already collapsed the
        # prior turn above, so it has nothing per-turn to trim.
        if self.context_mode == "tail_evict":
            self._cache_mode_evict_if_needed()
        elif self.context_mode != "collapse":
            self._truncate_old_grids()

        _token_stats_before = dict(self.token_stats)
        # TRIGGER-MODE BUILDER — fires at the START of the turn: AFTER the new frame is recorded +
        # shown (so its inaccuracy probe sees the transition the just-arrived frame completes = the
        # PRIOR committed action's outcome), but BEFORE the actor reasons, so the actor decides THIS
        # turn's action on the freshly-corrected model. Guarded turn_in_level>0: turn 0 has no
        # within-level transition to learn from. No rate limit — the inaccuracy probe IS the gate
        # (correct model -> ACCURATE -> no fire). Additive: single/orchestrator have no dispatcher.
        if self.dispatcher is not None and had_game_over_event and self.calls < self.max_calls:
            self._dispatch(Event.GAME_OVER_RESET, {"level": self.level, "game_over_reset": True})
        elif self.dispatcher is not None and self.turn_in_level > 0:
            self._dispatch(Event.ACTION_SUBMITTED, {
                "level": self.level, "wm_inaccuracy_fire": trigger_fire,
            })
        # LEVEL_START builder fire: a NEW level's first frame is now recorded + shown. Fire the
        # builder so it can check the new init frame against the model BEFORE the actor acts — a
        # new level can introduce colors/layout/decode rules the prior-level model can't anticipate,
        # and the mispredict gate can't see that until an action lands (1 wasted turn). It reads
        # notes/level_<L-1>_insights.md (boundary consolidation). Skipped at game start
        # (level 0 turn 0). Placed AFTER the frame append + _turn_builder_runs reset so the report
        # is recorded in the trace and lands in history AFTER the new-level frame.
        # Gated on the frame boundary being a REAL level completion: turn 0 of a level above 0 is
        # also reached after an actor RESET or a GAME_OVER reset, where no level was finished and
        # the "just-finished level is now an observed terminal" kickoff would be false.
        elif self.dispatcher is not None and frame_boundary == "level_start" \
                and self.turn_in_level == 0 and self.level > 0 \
                and self.calls < self.max_calls:
            self._dispatch(Event.LEVEL_START, {"level": self.level, "at_level_start": True})
        choice, trace = self._run_until_commit(available_actions)
        return self._finalize_choice(choice, trace=trace, token_stats_before=_token_stats_before)

    def _pending_commit_continues(self, avail) -> bool:
        """True when the queued sequence will emit its next action on this frame."""
        pending = getattr(self, "_pending_commit", None)
        if not pending or not self._has_pending_commit_actions():
            return False
        return pending["actions"][pending["next_index"]]["action"] in set(avail)

    def _trigger_check_defers(self, commit: dict | None) -> bool:
        """Whether a failed model check leaves this sequence running and the builder for later.

        Only the `world_model` guard asks the model about every step, so only there does a
        failed check end the sequence. A sequence committed under `none` or `sparse` never
        relied on the model: it runs to its own end or stop.
        TYCHO_TRIGGER_INTERRUPT_UNGUARDED restores the earlier stop under every guard.
        """
        if getattr(self, "trigger_interrupt_unguarded", False) or not commit:
            return False
        return commit.get("guard") != "world_model"

    def _trigger_model_check(self, avail) -> bool:
        """Trigger policy: check the model after an executed action. True = run the builder now.

        A failure found while a sequence without a world-model guard still has actions queued is
        recorded on that sequence (`trigger_check`) instead: the sequence continues, no further
        check is run for it (one sandbox process saved per action; a transition the model gets
        wrong stays wrong until the model is edited), and the builder runs once when the sequence
        has ended, on the evidence as of then. A level completion or GAME_OVER inside the
        sequence discards the sequence, and the level-start or reset rule fires the builder
        instead.
        """
        pending = getattr(self, "_pending_commit", None)
        defers = self._trigger_check_defers(pending)
        continues = self._pending_commit_continues(avail)
        recorded = (pending or {}).get("trigger_check")
        if recorded and defers and continues:
            self._turn_wm_probe = self.dispatcher.note_probe_not_run()
            return False
        fire = False
        if self.calls < self.max_calls:
            fire = self.dispatcher.should_fire(self.level, self.exec)
            # Countable per-turn record of the probe, including the no-verdict statuses that
            # deliberately do not fire the builder.
            self._turn_wm_probe = self.dispatcher.last_signal
        if fire and defers and continues:
            pending["trigger_check"] = {
                "failed_after_action": len(pending.get("observations") or []),
                **self.dispatcher.failure_record(),
            }
            self._turn_wm_probe = {
                **self.dispatcher.last_signal, "builder": "deferred_to_sequence_end"}
            return False
        if not fire and recorded and not continues and self.calls < self.max_calls:
            # The sequence has ended and this turn's probe gave no failing verdict (a timeout,
            # say). The failure recorded while the sequence ran still gets its one builder run.
            self.dispatcher.restore_failure(recorded)
            self._turn_wm_probe = {
                **(self._turn_wm_probe or {}), "builder": "run_for_recorded_failure"}
            fire = True
        if fire and not defers:
            self._stop_pending_commit("trigger_world_model_mismatch")
        return fire

    def _finalize_choice(self, choice: ActionChoice, *, trace: list,
                         token_stats_before: dict) -> ActionChoice:
        """Attach one primitive's trace metadata and advance environment-action counters."""

        self._last_tool_trace = trace
        token_delta = {
            k: int(self.token_stats.get(k, 0)) - int(token_stats_before.get(k, 0))
            for k in self.token_stats
        }
        environment_action = {"action": choice.action.name}
        if choice.action == GameAction.ACTION6:
            environment_action.update(
                row=getattr(choice, "y", None), col=getattr(choice, "x", None)
            )
        choice.reasoning = {**(choice.reasoning or {}),
                            "t": self.t, "calls": self.calls,
                            "level": self.level, "turn_in_level": self.turn_in_level,
                            "token_stats": dict(self.token_stats),
                            "token_delta": token_delta,
                            "environment_action": environment_action,
                            "tool_trace": trace,
                            "workspace": self.ws.snapshot(self.level, self.turn_in_level)}
        if self._completed_commit_result is not None:
            choice.reasoning["previous_commit_result"] = self._completed_commit_result
            self._completed_commit_result = None
        if self._log_io:
            from tycho.serving.llm_client import take_recording
            choice.reasoning["llm_calls"] = take_recording()
        self._last_action = choice.action.name
        self._last_committed_control = choice.action.name
        # (Trigger-mode builder now fires at the START of the turn — see above — so the actor's
        # _run_until_commit already reasoned on the corrected model. Nothing to fire here.)
        # Record this turn's builder activity: which agent ran, why it ran, and its report.
        if self._turn_builder_runs:
            choice.reasoning["builder_runs"] = self._turn_builder_runs
        if getattr(self, "_turn_wm_probe", None):
            choice.reasoning["wm_probe"] = dict(self._turn_wm_probe)
        if self._turn_animation_summaries:
            choice.reasoning["animation_summaries"] = self._turn_animation_summaries
        if trace and os.environ.get("TYCHO_GAME_STATUS_DIR"):
            try:
                from tycho.harness.run_status import process_status_store

                store = process_status_store()
                if store is not None:
                    reasoning = choice.reasoning or {}
                    store.note_decision(
                        decision_index=self.t,
                        level=self.level,
                        turn_in_level=self.turn_in_level,
                        **_decision_status_summary(trace),
                        commit_id=str(reasoning.get("commit_id") or ""),
                        commit_length=int(reasoning.get("commit_length", 1) or 1),
                        commit_guard=str(reasoning.get("commit_guard") or ""),
                        defaulted=str(reasoning.get("src") or "").startswith("default"),
                        token_delta=token_delta,
                    )
            except Exception:
                # Live telemetry is best-effort and must never change a scored action.
                pass
        # track in (row, col) for the next turn's metadata (engine x/y → row/col)
        r = (choice.reasoning or {}).get("row")
        c = (choice.reasoning or {}).get("col")
        self._last_row = r if r is not None else getattr(choice, "y", None)
        self._last_col = c if c is not None else getattr(choice, "x", None)
        self.t += 1
        self.turn_in_level += 1
        return choice

    # ------------------------------------------------------------------------------------------
    # Event-driven agent graph. The actor's lifecycle emits EVENTS; auxiliary agents (the level
    # consolidator; the trigger-mode builder) are AgentSpecs that fire on them, so both run through
    # ONE dispatch path. Single, orchestrator and no-world-model carry only the scribe spec, whose
    # run is _summarize_level, fired on LEVEL_COMPLETE.
    def _build_agent_graph(self) -> None:
        """Construct the auxiliary-agent graph. The ACTOR is implicit (it IS this object's
        choose_action); these are the agents triggered by its lifecycle events. When a DECLARATIVE
        graph was supplied (config file orchestration.agents), build from it; otherwise use the
        MODES preset (byte-identical to before)."""
        if self._agent_graph_decls is not None:
            self.agents = self._build_agent_graph_from_decls(self._agent_graph_decls)
            return
        specs: list[AgentSpec] = [
            AgentSpec(
                id="scribe",
                trigger=on_events(Event.LEVEL_COMPLETE),
                kind=AgentKind.LLM,
                sees_full_history=True,
                run=lambda ctx: self._summarize_level(),
            )
        ]
        if self.dispatcher is not None:
            # trigger mode: the builder fires on (a) a committed action whose outcome the model
            # mispredicts (the inaccuracy gate), OR (b) a new level's first frame (LEVEL_START) — a
            # new level may need a model update its prior-level version can't anticipate, and the
            # mispredict gate can't see that until an action lands. ctx carries the level.
            specs.append(AgentSpec(
                id="builder",
                trigger=lambda ev, ctx: (ev is Event.ACTION_SUBMITTED and ctx.get("wm_inaccuracy_fire", False))
                                        or ev is Event.LEVEL_START
                                        or ev is Event.GAME_OVER_RESET,
                kind=AgentKind.LLM, sees_full_history=False,
                run=lambda ctx: self._run_trigger_builder(
                    ctx["level"],
                    at_level_start=ctx.get("at_level_start", False),
                    game_over_reset=ctx.get("game_over_reset", False),
                )))
        self.agents = specs

    def _build_agent_graph_from_decls(self, decls) -> list:
        """Map validated AgentDecls (config file orchestration.agents) to live AgentSpecs. The actor
        decl is implicit (its run IS choose_action), so it's skipped here; builder/scribe decls get
        the SAME run() the presets use — the config controls WHICH agents run and on WHAT trigger,
        not new code paths. Unknown event/type already raised in resolve_agent_graph()."""
        _EV = {"game_start": Event.GAME_START, "level_start": Event.LEVEL_START,
               "level_complete": Event.LEVEL_COMPLETE, "game_complete": Event.GAME_COMPLETE,
               "wm_updated": Event.WM_UPDATED, "action_submitted": Event.ACTION_SUBMITTED,
               "game_over_reset": Event.GAME_OVER_RESET, "agent_done": Event.AGENT_DONE}
        specs: list[AgentSpec] = []
        for d in decls:
            if d.type == "actor":
                continue  # the actor is this object's choose_action loop, not a dispatched agent
            ev = _EV[d.on]
            if d.on == "agent_done":
                trig = on_agent_done(d.after_agent)
            elif d.when == "wm_mispredicts":
                # the dispatcher evaluates the cheap inaccuracy gate once per turn and passes the
                # decision via ctx['wm_inaccuracy_fire'] (same as the preset trigger builder).
                trig = (lambda _ev: lambda ev, ctx: ev is _ev and ctx.get("wm_inaccuracy_fire", False))(ev)
            else:
                trig = on_events(ev)
            if d.type == "builder":
                # A builder ALSO fires on LEVEL_START and GAME_OVER_RESET in addition to its declared
                # trigger — same rationale as the preset path.
                base_trig = trig
                trig = (lambda _bt: lambda ev, ctx: _bt(ev, ctx)
                        or ev is Event.LEVEL_START
                        or ev is Event.GAME_OVER_RESET)(base_trig)
                run = (lambda ctx: self._run_trigger_builder(
                    ctx["level"],
                    at_level_start=ctx.get("at_level_start", False),
                    game_over_reset=ctx.get("game_over_reset", False),
                ))
            else:  # scribe
                run = (lambda ctx: self._summarize_level())
            specs.append(AgentSpec(id=d.id, trigger=trig, kind=AgentKind.LLM,
                                   sees_full_history=d.sees_full_history, run=run))
        return specs

    def _dispatch(self, event: Event, ctx: dict | None = None) -> None:
        """Run every agent whose trigger fires for `event`. Sync (each agent completes before the
        next); single/orchestrator only ever match the scribe/boundary consolidator on LEVEL_COMPLETE."""
        ctx = ctx or {}
        for spec in self.agents:
            if spec.run is not None and spec.trigger(event, ctx):
                spec.run(ctx)

    def _consolidate_completed_level(self) -> None:
        """Persist completed-level mechanics before the intentional transcript reset."""
        self._dispatch(Event.LEVEL_COMPLETE)

    def _run_trigger_builder(self, level: int, at_level_start: bool = False,
                             game_over_reset: bool = False) -> None:
        """trigger-mode builder agent: fire the builder SYNC, account it, inject its advisory report
        as a user message (not a system note, which some transports fold into the global system
        prompt and thereby lose its per-turn placement) so the actor's next
        turn acts on the refreshed model. The gate (inaccuracy mispredict OR level-start) already
        passed in _dispatch's ctx. at_level_start=True → the new-level kickoff (check the new init
        frame against the model) rather than a mid-level divergence."""
        if game_over_reset:
            reason = self.dispatcher.game_over_reset_reason(level)
        elif at_level_start:
            reason = self.dispatcher.level_start_reason(level)
        else:
            reason = self.dispatcher.trigger_reason(level)
        report = self._invoke_builder(reason, reserve_calls=1)
        self.dispatcher.note_fired(level)
        self.history.append({"role": "user", "content":
            "[auto world-model builder fired — advisory, you decide the action]\n" + report})

    def _summarize_level(self):
        """Run advisory level consolidation without allowing it to end scored play."""
        try:
            self._summarize_level_impl()
        except Exception as exc:  # noqa: BLE001 - every consolidation operation is advisory
            try:
                self._write_level_insight_fallback(
                    self.level,
                    f"{type(exc).__name__} during level consolidation",
                )
            except Exception:  # noqa: BLE001 - even fallback I/O must remain fail-open
                pass

    def _summarize_level_impl(self):
        """On level completion, consolidate terminal evidence before the level transcript is reset.

        The completed level's observed terminal lives in level_<L>/terminal.* (written by the outer
        harness before choose_action re-enters here). In single mode the actor may update
        world_model.py; in builder-owned modes it writes model-relevant terminal insight to
        notes/world_model.md for the builder and leaves world_model.py alone."""
        if self.calls >= self.max_calls:
            self._write_level_insight_fallback(
                self.level, "LLM-call budget exhausted before consolidation"
            )
            return
        self.history.append({
            "role": "user",
            "content": render_prompt(
                "scribe.user",
                level=self.level,
                actor_writes_wm=self._mode_spec.actor_writes_wm,
                wm_variant=self._mode_spec.wm_variant,
                # The prompt states the limit the loop below enforces.
                max_rounds=self.level_summary_max_rounds,
            ),
        })

        # Let the actor make a couple of workspace edits, then continue. The number of
        # replies is TYCHO_LEVEL_SUMMARY_MAX_ROUNDS and is stated in the prompt.
        for _ in range(self.level_summary_max_rounds):
            if self.calls >= self.max_calls:
                break
            try:
                reply = self._chat("level_summary")
            except Exception as exc:  # noqa: BLE001 - consolidation is advisory
                self._write_level_insight_fallback(
                    self.level,
                    f"{type(exc).__name__} during level consolidation",
                )
                return
            self.calls += 1
            self._note_llm_reply(reply)
            calls = reply.get("tool_calls") or []
            self.history.append({
                "role": "assistant",
                "content": reply.get("text", "") if calls else _assistant_history_text(reply),
                "tool_calls": calls or None,
                "raw_reasoning": reply.get("raw_reasoning"),
                "reasoning_items": reply.get("reasoning_items"),
            })
            if not calls:
                break
            results = []
            for c in calls:
                if canonical(c["name"]) == "commit_actions":
                    out = "(skip — environment actions are unavailable during level consolidation)"
                elif canonical(c["name"]) == "invoke_builder":
                    # The consolidation call keeps the actor's tool list (the tools lead the
                    # cached prompt prefix), so the builder handoff is still listed. It never
                    # ran here; say that instead of "unknown tool".
                    out = ("(invoke_builder is unavailable during level consolidation; the "
                           "builder was not run. Write model-relevant insight to "
                           "notes/world_model.md and invoke the builder on the next level.)")
                elif self._is_builder_owned_world_model_edit(c):
                    out = self._world_model_edit_block_message(summary=True)
                else:
                    out = self.exec.execute(c["name"], c["input"])
                results.append({"id": c["id"], "name": c["name"], "output": out})
            self.history.append({"role": "tool", "results": results})
        self._write_level_insight_fallback(self.level, "summary pass did not create the requested note")

    def _level_boundary_metadata(self, level: int) -> tuple[str, str]:
        """Return compact exact metadata without embedding the terminal grid."""

        def compact_json(path: str, keys: tuple[str, ...]) -> str:
            raw = self.ws.read_file(path, max_bytes=512_000)
            if raw.startswith("(no such file"):
                return json.dumps({"source": path, "status": "missing"}, sort_keys=True)
            try:
                value = json.loads(raw)
            except (TypeError, ValueError):
                return json.dumps({"source": path, "status": "invalid_json"}, sort_keys=True)
            if not isinstance(value, dict):
                return json.dumps({"source": path, "status": "unexpected_shape"}, sort_keys=True)
            compact = {key: value[key] for key in keys if key in value}
            compact["source"] = path
            return json.dumps(compact, sort_keys=True, separators=(",", ":"))

        return (
            compact_json(
                f"level_{level}/solved.json",
                ("action", "row", "col"),
            ),
            compact_json(
                f"level_{level}/terminal.json",
                ("level", "pre_turn", "outcome", "action", "row", "col"),
            ),
        )

    def _write_deterministic_level_insight(self, level: int, *, reason: str = "") -> None:
        """Carry exact level evidence forward without another model call.

        Used when the model-written summary did not produce the level note. Existing
        agent-authored notes (the level note, actor beliefs, a playbook file if the agent keeps
        one) are retained verbatim alongside the exact solved/terminal records.
        """
        if getattr(self, "ws", None) is None:
            return
        marker = "<!-- tycho deterministic level carry-forward -->"
        path = f"notes/level_{level}_insights.md"
        existing = self.ws.read_file(path, max_bytes=12000)
        if marker in existing:
            return
        if existing.startswith("(no such file"):
            existing = ""
        playbook = self.ws.read_file("notes/playbook.md", max_bytes=12000)
        if playbook.startswith("(no such file"):
            playbook = ""
        actor_beliefs = self.ws.read_file("notes/actor_beliefs.md", max_bytes=12000)
        if actor_beliefs.startswith("(no such file"):
            actor_beliefs = ""
        solved, terminal = self._level_boundary_metadata(level)
        sections = [
            marker,
            f"# Level {level} Insights",
            "",
            "Deterministic carry-forward created at level completion. The prior conversation was "
            "cleared; treat the retained actor notes, exact records, and persistent workspace "
            "files below as evidence.",
        ]
        if reason:
            sections.extend([
                "",
                f"Harness note: {reason}. This explains why deterministic carry-forward was used; "
                "it is not a game hypothesis.",
            ])
        if existing.strip():
            sections.extend(["", "## Existing agent note", "", existing.strip()])
        if actor_beliefs.strip():
            sections.extend([
                "",
                "## Actor beliefs at the boundary",
                "",
                actor_beliefs.strip(),
            ])
        if playbook.strip():
            sections.extend([
                "",
                "## Verified / assumed / plan playbook at the boundary",
                "",
                playbook.strip(),
            ])
        sections.extend([
            "",
            "## Exact solved metadata",
            "",
            solved.strip(),
            "",
            "## Exact terminal metadata",
            "",
            terminal.strip(),
            "",
            "## Persistent reusable state",
            "",
            "- `notes/actor_beliefs.md` remains the actor's current durable hypothesis state when present.",
            "- `notes/playbook.md` remains the current compact predictive playbook when present.",
            "- `notes/world_model.md` and `world_model.py` remain available when present.",
            "- `notes/animation_evidence.md` and saved animation event directories remain available when present.",
            f"- Raw completed-level evidence remains under `level_{level}/`.",
            "",
        ])
        self.ws.write_file(path, "\n".join(sections))

    def _write_level_insight_fallback(self, level: int, reason: str) -> None:
        """Ensure level-boundary carry-forward exists if the LLM summary failed to write it."""
        if getattr(self, "ws", None) is None:
            return
        path = f"notes/level_{level}_insights.md"
        existing = self.ws.read_file(path, max_bytes=200)
        if not existing.startswith("(no such file"):
            return
        self._write_deterministic_level_insight(
            level,
            reason=(
                f"LLM consolidation did not produce the requested note ({reason})"
            ),
        )

    def _chat(self, call_type, max_tokens=None):
        """chat_tools wrapper implementing bounded Responses-API state for proprietary GPT.

        With a LIVE chain (a prior response id from THIS level), send only the NEW history items
        (history[_chain_sent_upto:]) + previous_response_id — the server holds the rest plus the
        model's full reasoning chain. With NO live chain (level start, or after a break/reset), send
        the FULL client history (store=true so the NEXT call can chain it). Either way we capture the
        new response ID and advance the watermark past the assistant response already held by the
        server. Level boundaries and proactive long-context resets break the chain, after which it is
        re-established from the bounded client history; ordinary client eviction cannot alter server
        state.
        No-op for backends without response-ID continuity."""
        if not self._reasoning_continuity:
            return chat_tools(self.history, getattr(self, "_active_tools_spec", self._tools_spec),
                              self.cfg, system=self._sys,
                              max_tokens=max_tokens or self.max_tokens, effort=self.effort,
                              call_type=call_type, cache_anchor_index=self._cache_anchor_index(),
                              tool_choice=getattr(self, "_active_tool_choice", None))
        live = self._prev_response_id is not None
        reply = chat_tools(self.history, getattr(self, "_active_tools_spec", self._tools_spec),
                           self.cfg, system=self._sys,
                           max_tokens=max_tokens or self.max_tokens, effort=self.effort, call_type=call_type,
                           prev_response_id=self._prev_response_id if live else None,
                           since=self._chain_sent_upto if live else 0,
                           cache_anchor_index=self._cache_anchor_index(),
                           tool_choice=getattr(self, "_active_tool_choice", None))
        rid = reply.get("response_id")
        if rid:
            self._prev_response_id = rid
            # The server stores BOTH the request and this assistant response. The caller appends one
            # assistant history item immediately after _chat returns, so skip it on the next delta;
            # otherwise the function call is duplicated alongside previous_response_id.
            self._chain_sent_upto = len(self.history) + 1
        else:
            # no id back (e.g. transient) → drop the chain; next call full-resends from history
            self._prev_response_id = None
            self._chain_sent_upto = 0
        return reply

    def _reset_history_for_new_level(self):
        """Clear the client conversation at a level boundary so EACH LEVEL IS FACED FRESH. ARC-AGI-3
        has one underlying transition function revealed progressively; what carries forward is the
        agent's DURABLE state on disk — notes/ (the boundary step just wrote notes/level_<L>_insights.md),
        world_model.py, actor_beliefs.md / world_model.md — NOT the prior level's turn-by-turn transcript, which has little
        value and is the thing that grows the prompt past the model window on long games. The
        fresh-level frame message (turn_in_level==0) re-primes the agent and points it
        to notes/, and the agent re-reads world_model.py via its tools — the validated warm-restart
        seed pattern. _sys is sent separately (chat_tools(system=...)), so the system prompt is
        untouched; _truncate_old_grids recomputes from self.history so an empty history is consistent;
        resume is consistent because snapshot_state captures whatever self.history is at snapshot time.
        Called AFTER boundary consolidation (which reads the full just-completed-level history and
        terminal event to write its notes)."""
        self.history = []

    def reset_reasoning_chain(self):
        """Drop the server-side reasoning chain so the next call re-establishes it from the
        (bounded, client-evicted) history. Called at each LEVEL boundary to keep SERVER context from
        growing unboundedly (the server-side analogue of _truncate_old_* — which can't reach it)."""
        self._prev_response_id = None
        self._chain_sent_upto = 0
        self._reasoning_chain_rollover_pending = False

    def _rollover_reasoning_chain(self, reason: str, trace: list[dict]) -> None:
        """Drop only opaque server state, preserving the complete visible client transcript.

        The next call full-sends the already bounded client history and starts a fresh chain. If that
        full prompt is still above the soft limit, the following pre-call check escalates to the
        destructive emergency rescue instead of rolling over repeatedly.
        """
        self.reset_reasoning_chain()
        self._reasoning_chain_rollover_pending = True
        self._last_prompt_tokens = 0
        self.token_stats["reasoning_chain_rollovers"] = int(
            self.token_stats.get("reasoning_chain_rollovers") or 0
        ) + 1
        trace.append({"text": "opaque reasoning chain rolled over", "reason": reason[:500],
                      "visible_history_preserved": True})

    def _cache_anchor_index(self, history: list[dict] | None = None) -> int:
        """Last provider-message index safe for a rolling cache breakpoint.

        "Safe" means every message up to this point is expected to remain byte-identical under
        Tycho's future retention policy. Messages that still carry images, plugin parts, raw
        reasoning, or elidable heavy text/tool payloads are intentionally outside the cached prefix:
        those payloads may be stripped later, and a cache breakpoint beyond them would pay cache-write
        cost for a prefix that Tycho itself is likely to mutate.

        Return -1 to disable the rolling conversation cache breakpoint for this call. `chat_tools` treats
        None as "use provider fallback", so the agent passes an explicit negative anchor when its
        own retention policy says no stable message exists.
        """

        hist = self.history if history is None else history
        if not getattr(getattr(self, "_ctx_cfg", None), "prompt_caching", True):
            return -1
        if getattr(self, "context_mode", "tail_evict") != "tail_evict":
            return -1
        every = int(getattr(getattr(self, "_ctx_cfg", None), "cache_rolling_every", 1) or 0)
        if every <= 0 or len(hist) < 2:
            return -1

        stable_upto = len(hist) - 2  # keep the newest request delta outside the rolling breakpoint
        first_mutable = self._first_cache_mutable_message_index(hist)
        if first_mutable is not None:
            stable_upto = min(stable_upto, first_mutable - 1)
        if stable_upto < 0:
            return -1
        if every == 1:
            return stable_upto
        return max(0, (stable_upto // every) * every)

    def _first_cache_mutable_message_index(self, history: list[dict]) -> int | None:
        for i, msg in enumerate(history):
            if _has_image(msg) or _has_plugin_part(msg) or _has_reasoning(msg):
                return i
            if getattr(self, "cache_text_keep", 0) > 0 and _is_elidable_text_block(msg):
                return i
        return None

    def _reset_animation_summary_level_state(self) -> None:
        self._animation_summary_cache = {}
        self._animation_summary_count_this_level = 0
        self._animation_summary_last_signature = None

    def _animation_summary_parts(self, frames, *, action: str | None, terminal: str,
                                 row: int | None = None,
                                 col: int | None = None,
                                 event_level: int | None = None,
                                 event_turn: int | None = None,
                                 event_root: str | None = None,
                                 level_just_completed: bool = False,
                                 force: bool = False,
                                 summarize: bool = True) -> list[dict]:
        """Persist numeric animation evidence and optionally attach a short text summary.

        The contact sheet is sent only to a transient summarizer call over a copied actor history.
        The actor history receives only text, so normal image retention/caps are not affected.
        """

        if level_just_completed and terminal != "game_over":
            return []
        if frames is None or len(frames) <= 1:
            return []
        if not action:
            return []

        try:
            decision = analyze_frame_sequence(frames, self._animation_evidence_config)
            numeric_summary = numeric_animation_summary(frames)
        except Exception as e:  # noqa: BLE001
            self._turn_animation_summaries.append({
                "terminal": terminal, "action": action, "error": f"{type(e).__name__}: {e}",
            })
            return []

        action_label = self._action_label(action, row=row, col=col)
        coarse_sig = animation_signature(decision, action=action_label, terminal=terminal)
        frame_hash = self._animation_selected_frame_hash(frames, decision.selected_original_indices)
        sig = tuple(sorted([*coarse_sig, ("selected_frame_hash", frame_hash)]))
        cached = self._animation_summary_cache.get(sig)
        reused = cached is not None
        summary = cached or ""
        skipped = ""
        skipped_by_filter = False
        # Off by default: the classifier still selects what gets a model-written summary, but its
        # labels and numeric statements stay out of everything the model reads.
        numeric_text = animation_numeric_text_enabled()
        summary_available = (
            self.animation_summary_enabled
            and self.cache_image_cap > 0
            and (terminal != "game_over" or self.animation_summary_include_game_over)
        )
        should_summarize = summarize and (decision.surface or force) and summary_available
        if not should_summarize:
            if not summarize:
                skipped = "visual summary deferred while committed sequence continues; frames saved"
            elif not decision.surface and not force:
                skipped = f"deterministic filter classified this as {decision.category}"
                skipped_by_filter = True
            elif not self.animation_summary_enabled:
                skipped = "visual summary disabled or unavailable; frames saved"
            elif self.cache_image_cap <= 0:
                skipped = "image cap leaves no transient summarizer image slot; frames saved"
            elif terminal == "game_over" and not self.animation_summary_include_game_over:
                skipped = "GAME_OVER visual summary disabled; frames saved"
            else:
                skipped = "visual summary not run; frames saved"
        elif not summary:
            if self._animation_summary_count_this_level >= self.animation_summary_max_per_level:
                skipped = "per-level animation-summary cap reached"
            elif self.calls >= self.max_calls - 1:
                skipped = "LLM-call budget reserved for actor"
            else:
                summary = self._summarize_animation_with_llm(
                    frames, decision, action=action_label, terminal=terminal
                )
                if summary:
                    self._animation_summary_cache[sig] = summary
                    self._animation_summary_count_this_level += 1
        if should_summarize and not summary and not skipped:
            skipped = (
                getattr(self, "_animation_summary_unavailable", "")
                or "summary call returned no text"
            )
        self._animation_summary_unavailable = ""
        event = self._record_animation_evidence(
            frames,
            decision,
            action_label=action_label,
            terminal=terminal,
            row=row,
            col=col,
            event_level=event_level,
            event_turn=event_turn,
            summary=summary,
            reused=reused,
            skipped=skipped if numeric_text or not skipped_by_filter else "",
            signature=sig if numeric_text else None,
            frame_hash=frame_hash,
            numeric_summary=numeric_summary,
            storage_root=event_root,
            record_verdicts=numeric_text,
        )
        event_dir = (
            event.get("workspace_directory", event.get("directory", "")) if event else ""
        )
        trace = {
            "terminal": terminal,
            "action": action_label,
            "row": row,
            "col": col,
            "category": decision.category,
            "reused": reused,
            "skipped": skipped,
            "count_this_level": self._animation_summary_count_this_level,
            "cap_per_level": self.animation_summary_max_per_level,
            "selected_frames": decision.selected_original_indices,
            "surface": decision.surface,
            "coarse_signature": coarse_sig,
            "signature": sig,
            "selected_frame_hash": frame_hash,
            "workspace_dir": event_dir or None,
            # Kept in the trace whether or not the model is shown them.
            "reasons": list(decision.reasons),
            "numeric_summary": numeric_summary,
            "numeric_text_shown": numeric_text,
        }

        self._turn_animation_summaries.append({**trace, **({"summary": summary} if summary else {})})
        if event:
            self._append_animation_evidence_note(
                action_label=action_label,
                terminal=terminal,
                category=decision.category,
                original_frame_count=decision.original_frame_count,
                selected_frames=decision.selected_original_indices,
                reused=reused,
                skipped=skipped if numeric_text or not skipped_by_filter else "",
                summary=summary,
                event_dir=event_dir,
                numeric_text=numeric_text,
                event_level=self.level if event_level is None else event_level,
                event_turn=self.turn_in_level if event_turn is None else event_turn,
            )
        self._animation_summary_last_signature = sig
        return [{"text": self._animation_evidence_actor_text(
            action_label=action_label,
            terminal=terminal,
            decision=decision,
            reused=reused,
            skipped=skipped if numeric_text or not skipped_by_filter else "",
            summary=summary,
            event_dir=event_dir,
            numeric_summary=numeric_summary,
            numeric_text=numeric_text,
        )}]

    @staticmethod
    def _animation_selected_frame_hash(frames, selected_indices: list[int]) -> str:
        h = hashlib.sha256()
        try:
            import numpy as _np
            for idx in selected_indices:
                if idx < 0 or idx >= len(frames):
                    continue
                arr = _np.asarray(frames[idx], dtype=_np.int16)
                h.update(str(idx).encode("ascii"))
                h.update(str(tuple(arr.shape)).encode("ascii"))
                h.update(arr.tobytes())
            return h.hexdigest()[:20]
        except Exception:  # noqa: BLE001
            return "unavailable"

    def _record_animation_evidence(self, frames, decision, *, action_label: str, terminal: str,
                                   row: int | None, col: int | None,
                                   event_level: int | None, event_turn: int | None,
                                   summary: str, reused: bool, skipped: str,
                                   signature, frame_hash: str,
                                   numeric_summary: dict,
                                   storage_root: str | None = None,
                                   record_verdicts: bool = True) -> dict:
        """Save the frames. `record_verdicts` False keeps the classifier's decision and the
        numeric summary out of the saved event, which the model can read."""
        if not getattr(self, "ws", None):
            return {}
        try:
            return self.ws.record_animation_event(
                level=self.level if event_level is None else event_level,
                turn_in_level=self.turn_in_level if event_turn is None else event_turn,
                action=action_label,
                row=row,
                col=col,
                terminal=terminal,
                frames=frames,
                selected_indices=decision.selected_original_indices,
                decision=decision.to_json() if record_verdicts else None,
                numeric_summary=numeric_summary if record_verdicts else None,
                summary=summary,
                reused=reused,
                skipped=skipped,
                signature=signature,
                frame_hash=frame_hash,
                keep_per_level=self.animation_evidence_keep_per_level,
                storage_root=storage_root,
            ) or {}
        except Exception:  # noqa: BLE001 - animation evidence is auxiliary
            return {}

    def _animation_evidence_actor_text(self, *, action_label: str, terminal: str, decision,
                                       reused: bool, skipped: str, summary: str,
                                       event_dir: str, numeric_summary: dict,
                                       numeric_text: bool = True) -> str:
        label = "GAME_OVER animation evidence" if terminal == "game_over" else "animation evidence"
        if not numeric_text:
            return self._animation_plain_actor_text(
                label=label, action_label=action_label, decision=decision, reused=reused,
                skipped=skipped, summary=summary, event_dir=event_dir)
        if summary:
            status = "exact cached summary reused for the same selected keyframes" if reused else "new transient summary produced"
        else:
            status = f"no new visual summary ({skipped or 'not summarized'})"
        files = (
            f" Animation frames are saved under {event_dir}; inspect them with "
            "`wmlib.animation_index()` plus `wmlib.animation_grids(...)`, or read the frame_*.txt/png files."
            if event_dir else ""
        )
        if summary:
            text = (
                f"[{label}] Action {action_label} returned {decision.original_frame_count} animation frames; "
                f"selected frames {decision.selected_original_indices} ({decision.category}: "
                f"{'; '.join(decision.reasons)}). {status}.{files}"
            )
            text += (
                "\nHeuristic visual caption generated by a separate LLM from the selected keyframes, "
                "not from every saved frame and not from the game engine. It can miss or mislabel "
                "hazards, goals, deaths, and small object interactions; treat saved frames, "
                "wmlib.animation_index()/animation_grids(), grid/diff, and API state as the evidence:\n"
                f"{summary.strip()[:1400]}\n"
            )
        else:
            text = (
                f"[animation frames] Action {action_label} returned {decision.original_frame_count} frames; "
                f"selected frames {decision.selected_original_indices}. {status}.{files}\n"
            )
        # Automatically surface exact numeric detail only when the playable endpoint hides a
        # real transient or the existing classifier already judged the sequence eventful. Simple
        # local motion stays on-demand in animation_index(), avoiding blanket animation chatter.
        show_numeric_summary = bool(
            decision.surface
            or (
                numeric_summary.get("returned_to_start")
                and int(numeric_summary.get("transient_union_cells", 0) or 0) > 0
            )
        )
        if show_numeric_summary:
            text += (
                "Exact CPU animation summary: "
                f"{numeric_animation_summary_text(numeric_summary)}.\n"
            )
        return text

    @staticmethod
    def _animation_plain_actor_text(*, label: str, action_label: str, decision, reused: bool,
                                    skipped: str, summary: str, event_dir: str) -> str:
        """Animation notice without harness verdicts: what happened and where to look.

        No category label, no classifier reasons and no numeric statements. A model-written
        caption, when one exists, is still attached with the frames it was written from.
        """
        files = (
            f" The frames are saved under {event_dir}; load them with "
            "`wmlib.animation_index()` plus `wmlib.animation_grids(...)`, or read the frame_*.txt/png files."
            if event_dir else ""
        )
        count = decision.original_frame_count
        if not summary:
            reason = f" No model-written caption ({skipped})." if skipped else ""
            return f"[animation frames] Action {action_label} returned {count} frames.{reason}{files}\n"
        status = (
            "The caption below was written earlier for the same frames and is reused"
            if reused else "A caption of these frames was written for this turn"
        )
        return (
            f"[{label}] Action {action_label} returned {count} animation frames. {status}; it "
            f"covers frames {decision.selected_original_indices}.{files}"
            "\nHeuristic visual caption generated by a separate LLM from the selected keyframes, "
            "not from every saved frame and not from the game engine. It can miss or mislabel "
            "hazards, goals, deaths, and small object interactions; treat saved frames, "
            "wmlib.animation_index()/animation_grids(), grid/diff, and API state as the evidence:\n"
            f"{summary.strip()[:1400]}\n"
        )

    @staticmethod
    def _action_label(action: str | None, *, row: int | None = None, col: int | None = None) -> str:
        if action == "ACTION6" and row is not None and col is not None:
            return f"ACTION6(row={row},col={col})"
        return action or "?"

    def _append_animation_evidence_note(self, *, action_label: str, terminal: str,
                                        category: str, original_frame_count: int,
                                        selected_frames: list[int],
                                        reused: bool, skipped: str, summary: str,
                                        event_dir: str, event_level: int, event_turn: int,
                                        numeric_text: bool = True) -> None:
        """Persist transient animation captions so builder modes can inspect them later."""
        try:
            path = "notes/animation_evidence.md"
            existing = self.ws.read_file(path, max_bytes=1_000_000)
            if existing.startswith("(no such file:"):
                existing = "# Animation Evidence\n"
            selected = ",".join(str(i) for i in selected_frames)
            reuse = " exact-cache-reused" if reused else ""
            status = (
                f"heuristic selected-keyframe caption, not hard evidence: {summary.strip()[:700]}"
                if summary else f"no summary: {skipped or 'not summarized'}"
            )
            files = f"; frames: {event_dir}" if event_dir else ""
            entry = (
                f"\n- level {event_level}, turn {event_turn}, {terminal}, "
                f"{action_label}, {category}, {original_frame_count} frames, "
                f"summary-selected [{selected}]{reuse}{files}: "
                f"{status}\n"
            )
            if not numeric_text:
                # No category label; the keyframe list is given only as the caption's source.
                caption = (
                    f"heuristic caption of frames [{selected}]{reuse}, not hard evidence: "
                    f"{summary.strip()[:700]}"
                    if summary else "no caption" + (f" ({skipped})" if skipped else "")
                )
                entry = (
                    f"\n- level {event_level}, turn {event_turn}, {terminal}, "
                    f"{action_label}, {original_frame_count} frames{files}: {caption}\n"
                )
            self.ws.write_file(path, entry.lstrip() + "\n" + existing.lstrip())
        except Exception:  # noqa: BLE001 - animation notes are auxiliary evidence
            return

    def _animation_summary_instruction(self) -> str:
        """Summariser instruction that opens the appended user message of the contextual call.

        The contextual call keeps the actor's tool list and system prompt so its request prefix is
        the actor's own, which means the instruction cannot live in the system prompt there.
        """
        return (
            "[transient side task: animation summary] Pause the game for this one reply. "
            "Summarize the short ARC-AGI-3 grid animation attached below for the game-playing "
            "agent. "
            "Return 1-3 concise sentences. Focus on state-relevant dynamics: camera or viewport "
            "motion, newly revealed areas, object interactions, hazards, death/game-over effects, "
            "and whether the intermediate frames explain a jump between playable grids. "
            "Do not speculate beyond the frames and do not give strategic advice. "
            "Answer in plain text only: the tools listed for the game stay unavailable in this "
            "transient side task, so do not call any tool and do not choose an action."
        )

    def _animation_summary_system(self) -> str:
        """System prompt of the history-free fallback summary call (it shares no actor prefix)."""
        return (
            "You summarize short ARC-AGI-3 grid animations for a game-playing agent. "
            "Return 1-3 concise sentences. Focus on state-relevant dynamics: camera or viewport "
            "motion, newly revealed areas, object interactions, hazards, death/game-over effects, "
            "and whether the intermediate frames explain a jump between playable grids. "
            "Do not speculate beyond the frames and do not give strategic advice. "
            "Do not call tools or choose an action in this transient side task."
        )

    def _animation_summary_user_text(self, decision, *, action: str, terminal: str,
                                     media: str = "contact_sheet",
                                     selected_indices: list[int] | None = None) -> str:
        selected = decision.selected_original_indices if selected_indices is None else selected_indices
        if media == "images":
            visual_note = (
                "The attached rendered images are the selected keyframes in chronological order. "
                "Each image is preceded by its original frame index; this is a keyframe sequence "
                "from the returned animation, not necessarily every original frame when indices are skipped."
            )
        elif media == "video":
            visual_note = (
                "The attached video contains the selected rendered keyframes in chronological order. "
                "It is a keyframe sequence from the returned animation, not necessarily every original "
                "frame when indices are skipped."
            )
        else:
            visual_note = (
                "The contact sheet shows the selected frames in chronological order."
            )
        return (
            f"Summarize this transition animation for the next actor turn.\n"
            f"Action: {action}\n"
            f"Transition type: {terminal}\n"
            f"Selected original frame indices: {selected}\n"
            f"{visual_note} "
            "Use the existing conversation only as context for what the agent already knows."
        )

    def _animation_summary_history(self, user_text: str, media_parts: dict | list[dict],
                                   *, strip_history_media: bool = False) -> list[dict]:
        """Copy actor history unchanged and append one user message for the summary call.

        The call site sends this history with the actor's current tool list and system prompt, so
        tools + system + the copied messages are the actor's own request prefix and a provider or
        server prefix cache built by the actor's calls is read. `user_text` carries the summariser
        instruction; it and the keyframe media form the single appended message, which is the only
        part that is new. The real actor history is never modified. When `strip_history_media` is
        set and the image cap requires it, old media are stripped from the COPY, oldest message
        first; the copy then differs from the actor's history from the first stripped message on,
        and the cache misses beyond that point (see `_animation_summary_own_tail`).
        """

        if any(_has_plugin_part(msg) for msg in self.history):
            raise ValueError("contextual animation summary disabled when plugin parts are present")
        media_list = media_parts if isinstance(media_parts, list) else [media_parts]
        added_images = _content_media_payload_count(media_list)
        if added_images > self.cache_image_cap:
            raise ValueError(
                f"contextual animation summary media exceeds image cap "
                f"({added_images}>{self.cache_image_cap})")
        existing_images = _image_payload_count(self.history)
        if existing_images + added_images > self.cache_image_cap and not strip_history_media:
            raise ValueError(
                f"contextual animation summary would exceed image cap "
                f"({existing_images + added_images}>{self.cache_image_cap})")
        hist = copy.deepcopy(self.history)
        if strip_history_media:
            for msg in hist:
                if _image_payload_count(hist) + added_images <= self.cache_image_cap:
                    break
                _strip_image(msg)
        hist.append({"role": "user", "content": [{"text": user_text}, *media_list]})
        return hist

    def _animation_summary_own_tail(self, summary_history: list[dict]) -> int:
        """Trailing messages of a summary history that are not the actor's own prefix.

        Normally 1 (the appended instruction message). When history media were stripped from the
        copy it also counts every message from the first modified one on, so the cache breakpoint
        lands on the last message that is still byte-identical to the actor's history.
        """
        shared = 0
        for own, copied in zip(self.history, summary_history):
            if own != copied:
                break
            shared += 1
        return len(summary_history) - shared

    def _animation_summary_png(self, frames, selected_indices: list[int], *,
                               action: str, terminal: str, scale: int | None = None) -> bytes:
        title = f"{terminal} {action}"
        return contact_sheet_png_bytes(
            frames,
            selected_indices,
            scale=scale or self._animation_summary_scale,
            title=title,
        )

    def _animation_summary_video_indices(self, frames, selected_indices: list[int]) -> list[int]:
        # Qwen3.6's video preprocessor budget is 25,165,824 total pixels. At Tycho's normal
        # Qwen scale (64*32)^2, that permits exactly six frames; if a future config asks for
        # more, keep endpoints and evenly spaced interior keyframes rather than letting vLLM resize.
        max_video_pixels = 25_165_824
        try:
            shape = getattr(frames[0], "shape", None)
            if shape is not None:
                h, w = int(shape[0]), int(shape[1])
            else:
                h, w = len(frames[0]), len(frames[0][0])
        except Exception:  # noqa: BLE001
            h, w = 64, 64
        pixels_per_frame = max(1, h * w * self._animation_summary_video_scale * self._animation_summary_video_scale)
        max_frames = int(max(2, max_video_pixels // pixels_per_frame))
        return self._sample_animation_indices(selected_indices, max_frames)

    def _animation_summary_image_indices(self, selected_indices: list[int]) -> list[int]:
        # Some multimodal servers use a 4-image prompt cap. Multi-image animation
        # evidence spends that entire transient budget on keyframes, so keep endpoints and sample
        # interiors rather than silently falling back to a low-resolution contact sheet.
        return self._sample_animation_indices(selected_indices, max(1, self.cache_image_cap))

    @staticmethod
    def _sample_animation_indices(selected_indices: list[int], max_frames: int) -> list[int]:
        if not selected_indices:
            return []
        if len(selected_indices) <= max_frames:
            return list(selected_indices)
        if max_frames <= 1:
            return [selected_indices[-1]]
        if max_frames == 2:
            return [selected_indices[0], selected_indices[-1]]
        slots = max_frames - 1
        out = []
        for i in range(max_frames):
            pos = round(i * (len(selected_indices) - 1) / slots)
            idx = selected_indices[pos]
            if not out or out[-1] != idx:
                out.append(idx)
        return out

    def _animation_summary_image_parts(self, frames, selected_indices: list[int]) -> list[dict]:
        pngs = selected_frame_png_bytes(
            frames,
            selected_indices,
            scale=self._animation_summary_video_scale,
        )
        parts: list[dict] = []
        for idx, png in zip(selected_indices, pngs):
            parts.append({"text": f"Selected animation frame {idx}:"})
            parts.append({"image_png": png})
        return parts

    def _animation_summary_video_part(self, frames, selected_indices: list[int]) -> dict:
        meta = {
            "fps": 2,
            "do_sample_frames": False,
            "frames_indices": list(selected_indices),
            "total_num_frames": len(frames),
        }
        if self.animation_summary_video_format == "gif":
            return {
                "video_gif": selected_frame_gif_bytes(
                    frames,
                    selected_indices,
                    scale=self._animation_summary_video_scale,
                ),
                "video_metadata": meta,
            }
        return {
            "video_jpeg_frames": selected_frame_jpeg_bytes(
                frames,
                selected_indices,
                scale=self._animation_summary_video_scale,
            ),
            "video_metadata": {
                **meta,
            },
        }

    @staticmethod
    def _reduced_animation_indices(indices: list[int]) -> list[int]:
        if len(indices) <= 3:
            return list(indices)
        mid = indices[len(indices) // 2]
        return [indices[0], mid, indices[-1]]

    def _summarize_animation_with_llm(self, frames, decision, *, action: str, terminal: str) -> str:
        system = self._animation_summary_system()
        contextual_error = ""
        self._animation_summary_unavailable = ""

        def _try_contextual(media: str) -> str:
            selected_indices = decision.selected_original_indices
            if media == "video":
                selected_indices = self._animation_summary_video_indices(frames, selected_indices)
            elif media == "images":
                selected_indices = self._animation_summary_image_indices(selected_indices)
            user = (
                self._animation_summary_instruction()
                + "\n\n"
                + self._animation_summary_user_text(
                    decision,
                    action=action,
                    terminal=terminal,
                    media=media,
                    selected_indices=selected_indices,
                )
                + "\nReturn only the summary text. Do not call tools, do not emit JSON, and do not choose an action."
            )
            if media == "video":
                media_parts = self._animation_summary_video_part(frames, selected_indices)
                strip_history_media = False
            elif media == "images":
                media_parts = self._animation_summary_image_parts(frames, selected_indices)
                strip_history_media = True
            else:
                media_parts = {"image_png": self._animation_summary_png(
                    frames,
                    selected_indices,
                    action=action,
                    terminal=terminal,
                )}
                strip_history_media = False
            summary_history = self._animation_summary_history(
                user,
                media_parts,
                strip_history_media=strip_history_media,
            )
            # Same tool list and system prompt as the actor's conversation, and no tool_choice:
            # the request prefix is then the actor's own, and the only cache breakpoint goes on
            # the last message of that prefix (one_shot_tail), so the cached actor conversation
            # is read and the appended instruction + keyframes are ordinary input.
            reply = chat_tools(
                summary_history,
                getattr(self, "_active_tools_spec", self._tools_spec),
                self.cfg,
                system=self._sys,
                max_tokens=self.animation_summary_max_tokens,
                effort=self.effort,  # the same effort as the actor's own calls
                call_type="animation_summary",
                cache_anchor_index=self._cache_anchor_index(summary_history),
                one_shot_tail=self._animation_summary_own_tail(summary_history),
            )
            self.calls += 1
            self._note_llm_reply(reply)
            text = (reply.get("text") or "").strip()
            if reply.get("tool_calls"):
                # Never executed and never stored: the summary is simply unavailable.
                raise _AnimationSummaryUnavailable("summary reply called a tool instead of answering in text")
            if not text:
                raise _AnimationSummaryUnavailable("summary reply contained no text")
            return text

        try:
            if self.animation_summary_video_enabled:
                try:
                    if self.animation_summary_video_format == "images":
                        return _try_contextual("images")
                    return _try_contextual("video")
                except _AnimationSummaryUnavailable:
                    raise
                except Exception as e:  # noqa: BLE001
                    contextual_error = f"{self.animation_summary_video_format} {type(e).__name__}: {e}"
            return _try_contextual("contact_sheet")
        except _AnimationSummaryUnavailable as unavailable:
            # The model answered, just not with a usable text summary. Do not spend another call
            # on it: skip this animation and say why in the trace.
            self._animation_summary_unavailable = str(unavailable)
            self._turn_animation_summaries.append({
                "terminal": terminal,
                "action": action,
                "category": decision.category,
                "unavailable": str(unavailable),
            })
            return ""
        except Exception as e:  # noqa: BLE001
            if contextual_error:
                contextual_error = f"{contextual_error}; contact_sheet {type(e).__name__}: {e}"
            else:
                contextual_error = f"{type(e).__name__}: {e}"

        if self.calls >= self.max_calls - 1:
            self._turn_animation_summaries.append({
                "terminal": terminal,
                "action": action,
                "category": decision.category,
                "error": contextual_error,
                "fallback_skipped": "LLM-call budget reserved for actor",
            })
            return ""

        try:
            fallback_indices = self._reduced_animation_indices(decision.selected_original_indices)
            fallback_png = self._animation_summary_png(
                frames,
                fallback_indices,
                action=action,
                terminal=terminal,
                scale=4,
            )
            fallback_user = (
                self._animation_summary_user_text(decision, action=action, terminal=terminal)
                + "\nThe contextual summary call failed, so this fallback has less history and "
                f"only selected frame indices {fallback_indices}. Return only the summary text."
            )
            reply = chat_tools(
                [{"role": "user", "content": [{"text": fallback_user}, {"image_png": fallback_png}]}],
                [],
                self.cfg,
                system=system,
                max_tokens=self.animation_summary_max_tokens,
                effort=self.effort,  # the same effort as the actor's own calls
                call_type="animation_summary",
            )
            self.calls += 1
            self._note_llm_reply(reply)
            return (reply.get("text") or "").strip()
        except Exception as e:  # noqa: BLE001
            self._turn_animation_summaries.append({
                "terminal": terminal,
                "action": action,
                "category": decision.category,
                "error": contextual_error,
                "fallback_error": f"{type(e).__name__}: {e}",
            })
            return ""

    def note_actor_reset(self) -> None:
        """The actor deliberately committed RESET on a playable frame.

        RESET starts a fresh attempt of the same level. It is not an ordinary game mechanic, and
        the reset frame must not be recorded as the result of a modeled transition.
        """
        self._pending_game_over_event = None
        self._discard_pending_commit()
        self._last_action = None
        self._last_row = None
        self._last_col = None
        self._last_committed_control = "RESET"
        self.turn_in_level = 0
        self._pending_frame_boundary = "attempt_restart"
        if getattr(self, "ws", None) is not None and hasattr(self.ws, "reset_level"):
            self.ws.reset_level(self.level, reason="actor_reset")
        self.reset_reasoning_chain()
        if getattr(self, "history", None) is not None:
            self.history.append({"role": "user", "content":
                "[harness reset] You chose RESET. The next playable frame starts a fresh attempt "
                "of this same level and must not be treated as the previous action's modeled "
                "outcome. Reusable discoveries should live in notes or other workspace files."})

    def note_external_reset(self, event: dict | None = None) -> None:
        """The harness had to RESET after GAME_OVER without asking Tycho for an action.

        The next real frame is a fresh level-start state, not the result of the prior lethal action.
        Clear the current level's generated observation files and action metadata so the world-model
        verifier cannot learn a fake "lethal action -> reset frame" transition.
        """
        archived = None
        # The fatal action was committed from the last frame this attempt showed the actor.
        pre_fatal_turn = int(getattr(self, "turn_in_level", 0) or 0) - 1
        # Keep an interrupted multi-action sequence's result (executed k of N, per-step results,
        # the fatal step) for the next message; discarding first would leave the actor uninformed.
        # A single committed action is fully described by the GAME_OVER evidence itself.
        interrupted = getattr(self, "_pending_commit", None)
        self._game_over_commit_result = None
        if (
            interrupted is not None
            and len(interrupted.get("actions") or []) > 1
            and int(interrupted.get("next_index", 0) or 0) > 0
        ):
            if not interrupted.get("stop_reason"):
                interrupted["stop_reason"] = "game_over"
            self._game_over_commit_result = copy.deepcopy(interrupted)
        self._discard_pending_commit()
        self._last_action = None
        self._last_row = None
        self._last_col = None
        self.turn_in_level = 0
        self._pending_frame_boundary = "attempt_restart"
        if getattr(self, "ws", None) is not None and hasattr(self.ws, "reset_level"):
            archived = self.ws.reset_level(self.level, reason="game_over")
        if event is not None:
            event = dict(event)
            if archived and archived.get("root"):
                event["attempt_root"] = archived["root"]
            if event.get("attempt_turn") is None and pre_fatal_turn >= 0:
                event["attempt_turn"] = pre_fatal_turn
        self._pending_game_over_event = event
        self.reset_reasoning_chain()
        if getattr(self, "history", None) is not None:
            self.history.append({"role": "user", "content":
                "[harness reset] The previous action caused GAME_OVER. The framework reset this level; "
                "the next playable frame is a fresh start and must not be treated as the prior action's outcome. "
                "The GAME_OVER evidence will be attached to the next turn."})

    def note_final_observation(self, latest_frame, available_actions=None) -> None:
        """Account for a terminal/budget endpoint that has no following decision callback."""

        level_just_completed = int(getattr(latest_frame, "levels_completed", 0) or 0) > int(
            self.prev_levels_done
        )
        self._observe_pending_commit(
            latest_frame, level_just_completed=level_just_completed
        )
        state = str(getattr(latest_frame, "state", "")).replace("GameState.", "").lower()
        self._stop_pending_commit(state if state in ("win", "game_over") else "harness_boundary")

    def finalize_meta_reflection(
        self,
        *,
        stop_reason: str = "",
        latest_frame=None,
    ) -> dict:
        """Request one development-only reflection in the actor's exact terminal context.

        This call is outside the per-decision tool-step allowance. It still counts toward
        total calls, token usage, cost, and elapsed wall time. The harness owns the exact output
        path so the model cannot accidentally write the note elsewhere.
        """

        if not self.settings.meta_reflect:
            return {"status": "disabled"}
        if self._meta_reflection_finalized:
            return dict(self._meta_reflection_result or {"status": "already_finalized"})

        self._meta_reflection_finalized = True
        state = str(getattr(latest_frame, "state", "") or "").replace("GameState.", "")
        levels = int(getattr(latest_frame, "levels_completed", self.prev_levels_done) or 0)
        prompt = (
            "Gameplay has ended. Using the exact conversation and workspace state already in "
            "context, report one or two concrete pieces of harness friction that affected your "
            "work: a confusing instruction, missing affordance, tool problem, feedback that was "
            "not actionable, or wasted model work. Do not continue solving the game and do not "
            "evaluate your score. If nothing caused friction, report '(no friction)'. Call "
            "record_meta_reflection exactly once with only the concise note content. Gameplay "
            "and workspace tools are intentionally unavailable in this final turn; do not "
            "report their absence as friction. "
            f"Terminal context: stop_reason={stop_reason or 'unknown'}, state={state or 'unknown'}, "
            f"levels_completed={levels}."
        )
        reflection_tool = {
            "name": "record_meta_reflection",
            "description": (
                "Record the actor's concise terminal development feedback. The harness writes it "
                "to the fixed reflection note path."
            ),
            "schema": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "One or two concrete friction observations, or '(no friction)'.",
                    }
                },
                "required": ["content"],
            },
        }
        actor_tools = getattr(self, "_active_tools_spec", self._tools_spec)
        actor_tool_choice = getattr(self, "_active_tool_choice", None)
        self.history.append({"role": "user", "content": prompt})
        self._active_tools_spec = [reflection_tool]
        self._active_tool_choice = (
            reflection_tool["name"] if self.cfg.backend == "openai" else None
        )

        try:
            reply = self._chat(
                "terminal_meta_reflection",
                max_tokens=max(1, min(self.max_tokens, 2048)),
            )
            self.calls += 1
            self._note_llm_reply(reply)
            calls = reply.get("tool_calls") or []
            content = ""
            selected_call = None
            for call in calls:
                if call.get("name") == reflection_tool["name"]:
                    selected_call = call
                    content = str((call.get("input") or {}).get("content") or "").strip()
                    break
            if not content:
                content = str(reply.get("text") or "").strip()
            if not content:
                content = "(no reflection content returned)"

            assistant = {
                "role": "assistant",
                "content": reply.get("text", "") if calls else _assistant_history_text(reply),
                "raw_reasoning": reply.get("raw_reasoning"),
                "reasoning_items": reply.get("reasoning_items"),
            }
            if calls:
                assistant["tool_calls"] = calls
            self.history.append(assistant)
            if selected_call is not None:
                self.history.append({
                    "role": "tool",
                    "results": [{
                        "id": selected_call.get("id"),
                        "name": reflection_tool["name"],
                        "output": "Reflection recorded.",
                    }],
                })
            self.ws.write_file("notes/actor_meta_reflection.md", content + "\n")
            self._meta_reflection_result = {
                "status": "recorded",
                "path": "notes/actor_meta_reflection.md",
                "used_tool": selected_call is not None,
            }
        except Exception as error:  # noqa: BLE001 -- feedback must never change the scored result
            self._meta_reflection_result = {
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
            log.warning("terminal meta-reflection failed: %s", error)
        finally:
            self._active_tools_spec = actor_tools
            self._active_tool_choice = actor_tool_choice

        return dict(self._meta_reflection_result)

    def _game_over_evidence_parts(self) -> list[dict]:
        """Attach one pending API GAME_OVER event to the next playable reset-frame prompt.

        GAME_OVER is terminal evidence, but the harness must RESET before the agent can act again.
        This gives the actor the same kind of explicit boundary evidence solved levels get: the
        pre-fatal frame, the fatal action, the observed GAME_OVER frame, and the compact diff.
        """
        ev = getattr(self, "_pending_game_over_event", None)
        if not ev:
            return []
        self._pending_game_over_event = None
        lvl = int(ev.get("level", self.level))
        turn = int(ev.get("turn", self.turn_in_level))
        action = ev.get("action") or "?"
        rc = ""
        if ev.get("row") is not None and ev.get("col") is not None:
            rc = f" at row={ev.get('row')}, col={ev.get('col')}"
        death_stem = ev.get("stem") or f"death_{turn:03d}"
        stem = f"level_{lvl}/{death_stem}"
        diff = self.ws.read_file(f"{stem}_diff.txt", max_bytes=2500) if getattr(self, "ws", None) else ""
        # `turn` is the harness's cumulative per-level action count (it names the evidence files);
        # the label shown here is the frame of the failed attempt the action was committed from.
        attempt_turn = ev.get("attempt_turn")
        where = f"on level {lvl}"
        if attempt_turn is not None:
            where += f", committed from the turn {int(attempt_turn)} frame of that attempt"
        text = (
            f"[GAME_OVER evidence] Your previous committed action {action}{rc} caused API GAME_OVER "
            f"{where}. The framework then RESET this same level automatically; "
            "the current frame below is a fresh playable reset state, NOT the direct outcome of that "
            "fatal action.\n\n"
            f"Evidence files: {stem}.json, {stem}_prev.txt, {stem}_next.txt, {stem}_diff.txt.\n"
            "Treat the modeled post-fatal-action state as outcome(state) == \"game_over\" and avoid "
            "equivalent actions unless deliberately probing.\n"
        )
        if self._mode_spec.actor_writes_wm:
            text += (
                "If this failed attempt revealed stable facts about the deterministic level start, "
                "hidden map, hazards, counters, or off-screen geometry, encode those facts in "
                "notes/world_model.md and in init_state()/level constants before retrying, so the "
                "next attempt can plan from a better initial state instead of rediscovering them.\n"
            )
        if diff and not diff.startswith("(no such file"):
            text += "\nDiff from pre-fatal frame to observed GAME_OVER frame:\n" + diff
        parts: list[dict] = [{"text": text}]
        parts.extend(self._animation_summary_parts(
            ev.get("frames"),
            action=action,
            row=ev.get("row"),
            col=ev.get("col"),
            terminal="game_over",
            event_level=lvl,
            event_turn=turn,
            event_root=ev.get("attempt_root"),
            force=True,
        ))
        # The next actor turn also carries the fresh reset-frame PNG. Attach the two evidence PNGs
        # only when the configured cap can accommodate all three newest images; _cache_mode_evict_if_needed
        # then drops older historical images first so this reset frame and the death evidence survive.
        if self.vision and self.cache_image_cap >= 3 and getattr(self, "ws", None) is not None:
            prev_png = self.ws.dir / f"{stem}_prev.png"
            next_png = self.ws.dir / f"{stem}_next.png"
            if prev_png.exists() and next_png.exists():
                parts.append({"text": "\nGAME_OVER PNG 1 = pre-fatal playable frame; PNG 2 = observed GAME_OVER frame."})
                parts.append({"image_png": prev_png.read_bytes()})
                parts.append({"image_png": next_png.read_bytes()})
        return parts

    def _collapse_prev_turn(self):
        """ROLLING context mode: rewrite the PRIOR turn's messages (its frame user-msg + the
        within-turn tool transcript + the assistant turns) down to a SINGLE compact assistant
        message recording the committed action + a one-line reason. This makes the persistent
        history `[system] + committed actions only`, so the prefix is byte-stable turn-to-turn
        and a server-side prefix cache can reuse it. Lossless wrt what we intend to keep: old grids/images live on disk (agent re-reads via tools) and hypotheses
        in notes/actor_beliefs.md / notes/world_model.md. No-op until there's a prior turn to collapse."""
        h = self.history
        # find the start of the previous turn: the last user message carrying a frame (grid+image)
        start = None
        for i in range(len(h) - 1, -1, -1):
            c = h[i].get("content")
            if h[i].get("role") == "user" and isinstance(c, list) and any(
                    ("image_png" in p or optional_channels.is_plugin_part(p) or "text" in p) for p in c):
                start = i
                break
        if start is None:
            return  # nothing to collapse yet (first turn)
        # the committed action of that turn = self._last_action (+ row/col, set after the turn ran)
        la = getattr(self, "_last_action", None)
        if la is None:
            return
        rc = ""
        r, c = getattr(self, "_last_row", None), getattr(self, "_last_col", None)
        if la == "ACTION6" and r is not None and c is not None:
            rc = f" (row={r}, col={c})"
        note = f"I observed the frame and committed {la}{rc}."
        # replace the whole span [start:] with one compact assistant message
        del h[start:]
        h.append({"role": "assistant", "content": note})

    def _should_emergency_compact_before_call(self) -> bool:
        if not self.context_emergency_compaction:
            return False
        if self.context_emergency_soft_tokens <= 0:
            return False
        if self._last_prompt_tokens < self.context_emergency_soft_tokens:
            return False
        return (
            self._last_context_compaction_at != (self.level, self.turn_in_level)
            or len(self.history) > self._last_context_compaction_history_len
        )

    def _prepare_context_before_call(self, trace: list[dict]) -> None:
        """Apply the least destructive context safeguard justified by the last usage report."""
        if not self.context_emergency_compaction:
            return
        if self.context_emergency_soft_tokens <= 0:
            return
        if self._last_prompt_tokens < self.context_emergency_soft_tokens:
            return
        reason = (
            f"last prompt estimate {self._last_prompt_tokens} >= "
            f"soft limit {self.context_emergency_soft_tokens}"
        )
        # A chained response carries opaque server history that client-side eviction cannot edit.
        # First discard only that chain. The next request sends the complete, already bounded client
        # transcript; emergency compaction is reserved for a full request that is itself too large.
        if (
            self._reasoning_continuity
            and self._prev_response_id is not None
            and not self._reasoning_chain_rollover_pending
        ):
            self._rollover_reasoning_chain(reason, trace)
        elif self._should_emergency_compact_before_call():
            self._compact_context_for_emergency(reason, trace)

    @staticmethod
    def _is_context_limit_error(e: Exception) -> bool:
        return is_context_limit_error(e)

    def _recover_from_context_error(self, e: Exception, trace: list[dict]) -> bool:
        if not self.context_emergency_compaction or not self._is_context_limit_error(e):
            return False
        if (
            self._reasoning_continuity
            and self._prev_response_id is not None
            and not self._reasoning_chain_rollover_pending
        ):
            self._rollover_reasoning_chain(
                f"context-limit error in opaque chain: {type(e).__name__}: {e}", trace
            )
            return True
        if (
            self._last_context_compaction_at == (self.level, self.turn_in_level)
            and len(self.history) <= self._last_context_compaction_history_len
            and self._context_compaction_streak >= 2
        ):
            return False
        self._compact_context_for_emergency(f"context-limit error: {type(e).__name__}: {e}", trace)
        return True

    def _compact_context_for_emergency(self, reason: str, trace: list[dict]) -> None:
        """Replace the live transcript with a self-consistent short seed for long-level recovery.

        This is deliberately not the normal retention policy. It fires only when a configured soft
        prompt-token threshold or a provider context-limit error says the current level is becoming
        unsafe. The durable workspace remains intact; the compact prompt points the model to it and
        preserves a contiguous recent suffix that starts at a real frame boundary. Keeping the suffix
        structurally intact is less confusing than cherry-picking old tool snippets from unrelated
        positions in the transcript.
        """

        same_position = self._last_context_compaction_at == (self.level, self.turn_in_level)
        self._context_compaction_streak = self._context_compaction_streak + 1 if same_position else 1
        keep_turns = max(
            1,
            self.context_emergency_keep_turns // (2 ** (self._context_compaction_streak - 1)),
        )
        recent_tool_feedback = ""
        if same_position:
            # A second overflow at the same environment turn means the current
            # intra-turn tool transcript itself is too large. Keeping one
            # "frame turn" would still retain every assistant/tool message
            # after that frame, so escalate to the latest frame alone and a
            # bounded digest of the newest tool results.
            latest_frame_msg = self._latest_frame_user_message()
            suffix = [latest_frame_msg] if latest_frame_msg is not None else []
            recent_tool_feedback = self._recent_tool_result_digest(
                self.context_emergency_tool_results
            )
        else:
            suffix = self._context_rescue_suffix(keep_turns)
        if not suffix:
            latest_frame_msg = self._latest_frame_user_message()
            suffix = [latest_frame_msg] if latest_frame_msg is not None else []
        recent_actions = self._recent_action_digest(self.context_emergency_recent_actions)
        ld = f"level_{self.level}"
        useful_files = self._context_reset_useful_files(ld)
        text = (
            "[harness long-level context reset]\n"
            "Earlier transcript messages for this long level were removed to avoid a context-limit "
            "failure. This is not a game event, not an ARC reset, and not an action outcome. The "
            "workspace files, recorded frame files, and the contiguous recent transcript suffix below "
            "are authoritative.\n\n"
            f"Reason: {reason[:700]}\n"
            f"Current level/turn: level {self.level}, turn {self.turn_in_level}.\n"
            f"Recent committed actions this level: {recent_actions or '(none recorded)'}\n"
            f"Preserved suffix: last {keep_turns} frame-turn(s), starting at a "
            "valid frame message when available.\n"
            f"Useful files: {useful_files}.\n"
            "Continue from the latest frame in the suffix. If you need older evidence, read it from the "
            "workspace instead of relying on the removed transcript.\n"
        )
        if recent_tool_feedback:
            text += (
                "\nRecent tool feedback before compaction (bounded excerpts):\n"
                f"{recent_tool_feedback}\n"
            )
        self.history = [{"role": "user", "content": text}, *suffix]
        self._last_context_compaction_at = (self.level, self.turn_in_level)
        self._last_context_compaction_history_len = len(self.history)
        self._last_prompt_tokens = 0
        self.token_stats["context_compactions"] = int(self.token_stats.get("context_compactions", 0)) + 1
        self.reset_reasoning_chain()
        trace.append({"text": "long-level context reset applied", "reason": reason[:500],
                      "kept_messages": len(suffix)})

    def _context_reset_useful_files(self, ld: str) -> str:
        current = (
            f"{ld}/turn_{self.turn_in_level:03d}.txt, {ld}/turn_{self.turn_in_level:03d}.png, "
            f"and recent {ld}/diff_*.txt files"
        )
        if getattr(self._mode_spec, "wm_variant", "single") == "none":
            return f"notes/actor_beliefs.md, {current}"
        return f"notes/world_model.md, world_model.py, verify.py, plan.py, {current}"

    def _context_rescue_suffix(self, keep_turns: int) -> list[dict]:
        frame_indices = [
            i for i, msg in enumerate(self.history)
            if self._is_frame_user_message(msg)
        ]
        if not frame_indices:
            return []
        keep = max(1, int(keep_turns))
        start = frame_indices[-keep] if len(frame_indices) >= keep else frame_indices[0]
        return copy.deepcopy(self.history[start:])

    @staticmethod
    def _is_frame_user_message(msg: dict) -> bool:
        if msg.get("role") != "user":
            return False
        content = msg.get("content")
        if not isinstance(content, list):
            return False
        return any(
            isinstance(part, dict) and str(part.get("text", "")).startswith("=== Level ")
            for part in content
        )

    def _latest_frame_user_message(self) -> dict | None:
        for msg in reversed(self.history):
            if self._is_frame_user_message(msg):
                return copy.deepcopy(msg)
        return None

    def _recent_action_digest(self, limit: int) -> str:
        turns = [
            t for t in (getattr(self.ws, "turns", []) or [])
            if int(t.get("level", -1)) == self.level and t.get("action")
        ][-max(1, limit):]
        bits = []
        for t in turns:
            action = t.get("action")
            if action == "ACTION6" and t.get("row") is not None and t.get("col") is not None:
                bits.append(f"t{int(t.get('turn', 0)):03d}:{action}(row={t.get('row')},col={t.get('col')})")
            else:
                bits.append(f"t{int(t.get('turn', 0)):03d}:{action}")
        return ", ".join(bits)

    def _recent_tool_result_digest(self, limit: int) -> str:
        if limit <= 0:
            return ""
        chunks: list[str] = []
        for msg in reversed(self.history):
            if msg.get("role") != "tool":
                continue
            for r in reversed(msg.get("results") or []):
                name = r.get("name") or "tool"
                out = _clip_trace(str(r.get("output", "")), cap=1200)
                chunks.append(f"- {name}: {out}")
                if len(chunks) >= limit:
                    return "\n".join(reversed(chunks))
        return "\n".join(reversed(chunks))

    def _observe_pending_commit(self, latest_frame, *, level_just_completed: bool) -> None:
        """Consume the result of the last emitted primitive into the active commitment."""

        commit = getattr(self, "_pending_commit", None)
        if not commit:
            return
        action_index = len(commit.get("observations") or [])
        if action_index >= int(commit.get("next_index", 0)):
            return
        frames = latest_frame.frame
        if frames is None or not len(frames):
            self._stop_pending_commit("missing_observation")
            return
        state = str(latest_frame.state).replace("GameState.", "")
        observed_outcome = action_outcome_label(state, level_just_completed=level_just_completed)
        # The grid EVERY commitment guard below is graded against (world-model, sparse, transition).
        endpoint = action_endpoint_grid(
            frames, outcome=observed_outcome, state=state,
            level_just_completed=level_just_completed,
        )
        action = commit["actions"][action_index]
        guard_type = commit["guard"]
        if guard_type == "world_model":
            try:
                guard = evaluate_world_model_prediction(
                    self.ws.dir,
                    artifact_stem=commit["prediction_artifact"],
                    action_index=action_index,
                    observed=endpoint,
                    observed_outcome=observed_outcome,
                )
            except Exception as exc:  # noqa: BLE001 - a broken guard must stop, never downgrade
                guard = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        elif guard_type == "sparse":
            guard = evaluate_sparse_prediction(
                action["expect"],
                endpoint,
                before=getattr(self.ws, "prev_grid", None),
            )
        else:
            guard = {"ok": True}

        animation = {}
        if len(frames) > 1:
            try:
                decision = analyze_frame_sequence(frames, self._animation_evidence_config)
                animation = {
                    "surface": decision.surface,
                    "category": decision.category,
                    "original_frame_count": decision.original_frame_count,
                    "unique_frame_count": decision.unique_frame_count,
                    # A step can end on the grid it started from after showing other frames;
                    # the sequence result must not call that a no-op.
                    "frames_differing_from_final": frames_differing_from(frames, endpoint),
                }
            except Exception as exc:  # noqa: BLE001 - auxiliary diagnostics do not hide the frame
                animation = {"error": f"{type(exc).__name__}: {exc}"}
        observation = {
            "index": action_index,
            "action": action["action"],
            "row": action.get("row"),
            "col": action.get("col"),
            "outcome": observed_outcome,
            "delta": compact_grid_delta(getattr(self.ws, "prev_grid", None), endpoint),
            "guard": guard,
            "animation": animation,
        }
        commit.setdefault("observations", []).append(observation)
        if not guard.get("ok"):
            self._stop_pending_commit(f"{guard_type}_mismatch")
        elif observed_outcome != "ongoing":
            self._stop_pending_commit(observed_outcome)
        elif commit.get("stop_on_eventful_transient") and animation.get("surface"):
            self._stop_pending_commit("eventful_transient")
        elif action_index + 1 >= len(commit["actions"]):
            self._stop_pending_commit("sequence_complete")

    def _close_level_completing_commit(self) -> str:
        """Record the level-completing sequence in the completed level's transcript.

        Returns the one-line note for the next level's first message ("" when no sequence was
        pending). Execution is untouched: the sequence already stopped at the completing action.
        """
        commit = getattr(self, "_pending_commit", None)
        if commit is None:
            return ""
        if not commit.get("stop_reason"):
            commit["stop_reason"] = "level_complete"
        if getattr(self, "history", None) is not None:
            self.history.append({"role": "user", "content": macro_result_text(commit)})
        self._completed_commit_result = copy.deepcopy(commit)
        note = previous_level_commit_note(commit, level=self.level)
        self._discard_pending_commit()
        return note

    def _game_over_commit_result_text(self) -> str:
        """Result text of the sequence a GAME_OVER interrupted, consumed once."""
        commit = getattr(self, "_game_over_commit_result", None)
        if not commit:
            return ""
        self._game_over_commit_result = None
        self._completed_commit_result = copy.deepcopy(commit)
        return game_over_sequence_result_text(commit)

    def _stop_pending_commit(self, reason: str) -> None:
        commit = getattr(self, "_pending_commit", None)
        if commit is not None and not commit.get("stop_reason"):
            commit["stop_reason"] = reason
            if reason == "world_model_mismatch" and self._world_model_is_seed():
                # The guard compared against a model nobody has written yet; say so in the result.
                commit["model_note"] = (
                    SEED_MODEL_NOTE
                    if getattr(getattr(self, "_mode_spec", None), "actor_writes_wm", True)
                    else SEED_MODEL_NOTE_BUILDER
                )

    def _world_model_is_seed(self) -> bool:
        """True while world_model.py is the untouched seed template. Never raises."""
        try:
            return bool(self.ws.world_model_is_seed())
        except Exception:  # noqa: BLE001 - advisory wording only
            return False

    def _discard_pending_commit(self) -> None:
        commit = getattr(self, "_pending_commit", None)
        artifact = commit.get("prediction_artifact") if commit else None
        if artifact and getattr(self, "ws", None) is not None:
            for suffix in (".json", ".npz"):
                try:
                    (self.ws.dir / f"{artifact}{suffix}").unlink(missing_ok=True)
                except OSError:
                    pass
        self._pending_commit = None

    def _emit_pending_choice(self) -> ActionChoice:
        commit = getattr(self, "_pending_commit", None)
        if not commit or not self._has_pending_commit_actions() or commit.get("stop_reason"):
            raise RuntimeError("no executable committed action remains")
        index = int(commit["next_index"])
        action = commit["actions"][index]
        commit["next_index"] = index + 1
        choice = self._to_choice(action, [GameAction[name] for name in self._current_available_actions])
        choice.reasoning = {
            **(choice.reasoning or {}),
            "decision_id": commit["id"],
            "commit_id": commit["id"],
            "commit_index": index,
            "commit_length": len(commit["actions"]),
            "commit_guard": commit["guard"],
            "queued_action": index > 0,
            "commit_observations": copy.deepcopy(commit.get("observations") or []),
        }
        return choice

    def _prepare_commit_actions(self, call: dict, available_actions) \
            -> tuple[ActionChoice | None, dict | None, str]:
        """Validate, optionally compile model predictions, then emit the first primitive."""

        args = call.get("input", {})
        # Old singular traces and test doubles remain readable during migration. The model-facing
        # schema and prompts expose only commit_actions.
        if canonical(call.get("name", "")) == "commit_actions" and "actions" not in args \
                and "action" in args:
            args = {"actions": [args], "guard": {"type": "none"}}
        normalized, error = validate_commit_request(
            args,
            available=[a.name for a in available_actions],
            last_control=getattr(self, "_last_committed_control", None),
            world_model_enabled=self._mode_spec.wm_variant != "none",
            extensions_enabled=bool(getattr(self, "commit_plan_reference", False)),
            resolve_plan=(
                self._resolve_plan_reference if self._plan_reference_offered() else None
            ),
        )
        if error:
            return None, None, error
        self._commit_sequence += 1
        commit_id = f"commit_{self._commit_sequence:05d}"
        commit = {
            "id": commit_id,
            **normalized,
            "next_index": 0,
            "observations": [],
            "stop_reason": None,
            "start_level": self.level,
            "start_turn": self.turn_in_level,
        }
        if commit["guard"] == "world_model":
            artifact = f".tycho_commits/{commit_id}"
            source = world_model_compile_source(commit["actions"], artifact)
            output = self.exec._run_python(source, timeout=20)
            metadata = self.ws.dir / f"{artifact}.json"
            arrays = self.ws.dir / f"{artifact}.npz"
            if "commit predictions ready" not in output or not metadata.exists() or not arrays.exists():
                return None, None, (
                    "Invalid commit_actions: world_model guard could not compile predictions for "
                    f"the full sequence. No action was committed. Sandbox result: {_clip_trace(output, 1800)}"
                )
            commit["prediction_artifact"] = artifact
            model_path = self.ws.dir / "world_model.py"
            if model_path.exists():
                commit["world_model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self._pending_commit = commit
        choice = self._emit_pending_choice()
        # The trace records the primitives that will be executed, whatever shorthand the call
        # used, so replay, export and analysis read one shape. The shorthand is kept beside them.
        trace_args = {
            "actions": copy.deepcopy(commit["actions"]),
            "guard": {
                "type": commit["guard"],
                "stop_on_eventful_transient": commit["stop_on_eventful_transient"],
            },
            "commit_id": commit_id,
        }
        if commit.get("plan_reference"):
            trace_args["plan_reference"] = copy.deepcopy(commit["plan_reference"])
        if commit.get("repeat_expanded"):
            trace_args["requested_actions"] = copy.deepcopy(args.get("actions"))
        return choice, trace_args, ""

    def _plan_reference_offered(self) -> bool:
        """Whether commit_actions accepts `plan` here: the switch is on and this policy records a
        plan whose position the harness can follow."""
        return bool(getattr(self, "commit_plan_reference", False)) and (
            getattr(self._mode_spec, "wm_variant", "none") in PLAN_TRACKING_VARIANTS
        )

    def _resolve_plan_reference(self, count: int | None) -> tuple[list | None, dict | None, str]:
        """The next `count` actions of the recorded plan (all remaining for None).

        Valid only while the plan is current by the rules the per-turn plan hint applies
        (GameWorkspace.validated_plan_position): same level, model unchanged since validation,
        executed actions are the plan's prefix, observed frame is the predicted one. Otherwise an
        error for the actor is returned and nothing is committed.
        """
        position = self.ws.validated_plan_position(
            getattr(self.ws, "prev_grid", None), level=self.level, turn=self.turn_in_level)
        if position.get("status") != "current":
            return None, None, plan_reference_rejection(
                position,
                actor_can_replan=bool(getattr(self._mode_spec, "actor_writes_wm", True)),
            )
        offset = int(position["offset"])
        remaining = position["actions"][offset:]
        if count is not None:
            remaining = remaining[:count]
        actions = []
        for planned in remaining:
            item = {"action": str(planned.get("action", "")).upper()}
            if item["action"] == "ACTION6":
                try:
                    item.update(row=int(planned["row"]), col=int(planned["col"]))
                except (KeyError, TypeError, ValueError):
                    return None, None, (
                        "Invalid commit_actions: plan cannot be committed: the recorded plan has "
                        "an ACTION6 without usable row and col. Commit explicit actions. No "
                        "action was committed."
                    )
            actions.append(item)
        return actions, {
            "source": "notes/validated_plan.json",
            "start_index": offset,
            "count": len(actions),
            "requested_count": count,
            "plan_length": int(position["plan_length"]),
        }, ""

    def _append_soft_action_reminder(
        self,
        trace: list[dict],
        *,
        action_instruction: str,
    ) -> None:
        allowance = "usual per-turn tool-step allowance"
        content = (
            f"The {allowance} is exhausted. Keep your normal reasoning effort and all tools "
            "available, but spend further analysis only on evidence that can change the next "
            f"control. {action_instruction} No fallback environment action will be chosen for you."
        )
        self.history.append({"role": "user", "content": content})
        trace.append({
            "text": "soft action reminder issued; normal reasoning and tools remain available",
            "allowance": allowance,
        })

    def _raise_without_model_action(self, trace: list[dict], *, interface: str) -> None:
        """Stop the trajectory instead of fabricating an unreasoned scored control."""

        if self.calls >= self.max_calls:
            reason = "whole-game LLM-call limit"
            self._done_reason = "llm_call_limit_without_action"
        else:
            reason = "actor loop ended"
            self._done_reason = "actor_loop_without_action"
        self._last_tool_trace = list(trace)
        raise RuntimeError(
            f"No model-authored environment action before the {reason}; refusing to inject a "
            f"fallback action through {interface}."
        )

    _TEXT_ONLY_ESCALATE_AFTER = 3

    def _max_text_only_replies(self) -> int:
        """Consecutive tool-less replies allowed in one decision before the action tool is forced (0 = off)."""
        try:
            return max(0, int(getattr(self.settings, "max_text_only_replies", 8)))
        except (TypeError, ValueError):
            return 8

    def _text_only_reply_nudge(self, count: int, trace: list[dict], *, action_tool: str) -> bool:
        """Answer a reply that carried no tool call; True when the reply limit was just reached.

        A reply without a tool call executes nothing, so answering it with the same nudge forever
        lets one decision absorb thousands of calls. The nudge therefore escalates: the ordinary
        wording for the first replies, an explicit statement from the third, and at the configured
        limit a final notice after which the caller forces the action tool. `count` is the number
        of consecutive tool-less replies in this decision, including the one being answered.
        """
        limit = self._max_text_only_replies()
        reset_hint = "commit RESET alone with guard `none` to restart the current level attempt"
        if limit and count == limit:
            content = (
                f"[harness] {count} consecutive replies contained no tool call, which is the limit "
                f"for one decision. Your next reply must be a `{action_tool}` call"
                ": choose the best-supported control with the evidence you already have, or, if "
                f"you believe the current position is unwinnable, {reset_hint}."
            )
        elif count >= self._TEXT_ONLY_ESCALATE_AFTER:
            content = (
                f"[harness] Your last {count} replies contained no tool call. Prose-only replies do "
                "not advance the game: nothing is executed and no new observation arrives until "
                "you call a tool. Call a tool in your next reply: "
                "a workspace tool to investigate, or `commit_actions` to act"
                f". If you believe the current position is unwinnable, {reset_hint}."
            )
        else:
            content = "Use a tool to investigate, or commit controls with commit_actions."
        self.history.append({"role": "user", "content": content})
        if not (limit and count == limit):
            return False
        trace.append({"text": "text-only reply limit reached; forcing the action tool next",
                      "text_only_replies": count, "limit": limit})
        self.token_stats["decision_text_only_limits"] = int(self.token_stats.get("decision_text_only_limits", 0)) + 1
        return True

    def _flavored_tool_name(self, canonical_name: str) -> str | None:
        """The model-facing name of a canonical tool in the active tool spec (for tool_choice)."""
        for spec in (getattr(self, "_active_tools_spec", None) or self._tools_spec or []):
            if canonical(spec.get("name", "")) == canonical_name:
                return spec.get("name")
        return None

    def _random_commit_call(self, available_actions, trace: list[dict]) -> dict:
        """A random legal control, so a decision cannot absorb calls without end.

        Only reached when the model kept replying without a tool call and then ignored a forced
        tool call as well. Prefers a non-click control; a click gets a random cell. Counted in
        token_stats for the report.
        """
        names = [getattr(a, "name", str(a)) for a in (available_actions or [])] or ["ACTION1"]
        non_click = [n for n in names if n != "ACTION6" and n != "RESET"] or [n for n in names if n != "RESET"] or names
        pick = random.choice(non_click)
        item = {"action": pick}
        if pick == "ACTION6":
            item.update({"row": random.randrange(64), "col": random.randrange(64)})
        trace.append({"text": "no commit after a forced call; random legal control",
                      "action": item})
        self.token_stats["decision_random_fallbacks"] = int(self.token_stats.get("decision_random_fallbacks", 0)) + 1
        return {"id": "harness-random-fallback", "name": self._flavored_tool_name("commit_actions") or "commit_actions",
                "input": {"actions": [item], "guard": {"type": "none"}}}

    def _run_until_commit(self, available_actions):
        trace = []
        steps = 0
        soft_reminder_issued = False
        # Set once the text-only reply limit is reached: the next call forces the action tool
        # (forced_step == 3) and a random legal control follows if that is ignored too.
        commit_only = False
        forced_step = 0
        text_only_replies = 0
        while True:
            if commit_only:
                forced_step += 1
                if forced_step == 3:
                    # force the action tool (reasoning still allowed)
                    self._active_tool_choice = self._flavored_tool_name('commit_actions')
                    trace.append({"text": "text-only reply limit reached; forcing the action tool"})
                    self.token_stats["decision_forced_commits"] = int(self.token_stats.get("decision_forced_commits", 0)) + 1
            # The tool-step allowance is a soft latency signal: calls beyond it keep the actor's
            # normal reasoning effort and complete tool surface.
            if not soft_reminder_issued and steps >= self.max_tool_steps:
                self._append_soft_action_reminder(
                    trace,
                    action_instruction=(
                        "When ready, use commit_actions for the smallest evidence-supported "
                        "control or control sequence."
                    ),
                )
                soft_reminder_issued = True
            if self.calls >= self.max_calls:
                break
            steps += 1
            # Optional aggressive trimming before each intra-turn call. This bounds long tool loops,
            # but can also remove probe context before the model reasons over it.
            if self.context_mode == "tail_evict" and self.evict_each_llm_call:
                self._cache_mode_evict_if_needed()
            self._prepare_context_before_call(trace)
            synthetic = False
            if commit_only and forced_step > 3:
                # random legal control instead of an endless decision or a dead game
                reply = {"text": "", "tool_calls": [self._random_commit_call(available_actions, trace)]}
                synthetic = True
            try:
                if not synthetic:
                    reply = self._chat("freeform")
            except Exception as e:  # noqa: BLE001
                if commit_only and forced_step >= 3:
                    # the backend does not support a forced tool choice:
                    # fall through to the random legal control instead of ending the game
                    self._active_tool_choice = None
                    trace.append({"text": "forced commit call failed; falling back to a random legal control",
                                  "error": type(e).__name__})
                    self.token_stats["decision_forced_commit_errors"] = int(self.token_stats.get("decision_forced_commit_errors", 0)) + 1
                    continue
                if self._recover_from_context_error(e, trace):
                    continue
                raise
            if commit_only:
                self._active_tool_choice = None  # a forced choice applies to one call only
            if not synthetic:
                self.calls += 1
                self._note_llm_reply(reply)
            calls = reply.get("tool_calls") or []
            # after the limit one overflow retry at twice the response cap is allowed even if the
            # config disables length retries: the commit call may reason a little longer
            retry_cap = max(self.retry_max_tokens, 2 * self.max_tokens) if commit_only else self.retry_max_tokens
            if (not calls and self._is_length_stop(reply)
                    and retry_cap > self.max_tokens
                    and self.calls < self.max_calls):
                trace.append({"text": "length stop without tool call; retrying with larger max_tokens",
                              "max_tokens": retry_cap})
                # Retry the original visible prompt rather than chaining from an incomplete
                # response with no newly appended input. Some endpoints reject an empty
                # continuation; others merely continue the truncated answer instead of re-deciding.
                self.reset_reasoning_chain()
                steps += 1
                try:
                    reply = self._chat("freeform_retry", max_tokens=retry_cap)
                except Exception as e:  # noqa: BLE001
                    if self._recover_from_context_error(e, trace):
                        continue
                    raise
                self.calls += 1
                self._note_llm_reply(reply)
                calls = reply.get("tool_calls") or []
            if not calls:
                # model emitted only text — nudge it to use a tool / commit an action
                self.history.append({"role": "assistant", "content": _assistant_history_text(reply),
                                     "raw_reasoning": reply.get("raw_reasoning"),
                                     "reasoning_items": reply.get("reasoning_items")})
                trace.append({"text": _clip_trace(reply.get("text", ""))})
                text_only_replies += 1
                if (self._text_only_reply_nudge(text_only_replies, trace, action_tool="commit_actions")
                        and not commit_only):
                    # the next call forces commit_actions, and a random legal control follows
                    # if that is ignored too
                    commit_only = True
                    forced_step = 2
                continue
            text_only_replies = 0
            self.history.append({"role": "assistant", "content": reply.get("text", ""),
                                 "tool_calls": calls, "raw_reasoning": reply.get("raw_reasoning"),
                                 "reasoning_items": reply.get("reasoning_items")})
            # Execute ALL calls and answer EVERY tool-call id in one tool-result message
            # (parallel tool use is common — leaving a sibling id unanswered desyncs the
            # API). commit_actions gets a synthetic ack and ENDS deliberation. Names are flavored
            # per model, so match on the CANONICAL name.
            action_calls = [c for c in calls if canonical(c["name"]) == "commit_actions"]
            act_call = action_calls[0] if action_calls else None
            # If the SAME batch also invokes the builder, the builder's report can't be allowed to
            # influence this action (it's already chosen). Native-parallel-tool models emit both at
            # once; committing the stale same-batch action would ignore the report it asked for.
            # So when both are present, run the builder, return its report, and DEFER the action — the actor
            # re-decides next iteration WITH the report in hand. Same for world_model edits and
            # planner runs: their feedback is precisely what should inform the next action.
            builder_in_batch = self._orchestrator and any(canonical(c["name"]) == "invoke_builder" for c in calls)
            wm_edit_in_batch = any(self._is_world_model_edit(c) for c in calls)
            planner_in_batch = any(self._is_planner_run(c) for c in calls)
            action_choice = None
            action_trace_args = None
            invalid_action_msg = ""
            if len(action_calls) > 1:
                invalid_action_msg = (
                    "Invalid commit_actions: submit exactly one commit_actions tool call per "
                    "decision. No action was committed."
                )
            elif act_call is not None:
                action_choice, action_trace_args, invalid_action_msg = self._prepare_commit_actions(
                    act_call, available_actions)
            defer_action = (
                act_call is not None
                and not invalid_action_msg
                and (builder_in_batch or wm_edit_in_batch or planner_in_batch)
            )
            results = []
            for c in calls:
                cn = canonical(c["name"])
                if cn == "commit_actions":
                    if invalid_action_msg:
                        out = invalid_action_msg
                    elif builder_in_batch:
                        why = "You invoked the builder in the SAME batch as this action"
                    elif wm_edit_in_batch:
                        why = "You attempted to edit world_model.py in the SAME batch as this action"
                    else:
                        why = "You ran the planner in the SAME batch as this action"
                    results.append({"id": c["id"], "name": c["name"],
                                    "output": (
                                        out if invalid_action_msg else
                                        (f"{why}, so the action is NOT committed — read the "
                                         "tool feedback below, then call commit_actions again."
                                         if defer_action else
                                         "Action sequence committed. Its aggregate result is shown "
                                         "after completion or guard interruption."
                                         + self._committed_sequence_echo())
                                    )})
                elif cn == "set_verbosity":
                    # agent-steered context control: it picks full/diff/none for the frame text
                    results.append({"id": c["id"], "name": c["name"], "output": self._set_verbosity(c["input"])})
                    trace.append({"tool": cn, "args": c["input"]})
                elif cn == "invoke_builder":
                    # orchestrator mode: hand off to the world-model builder subagent, return
                    # its report. (In single mode invoke_builder isn't in the tool set.)
                    if self._orchestrator:
                        out = self._invoke_builder(c.get("input", {}).get("reason", ""), reserve_calls=1)
                    else:
                        out = "(invoke_builder unavailable — this mode does not expose actor-pull builder calls)"
                    results.append({"id": c["id"], "name": c["name"], "output": out})
                    trace.append({"tool": cn, "args": c.get("input", {}), "result": _clip_trace(out)})
                elif self._is_builder_owned_world_model_edit(c):
                    out = self._world_model_edit_block_message(summary=False)
                    results.append({"id": c["id"], "name": c["name"], "output": out})
                    blocked_reason = (
                        "world_model_unavailable"
                        if self._mode_spec.wm_variant == "none"
                        else "builder_owned_world_model"
                    )
                    trace.append({"tool": cn, "args": c["input"], "blocked": blocked_reason})
                else:
                    out = self.exec.execute(c["name"], c["input"])
                    results.append({"id": c["id"], "name": c["name"], "output": out})
                    trace_item = {
                        "tool": cn,
                        "args": c["input"],
                        "result": _clip_trace(out),
                        "duration_ms": getattr(self.exec, "last_duration_ms", None),
                    }
                    trace.append(trace_item)
            if act_call is not None and not invalid_action_msg and not defer_action:
                # Sibling calls ran against the pre-commit state. Say so on each result: the
                # sequence result follows them in the transcript and they would otherwise read
                # as observations of the state the committed actions produced.
                label = self._pre_commit_sibling_label()
                for result in results:
                    if canonical(result["name"]) != "commit_actions":
                        result["output"] = f"{label}\n{result['output']}"
            self.history.append({"role": "tool", "results": results})  # CLOSE the turn, always
            if act_call is not None and invalid_action_msg:
                trace.append({"tool": "commit_actions", "args": act_call.get("input", {}),
                              "invalid": True, "result": invalid_action_msg})
                continue
            if act_call is not None and not defer_action:
                trace.append({"tool": "commit_actions", "args": action_trace_args, "committed": True})
                return action_choice, trace
            if defer_action:
                # _prepare_commit_actions created a queue before same-batch deferral was known.
                # Cancel it atomically because no primitive has reached the engine.
                self._discard_pending_commit()
                trace.append({"tool": "commit_actions", "args": act_call["input"], "deferred": True})
        self._raise_without_model_action(trace, interface="commit_actions")

    def _committed_sequence_echo(self) -> str:
        """For a plan reference or repeat counts: what the call was expanded to (else "")."""
        echo = committed_sequence_echo(getattr(self, "_pending_commit", None) or {})
        return f" {echo}" if echo else ""

    def _pre_commit_sibling_label(self) -> str:
        """Prefix for a tool result produced in the same reply as an accepted commit_actions."""
        return (
            "[ran BEFORE the actions committed in this reply: state at level "
            f"{self.level}, turn {self.turn_in_level}]"
        )

    def _prepare_take_action(self, args: dict, available_actions) -> tuple[ActionChoice | None, dict | None, str]:
        by_name = {a.name: a for a in available_actions}
        requested = str(args.get("action", "")).upper()
        if requested not in by_name:
            avail = ", ".join(a.name for a in available_actions) or "(none)"
            label = requested or "(missing)"
            return None, None, (
                f"Invalid take_action: {label} is not available on this frame. "
                f"Available actions are: {avail}. No action was committed; call take_action again "
                "with one available action."
            )
        if requested == "RESET" and getattr(self, "_last_committed_control", None) == "RESET":
            return None, None, (
                "Invalid take_action: repeated RESET blocked. Your previous committed environment "
                "control was RESET, so the current frame is already the fresh start of this same "
                "level/attempt. A second immediate RESET is redundant. No action was committed; "
                "inspect the reset frame if needed, then choose a non-RESET available action."
            )
        if requested == "ACTION6":
            row, col = args.get("row"), args.get("col")
            if not self._valid_click_coord(row) or not self._valid_click_coord(col):
                return None, None, (
                    "Invalid take_action: ACTION6 requires integer row and col in 0-63. "
                    "No action was committed; call take_action again with ACTION6 row/col "
                    "or another available action."
                )
        choice = self._to_choice(args, available_actions)
        trace_args = {"action": choice.action.name}
        if choice.action == GameAction.ACTION6:
            trace_args["row"] = getattr(choice, "y", None)
            trace_args["col"] = getattr(choice, "x", None)
        return choice, trace_args, ""

    @staticmethod
    def _valid_click_coord(v) -> bool:
        return type(v) is int and 0 <= v <= 63

    @staticmethod
    def _is_world_model_edit(call: dict) -> bool:
        cn = canonical(call.get("name", ""))
        if cn not in ("write_file", "edit_file", "edit_function"):
            return False
        path = str((call.get("input") or {}).get("path", ""))
        return path.replace("\\", "/").split("/")[-1] in ("world_model.py", "worldmodel.py")

    def _is_builder_owned_world_model_edit(self, call: dict) -> bool:
        return not self._mode_spec.actor_writes_wm and self._is_world_model_edit(call)

    def _world_model_edit_block_message(self, *, summary: bool) -> str:
        if self._mode_spec.wm_variant == "none":
            if summary:
                return (
                    "(blocked: this mode does not use executable world-model files. "
                    "Write level insights to notes/level_<N>_insights.md and keep "
                    "direct-reasoning observations in notes/actor_beliefs.md.)"
                )
            return (
                "(blocked: this mode does not use executable world-model files. "
                "Keep observations in notes/actor_beliefs.md and act from observed frames.)"
            )
        if summary:
            return (
                "(blocked: in this mode world_model.py is builder-owned. "
                "Write level insights to notes/level_<N>_insights.md and "
                "model-relevant observations to notes/world_model.md.)"
            )
        return (
            "(blocked: in this mode world_model.py is builder-owned. "
            "Write actor observations to notes/actor_beliefs.md or use the builder report.)"
        )

    @staticmethod
    def _is_planner_run(call: dict) -> bool:
        if canonical(call.get("name", "")) != "run_python":
            return False
        code = str((call.get("input") or {}).get("code", "")).strip()
        if not code:
            return False
        if "\n" in code:
            return "plan.py" in code and "run_path" in code
        try:
            parts = shlex.split(code)
        except ValueError:
            return False
        if parts and parts[0] in ("python", "python3"):
            parts = parts[1:]
        return bool(parts and parts[0].replace("\\", "/").split("/")[-1] == "plan.py")

    def _invoke_builder(self, reason: str, *, reserve_calls: int = 0) -> str:
        """Orchestrator mode: run the world-model builder subagent (it builds/refines
        world_model.py and returns a compact advisory report). The builder's LLM passes count
        toward the whole-game ceiling (`self.calls`) and are tracked separately for orchestration
        analysis. Returns advisory report text; the actor still decides what to do."""
        if self.builder is None:
            return "(invoke_builder unavailable — not in orchestrator mode)"
        remaining = self.max_calls - self.calls - max(0, reserve_calls)
        if remaining <= 0:
            return ("World-model builder skipped: no LLM-call budget remains after reserving "
                    f"{reserve_calls} actor call(s).")
        self.builder_invocations += 1
        try:
            report, btrace = self.builder.build(
                self.level,
                hint=reason,
                max_calls=remaining,
                available_actions=getattr(self, "_current_available_actions", None),
            )
        finally:
            self.calls += self.builder.calls  # account builder passes against the game ceiling
            self.builder.calls = 0
            self._merge_token_usage(self.builder.take_token_stats())
        self._last_builder_trace = btrace
        # Record this builder run with its trigger reason, tool trace, and report.
        self._turn_builder_runs.append({"reason": reason, "report": report, "trace": btrace})
        return ("World-model builder report (advisory — you decide the action):\n" + report)

    def _set_verbosity(self, args) -> str:
        """Agent-steered context control (the meta-tool): independent controls for what the
        harness inlines each turn — grid (full board text) and diff (exact, header summary, or off).
        Mutates self.show_grid / self.show_diff / self.diff_mode, which _frame_message reads. Either arg may be omitted
        (only the given one changes). The agent overrides the TYCHO_TEXT_GRID starting default per
        its read of the game (static game → grid off; busy game → both on)."""
        msgs = []
        if "grid" in args and args["grid"] is not None:
            v = str(args["grid"]).lower()
            if v not in ("on", "off"):
                return f"(set_verbosity: grid must be 'on' or 'off', got {args['grid']!r})"
            self.show_grid = v == "on"
            msgs.append(f"grid={v}")
        if "diff" in args and args["diff"] is not None:
            v = str(args["diff"]).lower()
            if v not in ("on", "summary", "off"):
                return (f"(set_verbosity: diff must be 'on', 'summary', or 'off', "
                        f"got {args['diff']!r})")
            self.diff_mode = v
            self.show_diff = v != "off"
            msgs.append(f"diff={v}")
        if not msgs:
            return "(set_verbosity: pass grid='on'|'off' and/or diff='on'|'summary'|'off')"
        return (f"verbosity updated ({', '.join(msgs)}). Now: full grid inlined="
                f"{self.show_grid}, diff mode={self.diff_mode}. The full grid and exact diff are always on "
                "disk / readable via run_python.")

    def _tools_with_available_actions(self, available: list[str]) -> list[dict]:
        """Constrain every commit_actions item to controls legal on the current frame.

        The turn header already exposes this set. Encoding the same fact in the tool schema prevents
        malformed free-form action strings from consuming another model call before validation.
        """
        if not available:
            return self._tools_spec
        specs = copy.deepcopy(self._tools_spec)
        for spec in specs:
            if canonical(spec.get("name", "")) == "commit_actions":
                item = spec["schema"]["properties"]["actions"]["items"]
                item["properties"]["action"]["enum"] = list(available)
                break
        return specs

    def _to_choice(self, args, available_actions) -> ActionChoice:
        by_name = {a.name: a for a in available_actions}
        act = by_name.get(str(args.get("action", "")).upper())
        if act is None:
            act = available_actions[0] if available_actions else GameAction.ACTION1
        if act == GameAction.ACTION6:
            # THE ONE translation point: the agent speaks (row, col); the engine's
            # ActionChoice needs x=col, y=row. Nowhere else is x/y agent-facing.
            rv, cv = args.get("row"), args.get("col")
            row = int(rv) if isinstance(rv, (int, float)) else 32
            col = int(cv) if isinstance(cv, (int, float)) else 32
            crow, ccol = max(0, min(63, row)), max(0, min(63, col))
            return ActionChoice(act, x=ccol, y=crow,
                                reasoning={"src": "commit_actions", "row": crow, "col": ccol})
        return ActionChoice(act, reasoning={"src": "commit_actions"})

    def _frame_message(
        self,
        grid,
        state,
        avail,
        frame_boundary: str | None,
        *,
        completed_commit: dict | None = None,
        image_attached: bool = False,
    ) -> str:
        gt = grid_text([list(map(int, row)) for row in grid])  # inline, space-separated
        ld = f"level_{self.level}"
        header = (
            f"=== Level {self.level}, turn {self.turn_in_level} "
            f"(state={state}; available actions={avail}) ===")
        # turn 0 has no within-level diff; later turns read the harness diff (capped). The turn-0
        # intro text is rendered from the explicit game/level/attempt boundary kind.
        if self.turn_in_level == 0:
            diff = ""
        else:
            diff = self.ws.read_file(
                f"{ld}/diff_{self.turn_in_level-1:03d}_{self.turn_in_level:03d}.txt", max_bytes=2500)
        # No-op feedback: the harness diff is the literal "no cells changed" when nothing moved;
        # the template surfaces that as an explicit one-liner (always, even with diff off) so the agent
        # doesn't keep firing a no-op action; the verbose cell-change list respects show_diff.
        no_op = bool(diff) and diff.strip().startswith("no cells changed")
        completed_observations = (
            list(completed_commit.get("observations") or [])
            if completed_commit else []
        )
        completed_sequence_length = (
            len(completed_observations)
            if len(completed_observations) > 1 else 0
        )
        prompt_diff = diff
        if diff and not no_op and getattr(self, "diff_mode", "on") == "summary":
            prompt_diff = diff.splitlines()[0]
        no_op_repeats = 0
        no_op_subject = None
        if diff and getattr(self, "_last_action", None):
            tally = getattr(self, "_noop_tally", None)
            if tally is None:
                tally = self._noop_tally = {}
            # A control that visibly changed the grid is not inert: forget its count. That holds
            # for every step of a sequence that just completed, not only its last one.
            for obs in completed_observations:
                if (obs.get("delta") or {}).get("changed"):
                    tally.pop(self._noop_key(obs.get("action"), obs.get("row"), obs.get("col")), None)
            key = self._noop_key(
                self._last_action, getattr(self, "_last_row", None), getattr(self, "_last_col", None))
            if no_op:
                tally[key] = tally.get(key, 0) + 1
                no_op_repeats = tally[key]
                no_op_subject = (
                    f"{key[1]} at (row={key[2]}, col={key[3]})" if len(key) == 4 else key[1])
            else:
                tally.pop(key, None)
        plan_hint = None
        if self._mode_spec.wm_variant != "none":
            plan_hint = self.ws.validated_plan_hint(
                grid,
                level=self.level,
                turn=self.turn_in_level,
                available=avail,
                # Builder-owned modes: the actor neither edits the model nor runs the planner.
                actor_can_replan=bool(getattr(self._mode_spec, "actor_writes_wm", True)),
            )
        # Assemble from actor.frame.j2 — the grid/diff/no-op/vision conditionals are {% if %} blocks
        # in the template now (were inline string-building here). turn-0 intro is handled in-template.
        return render_prompt(
            "actor.user", header=header, level=self.level, turn_in_level=self.turn_in_level,
            frame_boundary=frame_boundary, ld=ld, grid_text=gt,
            wm_variant=self._mode_spec.wm_variant,
            # Also in the builder-owned policies: there the template says that the builder has
            # not written a model yet instead of assuming a derived one.
            wm_is_seed=(
                frame_boundary == "level_start"
                and self._mode_spec.wm_variant != "none"
                and self._world_model_is_seed()
            ),
            show_grid=self.show_grid, show_diff=self.show_diff,
            image_attached=image_attached,
            png_saved=(self.ws.dir / ld / f"turn_{self.turn_in_level:03d}.png").is_file(),
            diff=prompt_diff, no_op=no_op, last_action=getattr(self, "_last_action", None),
            no_op_repeats=no_op_repeats, no_op_subject=no_op_subject,
            completed_sequence_length=completed_sequence_length,
            plan_hint=plan_hint,
            turn3=f"{self.turn_in_level:03d}")

    def _noop_key(self, action, row=None, col=None) -> tuple:
        """Key of the no-visible-change tally: a click is a different control per target cell."""
        name = str(action)
        if name == "ACTION6" and row is not None and col is not None:
            return (self.level, name, int(row), int(col))
        return (self.level, name)

    def _truncate_old_grids(self):
        """Bound context so long games don't overflow the model window (HTTP 400 /
        'input length exceeds maximum context'). Two heavy, accumulating payloads:
          - the 64x64 hex GRID text (~4KB) we inject each turn,
          - the rendered PNG IMAGE (~280 vision tokens each — invisible to a text-length
            check).
        Keep both only for the most recent `grid_keep` turns; elide older ones to a
        text breadcrumb (the frames stay on disk — the agent re-reads them by tool).
        Images are the dominant cost, so we elide by IMAGE recency, not text size."""
        # Plugin parts can be large request-body payloads. Strip them from EVERY turn but the
        # most recent, regardless of grid_keep (the grid is on disk + in the text channel).
        part_idx = [i for i, m in enumerate(self.history) if _has_plugin_part(m)]
        for i in part_idx[:-1]:
            _strip_plugin_parts(self.history[i])
        img_idx = [i for i, m in enumerate(self.history) if _has_image(m)]
        gk = int(self.grid_keep)
        for i in img_idx[:-gk] if len(img_idx) > gk else []:
            _strip_image(self.history[i])
        # also elide large hex-text frame/diff messages older than grid_keep
        big = [i for i, m in enumerate(self.history) if _is_elidable_text_block(m)]
        for i in big[:-gk] if len(big) > gk else []:
            _elide_text(self.history[i])
        self._truncate_old_reasoning()

    def _truncate_old_reasoning(self):
        """Bound replayable provider reasoning carried in the client transcript.

        Signed ``raw_reasoning`` blocks dominate the retained tokens of a long game; open-weight
        thinking text and opaque ``reasoning_items`` are also replayed on stateless calls. Keep
        either form only on the most recent ``reasoning_keep`` assistant turns. ``keep>=1`` preserves the
        active tool cycle's signature/item-ordering requirement.
        """
        keep = max(1, int(self.reasoning_keep))
        idx = [i for i, m in enumerate(self.history) if _has_reasoning(m)]
        for i in (idx[:-keep] if len(idx) > keep else []):
            _strip_reasoning(self.history[i])

    def _note_llm_reply(self, reply: dict) -> None:
        usage = reply_usage(reply)
        out = usage["tokens_out"]
        fresh_in = usage["tokens_in"]
        cache_read = usage["cache_read"]
        cache_write = usage["cache_write"]
        prompt_total = fresh_in + cache_read + cache_write
        self._last_prompt_tokens = prompt_total
        if (
            self._reasoning_chain_rollover_pending
            and (
                self.context_emergency_soft_tokens <= 0
                or prompt_total < self.context_emergency_soft_tokens
            )
        ):
            # The fresh full-history request fits comfortably; subsequent calls may extend its new
            # opaque chain until the soft limit is reached again.
            self._reasoning_chain_rollover_pending = False
        self._merge_token_usage(usage)
        self.token_stats["max_tokens_out"] = max(self.token_stats["max_tokens_out"], out)
        self.token_stats["max_prompt_tokens"] = max(
            int(self.token_stats.get("max_prompt_tokens") or 0),
            prompt_total,
        )
        if self._is_length_stop(reply):
            self.token_stats["length_stops"] += 1

    def _merge_token_usage(self, usage: dict[str, int]) -> None:
        for key in ("tokens_in", "tokens_out", "cache_read", "cache_write", "latency_ms"):
            self.token_stats[key] = int(self.token_stats.get(key, 0)) + int(usage.get(key, 0))

    @staticmethod
    def _is_length_stop(reply: dict) -> bool:
        stop = str(reply.get("stop") or "").lower()
        return "length" in stop or "max_token" in stop

    def _cache_mode_evict_if_needed(self):
        """Cache-preserving context mode.

        Keep text/tool history append-only so a prefix cache can reuse the stable prefix. Only
        heavy image/plugin payloads are evicted, and only in batches once the count crosses a
        threshold. That still causes an occasional re-prefill from the eviction point, but avoids
        the every-turn prefix mutation of truncate mode.
        """
        keep = max(0, self.cache_image_keep)
        threshold = max(keep + 1, keep * self.cache_image_evict_mult + 1)

        # Plugin parts can be large request-body payloads; keep at most the latest one even in
        # cache mode.
        part_idx = [i for i, m in enumerate(self.history) if _has_plugin_part(m)]
        for i in part_idx[:-1]:
            _strip_plugin_parts(self.history[i])

        img_idx = [i for i, m in enumerate(self.history) if _has_image(m)]
        if len(img_idx) >= threshold:
            for i in img_idx[:-keep] if keep else img_idx:
                _strip_image(self.history[i])

        # HARD CAP backstop: batched eviction fires only at `threshold` (which can exceed the server's
        # per-prompt image limit), so after it runs, force the surviving IMAGE PAYLOAD count down to
        # `cache_image_cap` by stripping the oldest image-bearing messages. Count payloads, not
        # messages: GAME_OVER and animation evidence can carry multiple PNGs in one user message.
        # Without this the request can exceed the endpoint's per-request image limit.
        cap = max(0, self.cache_image_cap)
        while _image_payload_count(self.history) > cap:
            stripped = False
            for m in self.history:
                if _has_media_payload(m):
                    _strip_image(m)
                    stripped = True
                    break
            if not stripped:
                break

        # HARD CAP for verbose text/tool round-trips: tool-call inputs plus tool outputs can
        # dominate the retained text of a long level. Keep the latest blocks intact as working memory; older details live on disk or can be
        # re-derived with tools, so replace them with breadcrumbs.
        text_cap = max(0, self.cache_text_keep)
        if text_cap > 0:
            big = [i for i, m in enumerate(self.history) if _is_elidable_text_block(m)]
            if len(big) > text_cap:
                for i in big[:len(big) - text_cap]:
                    _elide_text(self.history[i])

        # Provider reasoning payloads are not prefix-cache-stable and dominate long contexts. Evict
        # Anthropic raw_reasoning and GPT reasoning_items on the same policy in every context mode.
        self._truncate_old_reasoning()


def _is_heavy(p) -> bool:
    """A heavy attachment block on a user turn: rendered media or an observation-plugin part."""
    return (
        "image_png" in p
        or "video_jpeg_frames" in p
        or "video_gif" in p
        or p.get("type") in ("image_url", "video_url")
        or optional_channels.is_plugin_part(p)
    )


def _supports_animation_video(cfg) -> bool:
    """Use video only on served models/stacks where Tycho can send video_url parts."""

    return cfg.backend == "openai" and "qwen" in (cfg.model or "").lower()


def _has_plugin_part(m) -> bool:
    c = m.get("content")
    return isinstance(c, list) and any(optional_channels.is_plugin_part(p) for p in c)


def _strip_plugin_parts(m):
    """Drop ONLY the observation-plugin parts from a turn (keep its text + image). A breadcrumb
    isn't needed: the exact grid is on disk and in the text channel for that turn."""
    c = m.get("content")
    if isinstance(c, list):
        m["content"] = [p for p in c if not optional_channels.is_plugin_part(p)]


def _has_image(m) -> bool:
    c = m.get("content")
    if isinstance(c, list) and any(_is_heavy(p) for p in c):
        return True
    return any(r.get("image_png") is not None for r in m.get("results", []) or [])


def _has_media_payload(m) -> bool:
    c = m.get("content")
    if isinstance(c, list) and _content_media_payload_count(c) > 0:
        return True
    return any(r.get("image_png") is not None for r in m.get("results", []) or [])


def _image_payload_count(history: list[dict]) -> int:
    n = 0
    for m in history:
        c = m.get("content")
        if isinstance(c, list):
            n += _content_media_payload_count(c)
        n += sum(1 for r in m.get("results", []) or [] if r.get("image_png") is not None)
    return n


def _content_media_payload_count(parts: list[dict]) -> int:
    return sum(
        1 for p in parts
        if isinstance(p, dict) and (
            "image_png" in p
            or "video_jpeg_frames" in p
            or "video_gif" in p
            or p.get("type") in ("image_url", "video_url")
        )
    )


def _strip_image(m):
    """Drop the heavy attachment block(s) — PNG image and/or plugin parts —
    from an old turn, leaving a text breadcrumb. Never emit an empty text block because some
    provider content schemas reject it."""
    note = "[older frame image/grid dropped to bound context — read frames/turn_NNNN.png/.txt if needed]"
    c = m.get("content")
    if isinstance(c, list):
        kept = [p for p in c if not _is_heavy(p)]
        has_text = any(("text" in p and (p.get("text") or "").strip()) for p in kept)
        if not has_text:                       # only add the breadcrumb if no real text remains
            kept = [p for p in kept if (p.get("text") or "").strip() or "text" not in p]
            kept.append({"text": note})
        m["content"] = kept
    for r in m.get("results", []) or []:
        if r.get("image_png") is not None:
            r["image_png"] = None


def _has_reasoning(m) -> bool:
    return m.get("role") == "assistant" and bool(
        m.get("raw_reasoning") or m.get("reasoning_items")
    )


def _strip_reasoning(m):
    """Drop provider reasoning state from an OLD, closed assistant turn.

    Anthropic exposes signed ``raw_reasoning`` blocks; stateless GPT Responses exposes opaque
    ``reasoning_items``. Both are large replay payloads and follow the same recency policy. Keeping at
    least the current tool-use cycle preserves the provider's ordering/signature contract, while the
    visible transcript and durable workspace remain the agent's long-term memory.
    """
    m["raw_reasoning"] = None
    m["reasoning_items"] = None


def _msg_text_len(m) -> int:
    n = 0
    c = m.get("content")
    if isinstance(c, str):
        n += len(c)
    elif isinstance(c, list):
        n += sum(len(p.get("text", "")) for p in c)
    if m.get("results"):
        n += sum(len(str(r.get("output", ""))) for r in m["results"])
    if m.get("tool_calls"):
        for tc in m.get("tool_calls") or []:
            n += _nested_text_len(tc.get("input"))
    return n


def _is_elidable_text_block(m) -> bool:
    """Whether this message should count against TYCHO_TEXT_KEEP.

    Tool-heavy games accumulate many medium-sized code/output blocks, so this cannot be based
    only on a large per-message threshold. Any closed assistant/tool round-trip is eligible; user
    frame text still needs the larger frame threshold.
    """
    role = m.get("role")
    if role == "assistant" and m.get("tool_calls"):
        return _msg_text_len(m) > _ELIDE_TOOL_TEXT_TRIGGER
    if role == "tool" and m.get("results"):
        return _msg_text_len(m) > _ELIDE_TOOL_TEXT_TRIGGER
    if role == "user":
        return _msg_text_len(m) > _ELIDE_FRAME_TEXT_TRIGGER
    return False


def _elide_text(m):
    note = "[older frame/tool text elided to bound context — re-read workspace files or rerun tools if needed]"
    if isinstance(m.get("content"), str):
        m["content"] = note
    elif isinstance(m.get("content"), list):
        m["content"] = [p for p in m["content"] if "image_png" in p or p.get("type") == "image_url"] + [{"text": note}]
    elif m.get("results"):
        for r in m["results"]:
            if len(str(r.get("output", ""))) > _ELIDE_TOOL_TEXT_TRIGGER:
                r["output"] = note
    if m.get("tool_calls"):
        for tc in m.get("tool_calls") or []:
            if isinstance(tc.get("input"), dict):
                tc["input"] = _elide_long_strings(tc["input"], note)


def _nested_text_len(v) -> int:
    if isinstance(v, str):
        return len(v)
    if isinstance(v, dict):
        return sum(_nested_text_len(x) for x in v.values())
    if isinstance(v, list):
        return sum(_nested_text_len(x) for x in v)
    return 0


def _elide_long_strings(v, note: str):
    if isinstance(v, str):
        return note if len(v) > _ELIDE_TOOL_TEXT_TRIGGER else v
    if isinstance(v, dict):
        return {k: _elide_long_strings(x, note) for k, x in v.items()}
    if isinstance(v, list):
        return [_elide_long_strings(x, note) for x in v]
    return v


def build_agent() -> Agent:
    return TychoAgent()
