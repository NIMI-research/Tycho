"""Typed, validated runtime settings for the Tycho agent core.

Each setting is parsed and range-checked once at launch. Context retention, model-aware vision, and
orchestration have dedicated typed resolvers; this object owns the remaining agent-core settings.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, asdict


TRUTHY_STRINGS = frozenset({"1", "on", "true", "yes"})
FALSY_STRINGS = frozenset({"0", "off", "false", "no"})


def is_truthy(value) -> bool:
    """The repo's one bool convention: 1/on/true/yes, case-insensitive, surrounding space ignored."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in TRUTHY_STRINGS


def env_flag(name: str, default: bool = False) -> bool:
    """Read an on/off environment switch with the shared truthy convention."""
    v = os.environ.get(name)
    if v is None:
        return default
    return is_truthy(v)


def animation_numeric_text_enabled() -> bool:
    """Whether harness-computed animation verdicts are written into model-facing text.

    Off by default: the model is told that an action produced an animation, how many frames it
    has and where they are saved, and works out what happened itself. The classifier still runs
    (it selects which animations get a model-written summary and which keyframes are sent, and
    it backs `stop_on_eventful_transient`); only its labels and numeric statements are withheld.
    """
    return env_flag("TYCHO_ANIMATION_NUMERIC_TEXT")


def _envbool(name: str, default: bool = False) -> bool:
    """The repo's bool convention: truthy iff the value is one of 1/on/true/yes (case-insensitive).
    Matches every `os.environ.get(X, "") in ("1","on","true")` site (yes added — harmless superset)."""
    v = os.environ.get(name)
    if v is None:
        return default
    return v.lower() in TRUTHY_STRINGS


def _envint(name: str, default: int) -> int:
    """int(env or default). Empty string -> default (an explicitly-empty var means 'unset' here)."""
    v = os.environ.get(name, "")
    return int(v) if v.strip() else default


def _envfloat(name: str, default: float) -> float:
    """float(env or default). Empty string means unset, matching ``_envint``."""
    v = os.environ.get(name, "")
    return float(v) if v.strip() else default


@dataclass(frozen=True)
class TychoSettings:
    """Fully-resolved agent-core config for one run. Every field is parsed + range-checked at
    from_env(); read these instead of os.environ in agent.py. (Backend/serving knobs stay in
    llm_client; context/vision/mode have their own typed resolvers this composes with.)"""
    effort: str                  # TYCHO_EFFORT, falling back to LLM_EFFORT, then "medium"
    max_tool_steps: int          # ordinary calls/turn before a soft action reminder
    max_text_only_replies: int   # consecutive tool-less replies per decision before a forced action call; 0 = unlimited
    level_summary_max_rounds: int  # model replies available to one level-boundary consolidation
    trigger_interrupt_unguarded: bool  # trigger policy: a failed model check also stops none/sparse sequences
    auto_plan_record: bool       # the planner search in the edit feedback records the plan it finds
    commit_plan_reference: bool  # commit_actions accepts per-action repeat and a plan reference
    max_calls: int               # whole-game LLM-call ceiling
    max_inference_cost_per_game: float   # list-price cost in USD; 0 = disabled
    max_inference_cost_per_level: float  # list-price cost in USD; 0 = disabled
    max_tokens: int              # base output budget; Responses adds reasoning headroom
    retry_max_tokens: int        # retry max_tokens (0 = same)
    grid_keep: int               # turns of grid/image kept in context
    reasoning_keep: int          # replayable provider-reasoning turns kept (defaults to grid_keep)
    vision: bool                 # attach the current-frame PNG
    text_grid: str               # full | diff | none
    tool_flavor: str             # "" = auto from model; else claude|gemini|generic
    mode: str                    # TYCHO_MODE (validated against the MODES table by resolve_mode)
    edit_func: bool              # add edit_function to world-model actors (builders always have it)
    meta_reflect: bool           # dev-only terminal reflection callback
    agent_graph_json: str        # TYCHO_AGENT_GRAPH (declarative orchestration graph, JSON or "")
    log_io: bool                 # LLM_LOG == "1": capture per-call I/O
    animation_summary: bool      # summarize selected information-rich transition animations
    animation_summary_video: bool
    animation_summary_video_format: str
    animation_summary_max_per_level: int
    animation_evidence_keep_per_level: int
    animation_summary_max_keyframes: int
    animation_summary_include_game_over: bool
    animation_summary_max_tokens: int

    # ---- derived (not env): the two text-grid toggles _frame_message reads ----
    @property
    def show_grid(self) -> bool:
        return self.text_grid == "full"

    @property
    def show_diff(self) -> bool:
        return self.text_grid in ("full", "diff")

    @classmethod
    def from_env(cls) -> "TychoSettings":
        """Resolve + VALIDATE the agent-core config from the environment. Parsing errors / out-of-range
        values raise HERE (launch), not mid-run. Mirrors the exact defaults of the pre-migration inline
        reads in agent.py."""
        grid_keep = _envint("TYCHO_GRID_KEEP", 3)
        text_grid = os.environ.get("TYCHO_TEXT_GRID", "full").lower()
        if text_grid not in ("full", "diff", "none"):
            raise ValueError(f"TYCHO_TEXT_GRID={text_grid!r} not in full|diff|none")
        mode = os.environ.get("TYCHO_MODE", "single").lower()
        s = cls(
            effort=os.environ.get("TYCHO_EFFORT", os.environ.get("LLM_EFFORT", "medium")),
            max_tool_steps=_envint("TYCHO_MAX_TOOL_STEPS", 25),
            max_text_only_replies=_envint("TYCHO_MAX_TEXT_ONLY_REPLIES", 8),
            level_summary_max_rounds=_envint("TYCHO_LEVEL_SUMMARY_MAX_ROUNDS", 3),
            trigger_interrupt_unguarded=_envbool("TYCHO_TRIGGER_INTERRUPT_UNGUARDED"),
            auto_plan_record=_envbool("TYCHO_AUTO_PLAN_RECORD", default=True),
            commit_plan_reference=_envbool("TYCHO_COMMIT_PLAN_REFERENCE", default=True),
            max_calls=_envint("TYCHO_MAX_LLM_CALLS", 1100),
            max_inference_cost_per_game=_envfloat("TYCHO_MAX_INFERENCE_COST_PER_GAME", 0.0),
            max_inference_cost_per_level=_envfloat("TYCHO_MAX_INFERENCE_COST_PER_LEVEL", 0.0),
            max_tokens=_envint("TYCHO_MAX_TOKENS", 24000),
            retry_max_tokens=_envint("TYCHO_MAX_TOKENS_RETRY", 0),
            grid_keep=grid_keep,
            reasoning_keep=_envint("TYCHO_REASONING_KEEP", grid_keep),
            vision=_envbool("TYCHO_VISION", default=True),  # default "1"
            text_grid=text_grid,
            tool_flavor=os.environ.get("TYCHO_TOOL_FLAVOR", "") or "",
            mode=mode,
            edit_func=_envbool("TYCHO_EDIT_FUNC"),
            meta_reflect=_envbool("TYCHO_META_REFLECT"),
            agent_graph_json=os.environ.get("TYCHO_AGENT_GRAPH", ""),
            log_io=os.environ.get("LLM_LOG") == "1",
            animation_summary=_envbool("TYCHO_ANIMATION_SUMMARY", default=True),
            animation_summary_video=_envbool("TYCHO_ANIMATION_SUMMARY_VIDEO", default=True),
            animation_summary_video_format=os.environ.get("TYCHO_ANIMATION_SUMMARY_VIDEO_FORMAT", "images").lower(),
            animation_summary_max_per_level=_envint("TYCHO_ANIMATION_SUMMARY_MAX_PER_LEVEL", 5),
            animation_evidence_keep_per_level=_envint("TYCHO_ANIMATION_EVIDENCE_KEEP_PER_LEVEL", 50),
            animation_summary_max_keyframes=_envint("TYCHO_ANIMATION_SUMMARY_MAX_KEYFRAMES", 6),
            animation_summary_include_game_over=_envbool("TYCHO_ANIMATION_SUMMARY_INCLUDE_GAME_OVER", default=True),
            animation_summary_max_tokens=_envint("TYCHO_ANIMATION_SUMMARY_MAX_TOKENS", 700),
        )
        s._validate()
        return s

    def _validate(self) -> None:
        for f in (
            "max_tool_steps",
            "max_text_only_replies",
            "max_calls",
            "max_tokens",
            "grid_keep",
            "reasoning_keep",
        ):
            if getattr(self, f) < 0:
                raise ValueError(f"TychoSettings.{f} must be >= 0, got {getattr(self, f)}")
        for f in ("max_inference_cost_per_game", "max_inference_cost_per_level"):
            if getattr(self, f) < 0:
                raise ValueError(f"TychoSettings.{f} must be >= 0, got {getattr(self, f)}")
        if self.max_tool_steps < 1:
            raise ValueError(f"max_tool_steps must be >= 1, got {self.max_tool_steps}")
        if self.level_summary_max_rounds < 1:
            raise ValueError(
                "level_summary_max_rounds must be >= 1, got "
                f"{self.level_summary_max_rounds}"
            )
        if self.animation_summary_max_per_level < 0:
            raise ValueError("animation_summary_max_per_level must be >= 0")
        if self.animation_evidence_keep_per_level < 0:
            raise ValueError("animation_evidence_keep_per_level must be >= 0")
        if self.animation_summary_max_keyframes < 2:
            raise ValueError("animation_summary_max_keyframes must be >= 2")
        if self.animation_summary_max_tokens < 1:
            raise ValueError("animation_summary_max_tokens must be >= 1")
        if self.animation_summary_video_format not in ("images", "jpeg_frames", "gif"):
            raise ValueError("animation_summary_video_format must be images|jpeg_frames|gif")

    def resolved(self) -> dict:
        return asdict(self)
