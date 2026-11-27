"""Tycho base tools — the file-system + compute primitives an LLM agent is trained on,
scoped to a GameWorkspace, plus the world-action and zoom tools. No experiment/explore/
plan scaffolding — the agent decides its own flow.

MODEL-SPECIFIC TOOL NAMES: models are post-trained on particular tool names, for example
Claude-Code names (Read/Write/Edit/Bash) or Gemini-CLI names
(read_file/write_file/run_shell_command). We expose the native names per model but map
them to ONE internal executor — names are just labels, behavior is identical. Pick the
naming with tool_specs(flavor=...).

`commit_actions` is handled by the agent (validates a guarded action sequence); the rest run
in ToolExecutor. Grids everywhere are SPACE-SEPARATED single chars (one token/cell).
"""
from __future__ import annotations

# the WM-feedback probe is a PYTHON SCRIPT (run in the workspace), not an LLM prompt — it lives in
# tycho/workspace/templates/ alongside the other seeded code (see wm_templates._load_template).

import ast
import copy
import os
import re
import time
from pathlib import Path

from tycho.config.settings import animation_numeric_text_enabled, env_flag
from tycho.workspace.sandbox import PythonSandbox, container_memory_limit_text


def _clip_ends(s: str, cap: int) -> str:
    """Flood guard that NEVER drops the head. A full 64x64 grid print is ~13 KB and the agent
    reads it top-down, so a tail clip ([-N:]) cut row 0. Below `cap`, return verbatim; above it,
    keep head + tail (3:1) with an explicit middle marker, so nothing is silently lost and a
    runaway loop still can't flood context. cap counts characters."""
    s = s or ""
    if len(s) <= cap:
        return s
    head = (cap * 3) // 4
    tail = cap - head
    return s[:head] + f"\n… [+{len(s) - cap} chars elided] …\n" + s[-tail:]

# Run after a world_model.py edit (in the workspace dir). Two-part, kept TIGHT + actionable:
#   1. verify vs every observed transition (changing-transition accuracy is the headline —
#      exact-frame accuracy is vacuous on static games where most frames are no-ops);
#   2. IF the model verifies, try to plan to the goal so the agent learns immediately whether
#      the goal is reachable from here. If not reachable (within a node budget) it may mean
#      the model/goal is wrong OR a state-changing move (undo/reset/a different branch) is
#      needed first — we say so rather than leave the agent guessing.
# VERIFY-ONLY on the prediction side (no per-action next-grid dump): meaningless for click games
# (ACTION6 = 4096 targets). For a hypothetical next grid the agent calls world_model.transition +
# render in run_python directly. Self-contained; prints the import/run error if the model doesn't load.
_WM_FEEDBACK_PROBE = (Path(__file__).resolve().parent / "templates" / "wm_feedback_probe.py.tmpl").read_text()

# Outer wall-clock limit of the post-edit feedback probe. It has to hold verification plus a full
# automatic planner search (TYCHO_AUTO_PLAN_TIMEOUT_S) with margin; the probe additionally caps the
# planner at whatever is left of this budget, so the verification report is returned either way.
WM_FEEDBACK_TIMEOUT_S = 60


def auto_plan_settings() -> dict[str, str]:
    """Limits of the planner search that runs automatically after a world_model.py edit.

    Read on the harness side and passed into the probe, because the sandbox does not inherit the
    harness environment."""
    return {
        "TYCHO_AUTO_PLAN_METHOD": os.environ.get("TYCHO_AUTO_PLAN_METHOD", "astar"),
        "TYCHO_AUTO_PLAN_MAX_NODES": os.environ.get("TYCHO_AUTO_PLAN_MAX_NODES", "50000"),
        "TYCHO_AUTO_PLAN_TIMEOUT_S": os.environ.get("TYCHO_AUTO_PLAN_TIMEOUT_S", "30"),
        # Whether a plan that search finds is replayed and recorded in notes/validated_plan.json.
        "TYCHO_AUTO_PLAN_RECORD": "1" if env_flag("TYCHO_AUTO_PLAN_RECORD", True) else "0",
    }


# Stated in both run_python descriptions. The figure is the sandbox's own constant; only the
# container runtimes enforce it.
_RUN_PYTHON_MEMORY_NOTE = (
    f"In the container sandbox a call is limited to {container_memory_limit_text()} of memory; "
    "a process that exceeds it is killed without a traceback (exit status 137). "
)

# Conventional ARC-AGI-3 action semantics (docs.arcprize.org/actions). A HINT — some
# games rebind actions, so the agent must verify by observing effects.
ACTION_HINT = (
    "RESET is always available to restart the current level/attempt as an API recovery control, "
    "not a learned game mechanic. Game-action convention (VERIFY per game — some games differ): "
    "ACTION1-ACTION4 often behave like "
    "directions (ACTION1=up, ACTION2=down, ACTION3=left, ACTION4=right), ACTION5 often behaves "
    "like interact/select, ACTION6=click a cell at (row,col) in 0-63, and ACTION7 is commonly "
    "intended as undo but may still be game-specific. "
    "The current turn header lists the valid controls: RESET plus the frame-declared game actions."
)

# Internal canonical tool names -> per-flavor display names. The executor keys off the
# canonical name; the model sees the flavored name.
_FLAVOR_NAMES = {
    # Model-native names for the file ops (models are post-trained on these). run_python
    # is named run_python EVERYWHERE — it runs Python, not a shell; the trained shell names
    # (Bash/run_shell_command) would wrongly suggest arbitrary shell + setup.
    "claude": {  # Claude Code names
        "read_file": "Read", "write_file": "Write", "edit_file": "Edit", "ls": "Glob",
        "run_python": "run_python", "set_verbosity": "set_verbosity",
        "edit_function": "edit_function",
        "invoke_builder": "invoke_builder", "commit_actions": "commit_actions"},
    "gemini": {  # Gemini CLI names
        "read_file": "read_file", "write_file": "write_file", "edit_file": "replace",
        "ls": "list_directory",
        "run_python": "run_python", "set_verbosity": "set_verbosity",
        "edit_function": "edit_function",
        "invoke_builder": "invoke_builder", "commit_actions": "commit_actions"},
    "generic": {  # default / JSON-fallback
        "read_file": "read_file", "write_file": "write_file", "edit_file": "edit_file", "ls": "ls",
        "run_python": "run_python", "set_verbosity": "set_verbosity",
        "edit_function": "edit_function",
        "invoke_builder": "invoke_builder", "commit_actions": "commit_actions"},
}

_CANON = {  # reverse map: any display name -> canonical, for the executor
    name: canon for flavor in _FLAVOR_NAMES.values() for canon, name in flavor.items()}
# Read old traces/test fixtures during the migration, but never expose the singular tool to models.
_CANON["take_action"] = "commit_actions"


def canonical(name: str) -> str:
    return _CANON.get(name, name)


# The commit_actions example. A mode without an executable world model does not offer the
# world_model guard, so its example uses a guard it does offer.
_COMMIT_EXAMPLE = (
    '{"actions":[{"action":"ACTION4"},{"action":"ACTION4"}],"guard":{"type":"world_model"}}'
)
_COMMIT_EXAMPLE_NO_MODEL = (
    '{"actions":[{"action":"ACTION4"},{"action":"ACTION4"}],"guard":{"type":"none"}}'
)

_DESCRIPTIONS = {
    "ls": "List a directory in the workspace (default '.').",
    "read_file": "Read a file in the workspace.",
    "write_file": "Write (or overwrite) a file in the workspace.",
    "edit_file": "Edit a file by replacing an exact string. Args: path, old (exact text to "
                 "find — must be unique in the file), new (replacement). For small whole-file "
                 "changes, write_file is fine; use this for targeted edits.",
    "edit_function": "Replace ONE top-level Python function by NAME (the function-granular "
                     "editor). Args: path (a .py file, usually world_model.py), name (the "
                     "function to replace, e.g. \"transition\"), code (the FULL new definition: "
                     "exactly one `def <name>(...):` block, decorators ok, nothing else — no "
                     "imports/constants/other defs). Preferred over edit_file for iterating on "
                     "world_model.py: you send only the function that changed (cheap, no "
                     "string-matching), e.g. tighten transition() or outcome() without "
                     "re-emitting the whole file. The candidate is syntax-checked before "
                     "writing; if `name` doesn't exist yet it is APPENDED. For module-level "
                     "imports/constants, or non-Python files, use write_file/edit_file.",
    "run_python": "Run Python in the workspace and return its stdout. PRE-LOADED for you: "
                  "`grid` (the current frame as a numpy int16 array, shape HxW) and `np` "
                  "(numpy), with numpy printing set to never ellipsize arrays. Tool output has a "
                  "16k flood cap, so query slices or write/read a file for larger dumps. "
                  "So `print(grid[20:25, 25:35])` "
                  "shows that exact sub-region, `print(grid)` shows the whole board, and you "
                  "can run any numpy analysis (np.argwhere(grid==5), np.unique(grid), masks, …). "
                  "Use 2-D indexing grid[r0:r1, c0:c1] (NOT grid[r0:r1][c0:c1]). Also preloaded: "
                  "`wmlib`; `wmlib.frames()` returns current-attempt dict {(level, turn): grid}; "
                  "`wmlib.transition_index(last=N)` returns compact action/change metadata; and "
                  "`wmlib.transitions()` returns exact {level, turn, prev, next, action, row, col} "
                  "records with full grids. Inspect the compact index before printing exact records. "
                  "After RESET, `wmlib.attempts()` lists prior attempt metadata; pass an "
                  "attempt's `root` to frames()/transitions()/animation_index() to inspect it; pass "
                  "the same root to animation_grids() when loading an archived event. `wmlib.death_events()` "
                  "returns a list of API GAME_OVER event dicts; `wmlib.terminal_events()` returns a "
                  "dict {level: solved-terminal event}. `wmlib.animation_index(level=..., turn=..., last=N)` "
                  "lists compact metadata plus an exact CPU `numeric_summary` (per-frame deltas, "
                  "transient bbox, return-to-start, and peak value changes), "
                  "and `wmlib.animation_grids(event_or_dir, keyframes=True/False, indices=[...])` loads "
                  "only the animation frames you need. `wmlib.segment(grid)` / `wmlib.segment_summary(grid)` give compact "
                  "connected-component metadata, including exact row-run shape inside each bbox; "
                  "`wmlib.diff_text(prev, next)` gives a compact lossless cell diff without writing "
                  "custom NumPy grouping code (it takes no other arguments). "
                  "Pass include_cells=True to `wmlib.segment` only when you need exact cells. Saved turn_*.txt files include row/column labels "
                  "and are not np.loadtxt-compatible; use `wmlib.frames()` for prior grids. "
                  "Each run_python call is a fresh process; in-memory variables/functions do not persist, "
                  "but workspace files do. You may create reusable Python helper modules with write_file "
                  "and import them in later calls. cwd is the workspace root, so `import helper` and "
                  "`import world_model` work normally. Default timeout is 15s. For a bounded planner "
                  "or exhaustive analysis, optionally pass `timeout_s` up to 300; prefer the default "
                  "for ordinary inspection. " + _RUN_PYTHON_MEMORY_NOTE
                  + "Pass the Python source as `code`.",
    "set_verbosity": "Control how much frame detail the harness inlines each turn, to manage "
                     "your context budget — you decide based on the game. grid: 'on' inlines the "
                     "full grid text every turn; 'off' does not. diff: 'on' inlines the exact "
                     "cell changes; 'summary' inlines only their deterministic count + bounding-box "
                     "header; 'off' does not inline them. The current state is shown in each turn's frame "
                     "header (the starting defaults depend on configuration). E.g. a mostly-static "
                     "game → grid='off' (the diff alone is enough); a busy game → keep both on; "
                     "minimal → both off. The full grid is ALWAYS on disk and readable via "
                     "run_python regardless. Pass either or both args; persists until changed.",
    "invoke_builder": "Hand off to the WORLD-MODEL BUILDER subagent: a focused helper whose only "
                      "job is to construct/refine world_model.py from the transitions observed so "
                      "far and report back (it does NOT take game actions). Call this once you "
                      "have a hypothesis about the mechanics, or after enough exploration that the "
                      "dynamics are learnable — you do not write world_model.py yourself in this "
                      "mode. It returns a compact report (confidence, verify accuracy, a "
                      "recommended next action + subgoal, or 'no model yet'). The report is "
                      "ADVISORY — you decide the action; discount low confidence; if it says no "
                      "model yet, keep exploring. Optional arg `reason`: why you're invoking (what "
                      "you want modeled).",
    "commit_actions": "Commit one or more environment controls. The harness executes them in order "
                      "without another model call until the sequence ends or its guard stops it. "
                      "Each item has action and, for ACTION6, integer row and col (0-63). Choose "
                      "exactly one guard: world_model compares each observed result "
                      "with the current executable Moore-machine prediction; sparse requires a "
                      "non-empty expect=[{row,col,value},...] on every action item and compares "
                      "those post-action pixels (expect belongs on the action, not the guard); "
                      "none executes open-loop. The optional "
                      "stop_on_eventful_transient flag also stops when numeric animation evidence is "
                      "classified as eventful. Every executed item is a scored environment action. "
                      "RESET must be committed alone. Other tool calls in the same reply run "
                      "BEFORE the committed actions, so a call that reads the resulting state "
                      "belongs in a later reply. Example: " + _COMMIT_EXAMPLE + ".",
}

# Appended to "none executes open-loop." when the harness itself fires the world-model builder
# (trigger policy). A failed model check ends a queued sequence only under the world_model guard;
# under the other guards the sequence runs on and the builder runs once after it.
_COMMIT_OPEN_LOOP_SENTENCE = "none executes open-loop."
_COMMIT_BUILDER_TRIGGER_NOTE = (
    " In this mode the harness also checks the builder's world model after every executed "
    "action. Under none or sparse a failed check does not interrupt the sequence: the builder "
    "runs once after it, and the sequence result names the action after which the check failed. "
    "Under world_model a failed check ends the sequence even when the guard's own comparison "
    "passed (stop=trigger_world_model_mismatch); commit the remaining actions again if they "
    "still apply."
)
# The two shorthand forms of a commitment (TYCHO_COMMIT_PLAN_REFERENCE). Each sentence is added
# to the description only where the schema offers the field.
_COMMIT_ITEM_SENTENCE = "Each item has action and, for ACTION6, integer row and col (0-63)."
_COMMIT_REPEAT_NOTE = (
    " An item may also carry repeat (1-{maximum}) to execute its action that many times; each "
    "repetition is scored and guarded as a separate action, and repeat cannot be combined with "
    "expect."
)
_COMMIT_SCORED_SENTENCE = "Every executed item is a scored environment action."
_COMMIT_PLAN_NOTE = (
    "Instead of actions you may pass plan, which commits the remaining actions of the validated "
    "plan recorded in notes/validated_plan.json from its current position (all of them, or the "
    "next N with {\"count\":N}) under guard world_model or none, e.g. "
    "{\"plan\":{},\"guard\":{\"type\":\"world_model\"}}; give exactly one of actions and plan and "
    "leave the other out or null. The call is rejected and nothing is executed unless that plan "
    "is still current: world_model.py unchanged since it was validated, and the actions "
    "executed and frames observed since its start matching it. "
)
# The earlier behaviour (TYCHO_TRIGGER_INTERRUPT_UNGUARDED): the failed check ends the sequence
# under every guard.
_COMMIT_BUILDER_TRIGGER_NOTE_INTERRUPT = (
    " In this mode the harness also checks the builder's world model after every executed "
    "action: when that check fails, the builder runs and the rest of the sequence is not "
    "executed under any guard, none included (stop=trigger_world_model_mismatch); commit the "
    "remaining actions again if they still apply."
)

_RUN_PYTHON_NO_WM_DESCRIPTION = (
    "Run Python in the workspace and return its stdout. PRE-LOADED for you: `grid` "
    "(the current frame as a numpy int16 array, shape HxW) and `np` (numpy), with "
    "numpy printing set to never ellipsize arrays. Tool output has a 16k flood cap, "
    "so query slices or write/read a file for larger dumps. So `print(grid[20:25, 25:35])` shows that exact "
    "sub-region, `print(grid)` shows the whole board, and you can run any numpy "
    "analysis (np.argwhere(grid==5), np.unique(grid), masks, …). Use 2-D indexing "
    "grid[r0:r1, c0:c1] (NOT grid[r0:r1][c0:c1]). cwd is the workspace root. `wmlib` "
    "is available for observed-frame inspection: `wmlib.frames()` returns the current-attempt "
    "dict {(level, turn): grid}; `wmlib.transition_index(last=N)` returns compact action/change "
    "metadata; and `wmlib.transitions()` returns exact {level, turn, prev, next, action, row, col} "
    "records with full grids. Inspect the compact index before printing exact records. "
    "After RESET, `wmlib.attempts()` lists prior attempt metadata; pass an attempt's `root` to "
    "frames()/transitions()/animation_index() to inspect it, and to animation_grids() when loading "
    "an archived event. `wmlib.death_events()` returns a list of API GAME_OVER "
    "event dicts. `wmlib.terminal_events()` returns a dict {level: solved-terminal event}. "
    "`wmlib.animation_index(level=..., turn=..., last=N)` lists compact metadata plus an exact "
    "CPU `numeric_summary` (per-frame deltas, transient bbox, return-to-start, and peak value changes). "
    "`wmlib.animation_grids(event_or_dir, keyframes=True/False, indices=[...])` loads only the animation frames you need. "
    "`wmlib.segment(grid)` / `wmlib.segment_summary(grid)` give compact connected-component metadata, "
    "including exact row-run shape inside each bbox; `wmlib.diff_text(prev, next)` gives a compact "
    "lossless cell diff without custom NumPy grouping code (it takes no other arguments); pass include_cells=True to `wmlib.segment` only when you need exact cells. "
    "Saved turn_*.txt files include row/column labels and are not np.loadtxt-compatible; "
    "use `wmlib.frames()` for prior grids. Each run_python call is a fresh process; in-memory "
    "variables/functions do not persist, but workspace files do. You may create reusable Python "
    "analysis helper modules with write_file and import them in later calls. "
    "Default timeout is 15s. For bounded analysis, optionally pass `timeout_s` up to 300; "
    "prefer the default for ordinary inspection. " + _RUN_PYTHON_MEMORY_NOTE
    + "Pass the Python source as `code`."
)

_SCHEMAS = {
    "ls": {"type": "object", "properties": {"path": {"type": "string"}}},
    "read_file": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    "write_file": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
    "edit_file": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]},
    "edit_function": {"type": "object", "properties": {"path": {"type": "string"}, "name": {"type": "string"}, "code": {"type": "string"}}, "required": ["path", "name", "code"]},
    "run_python": {"type": "object", "properties": {
        "code": {"type": "string"},
        "timeout_s": {"type": "integer", "minimum": 1, "maximum": 300},
    }, "required": ["code"]},
    "set_verbosity": {"type": "object", "properties": {
                      "grid": {"type": "string", "enum": ["on", "off"]},
                      "diff": {"type": "string", "enum": ["on", "summary", "off"]}}},
    "invoke_builder": {"type": "object", "properties": {"reason": {"type": "string"}}},
    "commit_actions": {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string"},
                        "row": {"type": "integer", "minimum": 0, "maximum": 63},
                        "col": {"type": "integer", "minimum": 0, "maximum": 63},
                        "expect": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "row": {"type": "integer", "minimum": 0, "maximum": 63},
                                    "col": {"type": "integer", "minimum": 0, "maximum": 63},
                                    "value": {"type": "integer", "minimum": 0, "maximum": 15},
                                },
                                "required": ["row", "col", "value"],
                            },
                        },
                    },
                    "required": ["action"],
                },
            },
            "guard": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["world_model", "sparse", "none"],
                    },
                    "stop_on_eventful_transient": {"type": "boolean"},
                },
                "required": ["type"],
            },
        },
        "required": ["actions", "guard"],
    },
}

_ORDER = ["ls", "read_file", "write_file", "edit_file", "run_python", "set_verbosity", "commit_actions"]


def tool_specs(flavor: str = "generic", include_builder: bool = False,
               include_edit_func: bool = False, world_model_enabled: bool = True,
               include_actions: bool = True,
               include_set_verbosity: bool = True,
               harness_fires_builder: bool = False,
               trigger_interrupt_unguarded: bool = False,
               commit_repeat_max: int = 0,
               commit_plan: bool = False) -> list[dict]:
    """Build a model-flavored tool surface.

    ``include_builder`` adds the actor-only builder handoff, ``include_edit_func`` adds the
    function-granular Python editor, and ``include_set_verbosity`` controls the actor's persistent
    frame-display setting. Builders use the editor but omit verbosity and environment actions.
    ``harness_fires_builder`` states in the ``commit_actions`` description what a failed automatic
    model check does to a queued sequence (trigger policy); ``trigger_interrupt_unguarded`` selects
    the wording of the earlier behaviour, in which it ends the sequence under every guard.
    ``commit_repeat_max`` (0 = not offered) adds the per-action ``repeat`` count to
    ``commit_actions``; ``commit_plan`` adds the top-level ``plan`` reference to the recorded
    validated plan and makes ``actions`` optional, since exactly one of the two is given.
    """
    names = _FLAVOR_NAMES.get(flavor, _FLAVOR_NAMES["generic"])
    order = [c for c in _ORDER if include_actions or c != "commit_actions"]
    if not include_set_verbosity and "set_verbosity" in order:
        order.remove("set_verbosity")
    if include_edit_func:
        order.insert(order.index("edit_file") + 1, "edit_function")
    if include_builder:
        if not include_actions:
            raise ValueError("include_builder requires include_actions so the actor can still act")
        order.insert(order.index("commit_actions"), "invoke_builder")
    out = []
    for c in order:
        if c == "run_python" and not world_model_enabled:
            desc = _RUN_PYTHON_NO_WM_DESCRIPTION
        else:
            desc = _DESCRIPTIONS[c]
        if c == "commit_actions" and not world_model_enabled:
            desc = desc.replace(
                "world_model compares each observed result with the current executable "
                "Moore-machine prediction; ",
                "",
            )
        if c == "commit_actions" and harness_fires_builder:
            trigger_note = (
                _COMMIT_BUILDER_TRIGGER_NOTE_INTERRUPT if trigger_interrupt_unguarded
                else _COMMIT_BUILDER_TRIGGER_NOTE)
            desc = desc.replace(
                _COMMIT_OPEN_LOOP_SENTENCE, _COMMIT_OPEN_LOOP_SENTENCE + trigger_note)
        schema = copy.deepcopy(_SCHEMAS[c])
        if c == "commit_actions" and commit_repeat_max > 0:
            schema["properties"]["actions"]["items"]["properties"]["repeat"] = {
                "type": "integer", "minimum": 1, "maximum": int(commit_repeat_max)}
            desc = desc.replace(
                _COMMIT_ITEM_SENTENCE,
                _COMMIT_ITEM_SENTENCE
                + _COMMIT_REPEAT_NOTE.format(maximum=int(commit_repeat_max)),
            )
        if c == "commit_actions" and commit_plan:
            properties = schema["properties"]
            schema["properties"] = {
                "actions": properties["actions"],
                "plan": {
                    "type": "object",
                    "properties": {"count": {"type": "integer", "minimum": 1}},
                },
                "guard": properties["guard"],
            }
            # Exactly one of actions and plan is given; validation enforces it.
            schema["required"] = ["guard"]
            desc = desc.replace(_COMMIT_SCORED_SENTENCE, _COMMIT_PLAN_NOTE + _COMMIT_SCORED_SENTENCE)
        if c == "commit_actions":
            guard_types = schema["properties"]["guard"]["properties"]["type"]["enum"]
            if not world_model_enabled:
                guard_types.remove("world_model")
                desc = desc.replace(
                    "world_model compares each observed result with the current executable "
                    "Moore-machine prediction; ",
                    "",
                ).replace(_COMMIT_EXAMPLE, _COMMIT_EXAMPLE_NO_MODEL)
        if not animation_numeric_text_enabled():
            desc = _without_animation_numeric_text(desc)
        out.append({"name": names[c], "description": desc, "schema": schema})
    return out


# What `wmlib.animation_index` is said to return when harness animation verdicts are withheld.
_ANIMATION_INDEX_NUMERIC = (
    "compact metadata plus an exact CPU `numeric_summary` (per-frame deltas, transient bbox, "
    "return-to-start, and peak value changes)"
)
_ANIMATION_INDEX_PLAIN = "the saved animation events (action, frame count, directory)"


def _without_animation_numeric_text(description: str) -> str:
    """Tool description for a run that does not record harness animation verdicts."""
    return description.replace(_ANIMATION_INDEX_NUMERIC, _ANIMATION_INDEX_PLAIN)


# back-compat default (generic names, used where no flavor is chosen)
TOOL_SPECS = tool_specs("generic")


class ToolExecutor:
    """Executes non-action tools against a workspace. Keys off CANONICAL tool names, so
    it works regardless of the per-model display flavor. commit_actions is intercepted by
    the agent. Grid inspection is via run_python (`grid`/`np` are pre-loaded) — no bespoke
    zoom tool needed."""

    def __init__(
        self,
        workspace,
        wm_feedback_enabled: bool = True,
        python_sandbox: PythonSandbox | None = None,
    ):
        self.ws = workspace
        self.wm_feedback_enabled = wm_feedback_enabled
        self._python_sandbox = python_sandbox
        self.cur_grid = None  # kept for back-compat (agent sets it); no longer used by a tool
        self.available = []   # the agent sets this each turn (for world-model auto-feedback)
        self.last_duration_ms = 0

    def execute(self, name: str, args: dict) -> str:
        """Execute one tool and keep host filesystem locations out of model-visible output."""
        started = time.perf_counter()
        try:
            output = self._execute(name, args)
        except Exception as e:
            output = f"(tool {name} error: {type(e).__name__}: {e})"
        finally:
            self.last_duration_ms = round((time.perf_counter() - started) * 1000)
        return self._portable_output(output)

    def _execute(self, name: str, args: dict) -> str:
        c = canonical(name)
        if c == "ls":
            return self.ws.ls(args.get("path") or ".")
        if c == "read_file":
            return self.ws.read_file(args["path"])
        if c == "write_file":
            # A call without `content` used to write an empty file over the existing one.
            if args.get("content") is None:
                return self._missing_argument(
                    name, "content", "pass an empty string to write an empty file")
            before_ast = self._wm_ast(args["path"])
            out = self.ws.write_file(args["path"], args["content"])
            return out + self._wm_feedback(args["path"], before_ast)
        if c == "edit_file":
            # A call without `new` used to count as new="" and delete the matched text.
            if args.get("new") is None:
                return self._missing_argument(
                    name, "new", "pass an empty string to delete the matched text")
            before_ast = self._wm_ast(args["path"])
            out = self.ws.edit_file(args["path"], args.get("old", ""), args["new"])
            # only auto-verify on a SUCCESSFUL edit (the helper returns "(edit failed…")
            return out + (self._wm_feedback(args["path"], before_ast) if out.startswith("edited") else "")
        if c == "edit_function":
            if args.get("code") is None:
                return self._missing_argument(
                    name, "code", "pass the full new definition of the function")
            before_ast = self._wm_ast(args["path"])
            out = self.ws.edit_function(args["path"], args.get("name", ""), args["code"])
            # auto-verify only on a SUCCESSFUL splice/append (failures start with "(edit_function:")
            return out + (self._wm_feedback(args["path"], before_ast) if out.startswith("edit_function:") and
                          ("replaced" in out or "APPENDED" in out) else "")
        if c == "run_python":
            timeout = args.get("timeout_s", 15)
            if type(timeout) is not int:
                return "(run_python: timeout_s must be an integer from 1 to 300)"
            timeout = max(1, min(300, timeout))
            before_model = self._wm_fingerprint()
            out = self._run_python(args.get("code", ""), timeout=timeout)
            return out + self._seed_model_plan_note(out) + self._wm_feedback_after_run(before_model)
        return f"(unknown tool '{name}')"

    @staticmethod
    def _missing_argument(tool: str, argument: str, hint: str) -> str:
        """Rejection for an edit call that omits a required argument. Nothing is written."""
        return (f"({tool}: required argument `{argument}` is missing; nothing was changed. "
                f"Call it again with `{argument}` ({hint}).)")

    def _portable_output(self, value: str) -> str:
        text = value or ""
        workspace = str(self.ws.dir.resolve())
        text = text.replace(workspace, "/workspace")
        home = str(Path.home())
        if home and home != "/":
            # Paths elsewhere below the host home are neither reachable nor useful to the
            # agent. Remove the complete token, including checkout-specific directory names.
            home_path = re.compile(re.escape(home) + r"""(?:/[^\s'"<>()[\]{},;:]*)?""")
            text = home_path.sub("<host-path>", text)
        return text

    def _seed_model_plan_note(self, output: str) -> str:
        """Say so when plan.py found no plan because world_model.py is still the seed template."""
        if "PLANNER_COMMAND: python plan.py" not in output or "PLANNER_STATUS: no_plan" not in output:
            return ""
        is_seed = getattr(self.ws, "world_model_is_seed", None)
        if not callable(is_seed) or not is_seed():
            return ""
        from tycho.workspace.workspace import SEED_MODEL_NOTE
        return ("" if output.endswith("\n") else "\n") + SEED_MODEL_NOTE

    # Files whose edit triggers automatic world-model feedback. Only the editable model.
    _WM_FILES = ("world_model.py", "worldmodel.py")

    def _wm_ast(self, path: str) -> tuple[bool, str | None]:
        """Return a parseable semantic fingerprint for a model file."""
        if Path(path).name not in self._WM_FILES:
            return False, None
        try:
            source = self.ws._resolve(path).read_text(errors="replace")
            return True, ast.dump(ast.parse(source), include_attributes=False)
        except (OSError, SyntaxError):
            return False, None

    def _wm_fingerprint(self) -> tuple[str, str] | None:
        """Fingerprint world_model.py around a run_python call: its syntax tree when it parses
        (so comment/formatting changes do not count), else its raw text. None when automatic
        feedback is off. A local file read; no sandbox process."""
        if not self.wm_feedback_enabled:
            return None
        try:
            source = (self.ws.dir / self._WM_FILES[0]).read_text(errors="replace")
        except (OSError, AttributeError):
            return ("missing", "")
        try:
            return ("ast", ast.dump(ast.parse(source), include_attributes=False))
        except (SyntaxError, ValueError):
            return ("raw", source)

    def _wm_feedback_after_run(self, before: tuple[str, str] | None) -> str:
        """The edit tools' automatic feedback, for a run_python call that rewrote world_model.py.
        The probe runs only when the file changed."""
        if before is None:
            return ""
        after = self._wm_fingerprint()
        if after is None or after == before or after[0] == "missing":
            return ""
        return self._wm_feedback(self._WM_FILES[0])

    def _wm_feedback(self, path: str, before_ast: tuple[bool, str | None] | None = None) -> str:
        """After the agent edits world_model.py, AUTOMATICALLY verify it against all observed
        transitions and hand the result back as part of the tool result. Rationale: the agent
        needs this signal anyway; doing it for free (no extra LLM turn to run verify.py) makes
        the world model immediately useful and tightens the build→check loop. If the model
        doesn't import/run, we report the error (after several edits the agent may ignore a
        persistent compile error and keep fixing — that's fine)."""
        if Path(path).name not in self._WM_FILES:
            return ""
        if not self.wm_feedback_enabled:
            return ""
        after_ast = self._wm_ast(path)
        if before_ast and before_ast[0] and after_ast[0] and before_ast[1] == after_ast[1]:
            return ("\n\n[auto world-model feedback]\n"
                    "skipped: Python syntax tree is unchanged (comments/formatting only)")
        settings = auto_plan_settings()
        # The probe caps its planner search at what is left of the outer limit.
        settings["TYCHO_PROBE_BUDGET_S"] = f"{WM_FEEDBACK_TIMEOUT_S:g}"
        prelude = f"import os as _os\n_os.environ.update({settings!r})\n"
        out = self._run_python(prelude + _WM_FEEDBACK_PROBE, timeout=WM_FEEDBACK_TIMEOUT_S)
        return "\n\n[auto world-model feedback]\n" + out.strip()

    # Auto-prepended to every run_python call so the agent can inspect the board with no
    # boilerplate: `np` (numpy), `wmlib` (so the prompt's wmlib.frames()/transitions()/
    # current_grid() work — and to debug a failing turn, e.g. wmlib.frames()[(3,67)] loads
    # the grid at level 3 turn 67), and `grid` (the latest frame) are pre-defined. numpy
    # printing NEVER truncates (threshold=inf) and keeps a 64-wide row on one line
    # (linewidth=300). `grid` is None only before the first frame. The agent never imports
    # numpy/wmlib or sets print options itself.
    # Also preload `frames` (dict {(level,turn): grid}), exact `transitions`, and compact
    # `transition_summaries` ALREADY EVALUATED — so prior state is one variable away without
    # encouraging a full-grid repr flood. The world-model builder still uses exact transitions.
    # Computed in a try/except so a pre-first-frame call (or transient read) can't break run_python.
    _PREAMBLE = (
        "import numpy as _np, wmlib as _wmlib\n"
        "np = _np; wmlib = _wmlib\n"
        "_np.set_printoptions(threshold=_np.inf, linewidth=300)\n"
        "grid = _wmlib.current_grid()\n"
        "try:\n"
        "    frames = _wmlib.frames(); transitions = _wmlib.transitions()\n"
        "    transition_summaries = _wmlib.transition_index()\n"
        "except Exception:\n"
        "    frames = {}; transitions = []; transition_summaries = []\n"
    )

    @staticmethod
    def _shellish_to_python(code: str) -> str:
        """run_python executes Python, not a shell — but the prompt (and a model's trained
        instinct) phrases CLI helpers as `python plan.py [args]`. Translate a single such
        line into the equivalent runpy call so the natural form just works instead of
        raising SyntaxError. Only a lone `[python|python3] FILE.py [args...]` line is
        rewritten; anything else (real Python) is passed through untouched."""
        import shlex
        s = code.strip()
        if "\n" in s:
            return code  # multi-line → real Python, don't touch
        try:
            parts = shlex.split(s)
        except ValueError:
            return code
        if parts and parts[0] in ("python", "python3"):
            parts = parts[1:]
        if len(parts) >= 1 and parts[0].endswith(".py"):
            script, argv = parts[0], parts[1:]
            return (f"import sys, runpy\n"
                    f"sys.argv = {[script] + argv!r}\n"
                    f"runpy.run_path({script!r}, run_name='__main__')\n")
        return code

    def _run_python_result(self, code: str, timeout: int = 15):
        """Run harness-authored code like run_python but return the raw sandbox result.

        Callers that parse a machine-readable verdict need the unclipped stdout and the timeout
        flag, not the text shaped for an LLM tool result. Sandbox failures propagate as
        SandboxError."""
        if self._python_sandbox is None:
            self._python_sandbox = PythonSandbox()
        return self._python_sandbox.run_source(
            self.ws.dir,
            self._PREAMBLE + code,
            timeout=timeout,
        )

    def _run_python(self, code: str, timeout: int = 15) -> str:
        if not code.strip():
            return "(no code)"
        code = self._shellish_to_python(code)
        if self._python_sandbox is None:
            self._python_sandbox = PythonSandbox()
        result = self._python_sandbox.run_source(
            self.ws.dir,
            self._PREAMBLE + code,
            timeout=timeout,
        )
        if result.timed_out:
            parts = [
                f"(run_python did not finish within {timeout:g}s; "
                "no conclusion about model correctness)"
            ]
            out = _clip_ends(result.stdout or "", 16000).strip()
            err = _clip_ends(result.stderr or "", 4000).strip()
            if out:
                parts.append("[partial stdout before timeout]\n" + out)
            if err:
                parts.append("[partial stderr before timeout]\n" + err)
            return "\n".join(parts)
        # Keep the HEAD, not the tail: a full 64x64 grid print is ~13 KB and the agent reads it
        # top-to-bottom — clipping to the last N chars would cut row 0 off, so the model could not
        # see the top of the board. Cap generously (a full grid + analysis fits) and, if still over, keep BOTH
        # ends with an explicit middle marker so a runaway loop can't flood context but nothing is
        # silently dropped. The run_python tool desc promises "never truncate" — honor it for any
        # realistic print; the cap is only a flood guard.
        out = _clip_ends(result.stdout or "", 16000)
        err = _clip_ends(result.stderr or "", 4000)
        text = out + (f"\n[stderr]\n{err}" if err.strip() else "")
        if text:
            if self._killed(result.returncode):
                # Partial output must not read as a finished run: say how the process ended.
                text += ("" if text.endswith("\n") else "\n") + (
                    f"(the process exited with status {result.returncode} — it was probably "
                    "killed, e.g. for exceeding the memory limit; the output above is what it "
                    "printed before that)")
            return text
        if result.returncode:
            return (f"(no output; the process exited with status {result.returncode} — it was "
                    "probably killed, e.g. for exceeding the memory limit)")
        return "(no output)"

    @staticmethod
    def _killed(returncode: int) -> bool:
        """True for an exit status that reports termination by a signal: negative (a directly
        started process) or 128 + signal number (as passed on by a container, e.g. 137)."""
        return returncode < 0 or returncode > 128
