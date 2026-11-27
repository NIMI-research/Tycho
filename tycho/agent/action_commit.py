"""Validation and deterministic evidence for multi-action actor commitments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tycho.config.settings import animation_numeric_text_enabled


GUARD_TYPES = frozenset({"world_model", "sparse", "none"})
# Upper bound of an action item's `repeat`: no control needs more steps than the grid is wide.
MAX_ACTION_REPEAT = 64
# Guards a plan reference can run under. The recorded plan carries no per-action `expect`, so
# the sparse guard, which needs one, cannot grade it.
PLAN_REFERENCE_GUARDS = frozenset({"world_model", "none"})


def validate_commit_request(
    args: dict,
    *,
    available: list[str],
    last_control: str | None,
    world_model_enabled: bool,
    extensions_enabled: bool = False,
    resolve_plan=None,
) -> tuple[dict | None, str]:
    """Return a JSON-safe normalized commitment or a model-facing error.

    ``extensions_enabled`` accepts the two shorthand forms (TYCHO_COMMIT_PLAN_REFERENCE): an
    action item's ``repeat`` and a top-level ``plan`` in place of ``actions``. Both are expanded
    here, so the returned ``actions`` are always the primitives that will be executed, one item
    per scored action, and everything downstream (guards, the trace) sees only those.
    ``resolve_plan(count)`` returns ``(actions, info, error)`` for the next ``count`` actions of
    the recorded plan (all remaining for None); None where no recorded plan can exist. With the
    extensions off, ``repeat`` and ``plan`` are not part of the tool and are ignored as before.
    """

    if not isinstance(args, dict):
        return None, "Invalid commit_actions: arguments must be an object. No action was committed."
    raw_actions = args.get("actions")
    guard = args.get("guard")
    raw_plan = args.get("plan") if extensions_enabled else None
    plan_reference = None
    if raw_plan is not None:
        if raw_actions is not None:
            return None, (
                "Invalid commit_actions: give either actions or plan, not both (leave the other "
                "out or null). No action was committed."
            )
        if resolve_plan is None:
            return None, (
                "Invalid commit_actions: plan is unavailable in this mode, which records no "
                "validated plan. Commit explicit actions. No action was committed."
            )
        if not isinstance(raw_plan, dict):
            return None, (
                "Invalid commit_actions: plan must be an object, {} for all remaining actions of "
                "the validated plan or {\"count\": N} for the next N. No action was committed."
            )
        count = raw_plan.get("count")
        if count is not None and (type(count) is not int or count < 1):
            return None, (
                "Invalid commit_actions: plan.count must be an integer of at least 1, or left "
                "out for all remaining actions. No action was committed."
            )
    if raw_plan is None and (not isinstance(raw_actions, list) or not raw_actions):
        if extensions_enabled and resolve_plan is not None:
            return None, (
                "Invalid commit_actions: give actions (a non-empty array) or plan. No action was "
                "committed."
            )
        return None, (
            "Invalid commit_actions: actions must be a non-empty array. No action was committed."
        )
    if not isinstance(guard, dict) or str(guard.get("type", "")).lower() not in GUARD_TYPES:
        return None, (
            "Invalid commit_actions: guard.type is required and must be world_model, sparse, or "
            "none. No action was committed."
        )
    guard_type = str(guard["type"]).lower()
    if raw_plan is not None:
        if guard_type not in PLAN_REFERENCE_GUARDS:
            return None, (
                f"Invalid commit_actions: plan cannot be combined with guard.type={guard_type}, "
                "because the recorded plan carries no per-action expectation for that guard. "
                "Use world_model or none with plan, or commit explicit actions. No action was "
                "committed."
            )
        raw_actions, plan_reference, plan_error = resolve_plan(raw_plan.get("count"))
        if plan_error or not raw_actions or not isinstance(plan_reference, dict):
            return None, plan_error or (
                "Invalid commit_actions: plan cannot be committed: the validated plan has no "
                "remaining action. No action was committed."
            )
    if guard_type == "world_model" and not world_model_enabled:
        return None, (
            "Invalid commit_actions: guard.type=world_model is unavailable in this mode. "
            "Choose sparse or none. No action was committed."
        )
    stop_on_eventful = guard.get("stop_on_eventful_transient", False)
    if stop_on_eventful is None:
        stop_on_eventful = False
    if type(stop_on_eventful) is not bool:
        return None, (
            "Invalid commit_actions: guard.stop_on_eventful_transient must be true or false. "
            "No action was committed."
        )

    available_set = set(available)
    normalized: list[dict] = []
    repeat_expanded = False
    for index, raw in enumerate(raw_actions):
        if not isinstance(raw, dict):
            return None, (
                f"Invalid commit_actions: actions[{index}] must be an object. "
                "No action was committed."
            )
        # How this item is named in an error: by its place in the call, or in the recorded plan.
        where = (
            f"action {plan_reference['start_index'] + index + 1} of the validated plan"
            if plan_reference else f"actions[{index}]"
        )
        action = str(raw.get("action", "")).upper()
        if action not in available_set:
            choices = ", ".join(available) or "(none)"
            return None, (
                f"Invalid commit_actions: {where} requests {action or '(missing)'}, "
                f"which is not currently available. Available actions are: {choices}. "
                "No action was committed."
            )
        repeat = raw.get("repeat") if extensions_enabled and plan_reference is None else None
        if repeat is None:
            repeat = 1
        elif type(repeat) is not int or not 1 <= repeat <= MAX_ACTION_REPEAT:
            return None, (
                f"Invalid commit_actions: actions[{index}].repeat must be an integer from 1 to "
                f"{MAX_ACTION_REPEAT}. No action was committed."
            )
        elif repeat > 1 and raw.get("expect") is not None:
            # One expectation cannot describe the frame after each of several executions.
            return None, (
                f"Invalid commit_actions: actions[{index}] combines repeat with expect. Every "
                "executed action needs its own expectation under that guard: list the actions "
                "separately, or use repeat under guard.type=none or world_model. No action was "
                "committed."
            )
        repeat_expanded = repeat_expanded or repeat > 1
        item: dict = {"action": action}
        if action == "ACTION6":
            row, col = raw.get("row"), raw.get("col")
            if not _coord(row) or not _coord(col):
                return None, (
                    f"Invalid commit_actions: {where} ACTION6 requires integer row and "
                    "col in 0-63. No action was committed."
                )
            item.update(row=row, col=col)
        else:
            item.update(row=None, col=None)

        raw_expect = raw.get("expect")
        if guard_type == "sparse":
            expected, expect_error = _normalize_expected_cells(
                raw_expect, path=f"actions[{index}].expect"
            )
            if expect_error:
                return None, (
                    f"Invalid commit_actions: sparse guard {expect_error} "
                    "No action was committed."
                )
            item["expect"] = expected
        elif raw_expect is not None:
            return None, (
                f"Invalid commit_actions: expect is only valid with guard.type=sparse "
                f"(actions[{index}]). No action was committed."
            )
        normalized.append(item)
        # Each repetition is its own scored, guarded action.
        normalized.extend(dict(item) for _ in range(repeat - 1))

    if any(item["action"] == "RESET" for item in normalized):
        if len(normalized) != 1:
            return None, (
                "Invalid commit_actions: RESET is a structural boundary and must be committed "
                "alone. No action was committed."
            )
        if guard_type != "none":
            return None, (
                "Invalid commit_actions: RESET begins a fresh attempt and has no modeled "
                "post-action transition, so commit it alone with guard.type=none. No action was "
                "committed."
            )
        if last_control == "RESET":
            return None, (
                "Invalid commit_actions: repeated RESET blocked because the current frame is "
                "already the fresh attempt start. No action was committed."
            )

    commitment = {
        "actions": normalized,
        "guard": guard_type,
        "stop_on_eventful_transient": stop_on_eventful,
    }
    if plan_reference is not None:
        commitment["plan_reference"] = plan_reference
    if repeat_expanded:
        commitment["repeat_expanded"] = True
    return commitment, ""


def plan_reference_rejection(position: dict, *, actor_can_replan: bool) -> str:
    """Why a plan reference cannot be committed, from GameWorkspace.validated_plan_position()."""

    status = position.get("status")
    total = position.get("plan_length")
    if status == "model_changed":
        why = "world_model.py changed after the plan was validated, so the plan is out of date"
    elif status == "not_followed":
        why = (f"the actions executed since the plan's start differ from it from action "
               f"{position.get('deviation')}/{total} on, so its remaining actions no longer apply")
    elif status == "diverged":
        why = (f"the observed frame diverged from the plan's prediction after "
               f"{position.get('offset')}/{total} planned action(s)")
    elif status == "complete":
        why = f"all {total} action(s) of the validated plan have been executed; none remain"
    else:
        why = str(position.get("reason") or "no validated plan is recorded")
    advice = (
        "Re-plan (python plan.py) or commit explicit actions." if actor_can_replan
        else "Commit explicit actions."
    )
    return (f"Invalid commit_actions: plan cannot be committed: {why}. {advice} "
            "No action was committed.")


def compact_action_runs(actions: list[dict], limit: int = 8) -> str:
    """First few actions of a sequence, equal neighbours folded (ACTION1 x5), and what is left."""

    runs: list[list] = []
    for action in actions:
        label = _observation_action_label(action)
        if runs and runs[-1][0] == label:
            runs[-1][1] += 1
        else:
            runs.append([label, 1])
    shown = runs[:limit]
    text = ", ".join(label if n == 1 else f"{label} x{n}" for label, n in shown)
    left = sum(n for _, n in runs[limit:])
    return text + (f", ... (+{left} more)" if left else "")


def committed_sequence_echo(commit: dict) -> str:
    """What the harness expanded a shorthand commitment to, for the tool result.

    "" for a commitment whose actions the actor listed one by one: it knows what it sent.
    """
    actions = commit.get("actions") or []
    reference = commit.get("plan_reference")
    if reference:
        first = int(reference["start_index"]) + 1
        last = int(reference["start_index"]) + len(actions)
        requested = reference.get("requested_count")
        short = (
            f"; {requested} requested, {len(actions)} remained"
            if requested is not None and requested > len(actions) else ""
        )
        span = f"action {first}" if first == last else f"actions {first}-{last}"
        return (
            f"Committed {len(actions)} action(s) from the validated plan ({span} "
            f"of {reference['plan_length']}{short}): {compact_action_runs(actions)}."
        )
    if commit.get("repeat_expanded"):
        return f"Committed {len(actions)} action(s) after expanding repeat: {compact_action_runs(actions)}."
    return ""


def world_model_compile_source(actions: list[dict], artifact_stem: str) -> str:
    """Build sandbox source that predicts every post-action Moore-machine output."""

    payload = json.dumps(actions, separators=(",", ":"))
    stem = json.dumps(artifact_stem)
    return f"""
import json as _json
import pathlib as _pathlib
import numpy as _np
import world_model as _wm

_actions = _json.loads({payload!r})
_stem = {stem}
_frames = wmlib.frames()
if not _frames:
    raise RuntimeError("world model has no current state")
_level = max(_lvl for (_lvl, _turn) in _frames)
_observed = [_t for _t in wmlib.transitions() if _t["level"] == _level]
if _observed:
    _state = _wm.init_state(_observed[0]["prev"], _level)
    for _transition in _observed:
        _state = wmlib._planner_successor(_wm, _state, wmlib._act(_transition))
else:
    _state = _wm.init_state(_frames[max(_frames)], _level)
_arrays = {{}}
_steps = []
for _i, _action in enumerate(_actions):
    _state = wmlib._planner_successor(_wm, _state, _action)
    _rendered = wmlib._render_candidates(_wm, _state)
    if _rendered.get("render_error"):
        raise RuntimeError(f"render after action {{_i}} failed: {{_rendered['render_error']}}")
    _labels = []
    for _j, (_label, _candidate) in enumerate(_rendered["candidates"]):
        _key = f"step_{{_i}}_candidate_{{_j}}"
        _arrays[_key] = _np.asarray(_candidate, dtype=_np.int16)
        _labels.append({{"key": _key, "label": _label}})
    _outcome = str(_wm.outcome(_state))
    if _outcome not in ("ongoing", "level_complete", "game_over"):
        raise RuntimeError(f"outcome after action {{_i}} returned invalid value {{_outcome!r}}")
    _steps.append({{"candidates": _labels, "outcome": _outcome}})
_pathlib.Path(_stem).parent.mkdir(parents=True, exist_ok=True)
_np.savez_compressed(_stem + ".npz", **_arrays)
_pathlib.Path(_stem + ".json").write_text(_json.dumps({{"steps": _steps}}, separators=(",", ":")))
print("commit predictions ready")
"""


def evaluate_world_model_prediction(
    workspace: Path,
    *,
    artifact_stem: str,
    action_index: int,
    observed,
    observed_outcome: str,
) -> dict:
    """Compare one observed endpoint with the canonical render and UNKNOWN abstentions."""

    metadata = json.loads((workspace / f"{artifact_stem}.json").read_text())
    step = metadata["steps"][action_index]
    actual = np.asarray(observed, dtype=np.int16)
    candidates = step.get("candidates") or []
    best_mismatches: list[list[int]] | None = None
    best_mismatch_count: int | None = None
    accepted_label = None
    coverage = 0.0
    with np.load(workspace / f"{artifact_stem}.npz") as arrays:
        primary = (
            np.asarray(arrays[candidates[0]["key"]], dtype=np.int16) if candidates else None
        )
        for candidate_index, candidate in enumerate(candidates):
            predicted = np.asarray(arrays[candidate["key"]], dtype=np.int16)
            if predicted.shape != actual.shape:
                continue
            if candidate_index > 0 and primary is not None and primary.shape == predicted.shape \
                    and not np.array_equal(predicted == -1, primary == -1):
                continue
            known = predicted != -1
            known_n = int(np.count_nonzero(known))
            mismatch = np.argwhere(known & (predicted != actual))
            if best_mismatch_count is None or len(mismatch) < best_mismatch_count:
                best_mismatch_count = len(mismatch)
                best_mismatches = mismatch[:12].astype(int).tolist()
            if known_n and not len(mismatch):
                accepted_label = candidate["label"]
                coverage = known_n / int(actual.size)
                break
    render_ok = accepted_label is not None
    expected_outcome = str(step.get("outcome", ""))
    outcome_ok = expected_outcome == observed_outcome
    return {
        "ok": render_ok and outcome_ok,
        "render_ok": render_ok,
        "accepted_label": accepted_label,
        "coverage": round(coverage, 6),
        "mismatch_cells": best_mismatches or [],
        "expected_outcome": expected_outcome,
        "observed_outcome": observed_outcome,
        "outcome_ok": outcome_ok,
    }


def evaluate_sparse_prediction(
    expected: list[dict],
    observed,
    *,
    before=None,
) -> dict:
    actual = np.asarray(observed, dtype=np.int16)
    mismatches = []
    for pixel in expected:
        row, col, value = pixel["row"], pixel["col"], pixel["value"]
        got = int(actual[row, col]) if row < actual.shape[0] and col < actual.shape[1] else None
        if got != value:
            mismatches.append({"row": row, "col": col, "expected": value, "observed": got})
    informative_cells = _informative_cell_count(expected, before)
    return {
        "ok": not mismatches,
        "checked": len(expected),
        "informative_cells": informative_cells,
        "mismatches": mismatches[:12],
    }


def compact_grid_delta(before, after) -> dict:
    if before is None:
        return {"changed": None, "bbox": None}
    a = np.asarray(before, dtype=np.int16)
    b = np.asarray(after, dtype=np.int16)
    if a.shape != b.shape:
        return {"changed": None, "bbox": None, "shape": [list(a.shape), list(b.shape)]}
    changed = np.argwhere(a != b)
    if not len(changed):
        return {"changed": 0, "bbox": None}
    r0, c0 = changed.min(axis=0)
    r1, c1 = changed.max(axis=0)
    return {
        "changed": int(len(changed)),
        "bbox": [int(r0), int(c0), int(r1), int(c1)],
    }


def frames_differing_from(frames, grid) -> int:
    """How many frames of one transition are not `grid` (the grid the transition ended on)."""
    final = np.asarray(grid, dtype=np.int16)
    count = 0
    for frame in frames:
        other = np.asarray(frame, dtype=np.int16)
        if other.shape != final.shape or not np.array_equal(other, final):
            count += 1
    return count


def _unchanged_step_text(animation: dict | None) -> str:
    """Wording for a step whose final grid equals the grid before it.

    With a single returned frame nothing was observed to change. With several, the grid changed
    in between and came back, which is not a blocked move or a no-op."""
    animation = animation or {}
    differing = animation.get("frames_differing_from_final")
    if differing is None and int(animation.get("unique_frame_count", 0) or 0) > 1:
        # Recorded before the count existed: the distinct frames show that something differed.
        return "changed=0 (final grid equals the start grid; intermediate frames differed)"
    if differing:
        return (f"changed=0 (final grid equals the start grid; {int(differing)} intermediate "
                "frame(s) differed)")
    return "changed=0 (no cells changed: blocked move or no-op)"


def guard_unavailable_reason(guard: dict | None, limit: int = 120) -> str | None:
    """Short reason when a step's guard could not be evaluated, else None.

    A world-model guard whose evaluation raised records ``error`` without a verdict. Reporting
    only: whether the sequence stops is unchanged.
    """
    if not isinstance(guard, dict) or not guard.get("error"):
        return None
    reason = str(guard["error"])
    reason = " ".join(reason.split()) or "no reason recorded"
    if len(reason) > limit:
        reason = reason[: limit - 3].rstrip() + "..."
    return reason


def macro_result_text(commit: dict) -> str:
    observations = commit.get("observations") or []
    requested = len(commit.get("actions") or [])
    executed = len(observations)
    reason = commit.get("stop_reason") or ("sequence_complete" if executed >= requested else "interrupted")
    unguarded = commit.get("guard") == "none"
    if (
        reason == f"{commit.get('guard')}_mismatch"
        and observations
        and guard_unavailable_reason(observations[-1].get("guard")) is not None
    ):
        # The sequence stopped because the guard could not be evaluated, not because it disagreed.
        reason = f"{commit.get('guard')}_guard_unavailable"
    # Nothing was checked under guard type none, so the result says nothing about guards.
    guard_header = "" if unguarded else f"guard={commit.get('guard')} "
    numeric_text = animation_numeric_text_enabled()
    transition_stop = reason == "eventful_transient" and not numeric_text
    if transition_stop:
        # The stop rule is unchanged; only its description is neutral (no verdict on the frames).
        reason = "multi_frame_transition"
    lines = [
        f"[committed sequence result] id={commit.get('id')} {guard_header}"
        f"executed={executed}/{requested} stop={reason}."
    ]
    for obs in observations:
        action = obs.get("action", "?")
        if obs.get("row") is not None:
            action += f"(row={obs['row']},col={obs['col']})"
        delta = obs.get("delta") or {}
        changed = delta.get("changed")
        if changed is None:
            change_text = "changed=?"
        elif changed == 0:
            change_text = _unchanged_step_text(obs.get("animation"))
        else:
            change_text = f"changed={changed}"
        if delta.get("bbox") is not None:
            change_text += f" bbox={delta['bbox']}"
        guard = obs.get("guard") or {}
        guard_text = ""
        unavailable = guard_unavailable_reason(guard)
        if unguarded:
            guard_text = ""
        elif unavailable is not None:
            # The guard could not be evaluated. That is neither a pass nor a mismatch.
            guard_text = f" guard=unavailable({unavailable})"
        elif guard:
            guard_text = f" guard={'pass' if guard.get('ok') else 'MISMATCH'}"
            if guard.get("mismatches"):
                guard_text += f" mismatches={guard['mismatches']}"
            elif guard.get("mismatch_cells"):
                guard_text += f" mismatch_cells={guard['mismatch_cells']}"
            if guard.get("expected_outcome") is not None:
                guard_text += (
                    f" outcome={guard.get('expected_outcome')}->{guard.get('observed_outcome')}"
                )
        animation = obs.get("animation") or {}
        frame_count = int(animation.get("original_frame_count", 0) or 0)
        if frame_count <= 1:
            animation_text = ""
        elif numeric_text:
            animation_text = f" animation={animation.get('category')}"
        else:
            # Plain fact only: how many frames the step returned, not what they showed.
            animation_text = f" animation_frames={frame_count}"
        lines.append(
            f"{int(obs.get('index', 0)) + 1}. {action}: {change_text}{guard_text}{animation_text}."
        )
    for obs in observations:
        if obs.get("outcome") == "game_over":
            lines.append(
                f"Action {int(obs.get('index', 0)) + 1} ({_observation_action_label(obs)}) "
                "caused GAME_OVER."
            )
    if transition_stop and observations:
        lines.append(
            f"The sequence was stopped because action {executed} produced a multi-frame "
            "transition and you requested stop_on_eventful_transient; its frames are saved for "
            "inspection."
        )
    remaining = requested - executed
    if remaining > 0:
        lines.append(f"The remaining {remaining} action(s) were not executed.")
    if commit.get("model_note"):
        lines.append(str(commit["model_note"]))
    check_note = trigger_check_note(commit)
    if check_note:
        lines.append(check_note)
    return "\n".join(lines)


def trigger_check_note(commit: dict) -> str:
    """Line for a sequence during which the automatic model check failed without stopping it.

    Trigger policy only: the harness recorded the failure on the sequence, let it run on, and
    fires the builder before the actor's next decision. The actor has to learn both, because the
    model it may have relied on is about to change. "" when no failure was recorded.
    """
    check = commit.get("trigger_check")
    if not isinstance(check, dict) or not check.get("failed_after_action"):
        return ""
    return (
        f"The automatic world-model check failed after action {int(check['failed_after_action'])} "
        "of this sequence; the sequence was not interrupted and the later actions were not "
        "checked. The builder runs once before your next decision, on the evidence up to the end "
        "of the sequence, and may change world_model.py; its report follows."
    )


def _observation_action_label(obs: dict) -> str:
    action = str(obs.get("action", "?"))
    if obs.get("row") is not None:
        action += f"(row={obs['row']},col={obs['col']})"
    return action


def game_over_sequence_result_text(commit: dict) -> str:
    """Sequence result shown with the GAME_OVER evidence after the automatic reset."""

    lines = [
        "Result of the committed sequence that ended in this GAME_OVER (previous attempt, not the "
        "reset frame below):",
        macro_result_text(commit),
    ]
    observations = commit.get("observations") or []
    if not any(obs.get("outcome") == "game_over" for obs in observations):
        # The fatal step's observation was never recorded; name it from the emission counter.
        emitted = int(commit.get("next_index", 0) or 0)
        actions = commit.get("actions") or []
        if 0 < emitted <= len(actions):
            lines.append(
                f"Action {emitted} ({_observation_action_label(actions[emitted - 1])}) "
                "caused GAME_OVER; its per-step result was not recorded."
            )
    return "\n".join(lines)


def previous_level_commit_note(commit: dict, *, level: int) -> str:
    """One labelled line for a new level about the sequence that completed the previous one."""

    requested = len(commit.get("actions") or [])
    executed = len(commit.get("observations") or [])
    remaining = requested - executed
    tail = (
        f"the remaining {remaining} queued action(s) were not executed"
        if remaining > 0 else "no queued action remains"
    )
    return (
        f"[previous level] Level {level} was completed by action {executed} of {requested} in "
        f"committed sequence {commit.get('id')}; {tail}."
    )


def _coord(value) -> bool:
    return type(value) is int and 0 <= value <= 63


def _informative_cell_count(expected: list[dict], before) -> int:
    if before is None:
        return 0
    prior = np.asarray(before, dtype=np.int16)
    return sum(
        int(
            pixel["row"] < prior.shape[0]
            and pixel["col"] < prior.shape[1]
            and int(prior[pixel["row"], pixel["col"]]) != pixel["value"]
        )
        for pixel in expected
    )


def _normalize_expected_cells(raw, *, path: str) -> tuple[list[dict] | None, str]:
    if not isinstance(raw, list) or not raw:
        return None, f"requires a non-empty {path} array."
    expected: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for pixel_index, pixel in enumerate(raw):
        if not isinstance(pixel, dict):
            return None, f"requires {path}[{pixel_index}] to be an object."
        row, col, value = pixel.get("row"), pixel.get("col"), pixel.get("value")
        if not _coord(row) or not _coord(col) or type(value) is not int or not 0 <= value <= 15:
            return None, (
                f"requires {path}[{pixel_index}] to contain integer row/col in 0-63 "
                "and value in 0-15."
            )
        if (row, col) in seen:
            return None, f"predicts row={row}, col={col} more than once in {path}."
        seen.add((row, col))
        expected.append({"row": row, "col": col, "value": value})
    return expected, ""


