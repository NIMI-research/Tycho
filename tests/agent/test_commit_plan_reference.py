"""commit_actions shorthand: a per-action repeat count and a reference to the recorded plan.

Validation is tested on the pure function; the commit machinery, the tool result, the trace record
and the plan-position tracking with a stub actor in a real workspace (host sandbox, no model calls).
The game-loop section also drives the trigger policy's deferred builder run through run_env with
the real model check, including a resume through the journal.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from textwrap import dedent
from types import SimpleNamespace

import pytest
from arcengine import GameAction

from tycho.agent.action_commit import (
    MAX_ACTION_REPEAT,
    committed_sequence_echo,
    compact_action_runs,
    validate_commit_request,
)

AVAILABLE = ["RESET", "ACTION1", "ACTION2", "ACTION6"]


def _validate(args, **kwargs):
    kwargs.setdefault("available", AVAILABLE)
    kwargs.setdefault("last_control", None)
    kwargs.setdefault("world_model_enabled", True)
    kwargs.setdefault("extensions_enabled", True)
    return validate_commit_request(args, **kwargs)


def _plan(actions, start_index=0, plan_length=None):
    """A resolver that hands out the remaining actions of a recorded plan."""
    def resolve(count):
        remaining = actions if count is None else actions[:count]
        return list(remaining), {
            "source": "notes/validated_plan.json", "start_index": start_index,
            "count": len(remaining), "requested_count": count,
            "plan_length": plan_length or start_index + len(actions),
        }, ""
    return resolve


# ---- repeat ----------------------------------------------------------------------------------

def test_repeat_expands_to_separate_actions() -> None:
    commit, error = _validate({
        "actions": [{"action": "ACTION1", "repeat": 3}, {"action": "ACTION6", "row": 2, "col": 5},
                    {"action": "ACTION2", "repeat": 1}],
        "guard": {"type": "none"},
    })

    assert error == ""
    assert [a["action"] for a in commit["actions"]] == [
        "ACTION1", "ACTION1", "ACTION1", "ACTION6", "ACTION2"]
    assert commit["actions"][3] == {"action": "ACTION6", "row": 2, "col": 5}
    assert all("repeat" not in a for a in commit["actions"])
    assert commit["actions"][0] is not commit["actions"][1]      # independent items
    assert commit["repeat_expanded"] is True
    assert "plan_reference" not in commit


def test_repeat_of_one_or_null_is_an_ordinary_action() -> None:
    for repeat in (1, None):
        commit, error = _validate({
            "actions": [{"action": "ACTION1", "repeat": repeat,
                         "expect": [{"row": 0, "col": 0, "value": 3}]}],
            "guard": {"type": "sparse"},
        })
        assert error == "" and len(commit["actions"]) == 1
        assert "repeat_expanded" not in commit


@pytest.mark.parametrize("repeat", [0, -1, MAX_ACTION_REPEAT + 1, "3", 2.0, True])
def test_repeat_outside_its_range_is_rejected(repeat) -> None:
    commit, error = _validate({
        "actions": [{"action": "ACTION1", "repeat": repeat}], "guard": {"type": "none"}})

    assert commit is None
    assert error == ("Invalid commit_actions: actions[0].repeat must be an integer from 1 to 64. "
                     "No action was committed.")


def test_repeat_cannot_carry_one_expectation_for_several_executions() -> None:
    commit, error = _validate({
        "actions": [{"action": "ACTION1", "repeat": 2,
                     "expect": [{"row": 0, "col": 0, "value": 3}]}],
        "guard": {"type": "sparse"},
    })
    assert commit is None
    assert error == (
        "Invalid commit_actions: actions[0] combines repeat with expect. Every executed action "
        "needs its own expectation under that guard: list the actions separately, or use repeat "
        "under guard.type=none or world_model. No action was committed.")


def test_a_repeated_reset_is_not_a_reset_committed_alone() -> None:
    commit, error = _validate(
        {"actions": [{"action": "RESET", "repeat": 2}], "guard": {"type": "none"}})
    assert commit is None and "RESET is a structural boundary and must be committed alone" in error


def test_repeat_and_plan_are_ignored_while_the_extensions_are_off() -> None:
    """TYCHO_COMMIT_PLAN_REFERENCE=0: the tool does not offer them and behaves as before."""
    commit, error = _validate(
        {"actions": [{"action": "ACTION1", "repeat": 9}], "guard": {"type": "none"}},
        extensions_enabled=False)
    assert error == "" and len(commit["actions"]) == 1 and "repeat_expanded" not in commit

    commit, error = _validate(
        {"plan": {}, "guard": {"type": "none"}}, extensions_enabled=False,
        resolve_plan=_plan([{"action": "ACTION1"}]))
    assert commit is None
    assert error == ("Invalid commit_actions: actions must be a non-empty array. "
                     "No action was committed.")


# ---- plan reference --------------------------------------------------------------------------

_PLANNED = [
    {"action": "ACTION1", "row": None, "col": None},
    {"action": "ACTION6", "row": 4, "col": 7},
    {"action": "ACTION2", "row": None, "col": None},
]


@pytest.mark.parametrize("guard", ["none", "world_model"])
def test_plan_commits_the_remaining_actions_of_the_recorded_plan(guard) -> None:
    commit, error = _validate(
        {"plan": {}, "guard": {"type": guard}}, resolve_plan=_plan(_PLANNED, start_index=2))

    assert error == ""
    assert commit["actions"] == [
        {"action": "ACTION1", "row": None, "col": None},
        {"action": "ACTION6", "row": 4, "col": 7},
        {"action": "ACTION2", "row": None, "col": None},
    ]
    assert commit["guard"] == guard
    assert commit["plan_reference"] == {
        "source": "notes/validated_plan.json", "start_index": 2, "count": 3,
        "requested_count": None, "plan_length": 5,
    }


def test_plan_count_commits_the_next_actions_only_and_null_fields_count_as_absent() -> None:
    # The strict tool schemas of some backends make every optional field required and nullable.
    commit, error = _validate(
        {"actions": None, "plan": {"count": 2}, "guard": {"type": "none"}},
        resolve_plan=_plan(_PLANNED))
    assert error == "" and len(commit["actions"]) == 2
    assert commit["plan_reference"]["requested_count"] == 2

    commit, error = _validate(
        {"actions": None, "plan": {"count": None}, "guard": {"type": "none"}},
        resolve_plan=_plan(_PLANNED))
    assert error == "" and len(commit["actions"]) == 3

    commit, error = _validate(
        {"actions": [{"action": "ACTION1"}], "plan": None, "guard": {"type": "none"}},
        resolve_plan=_plan(_PLANNED))
    assert error == "" and len(commit["actions"]) == 1 and "plan_reference" not in commit


def test_a_call_with_neither_actions_nor_plan_names_both_where_plan_is_offered() -> None:
    commit, error = _validate({"guard": {"type": "none"}}, resolve_plan=_plan(_PLANNED))
    assert commit is None
    assert error == ("Invalid commit_actions: give actions (a non-empty array) or plan. No action "
                     "was committed.")
    commit, error = _validate({"guard": {"type": "none"}}, resolve_plan=None)
    assert error == ("Invalid commit_actions: actions must be a non-empty array. "
                     "No action was committed.")


def test_plan_and_actions_are_mutually_exclusive() -> None:
    commit, error = _validate(
        {"actions": [{"action": "ACTION1"}], "plan": {}, "guard": {"type": "none"}},
        resolve_plan=_plan(_PLANNED))
    assert commit is None
    assert error == ("Invalid commit_actions: give either actions or plan, not both (leave the "
                     "other out or null). No action was committed.")


def test_plan_cannot_run_under_the_guard_that_needs_per_action_expectations() -> None:
    called = []
    commit, error = _validate(
        {"plan": {}, "guard": {"type": "sparse"}},
        resolve_plan=lambda count: called.append(count) or ([], {}, ""))
    assert commit is None and called == []
    assert error == (
        "Invalid commit_actions: plan cannot be combined with guard.type=sparse, because the "
        "recorded plan carries no per-action expectation for that guard. Use world_model or none "
        "with plan, or commit explicit actions. No action was committed.")


def test_plan_argument_errors_are_reported_before_anything_is_resolved() -> None:
    cases = {
        "plan must be an object": {"plan": "validated", "guard": {"type": "none"}},
        "plan.count must be an integer of at least 1": {
            "plan": {"count": 0}, "guard": {"type": "none"}},
    }
    for expected, args in cases.items():
        commit, error = _validate(args, resolve_plan=_plan(_PLANNED))
        assert commit is None and expected in error and error.endswith("No action was committed.")

    commit, error = _validate({"plan": {}, "guard": {"type": "none"}}, resolve_plan=None)
    assert commit is None
    assert error == ("Invalid commit_actions: plan is unavailable in this mode, which records no "
                     "validated plan. Commit explicit actions. No action was committed.")


def test_plan_resolution_errors_and_unavailable_plan_actions_reject_the_call() -> None:
    commit, error = _validate(
        {"plan": {}, "guard": {"type": "none"}},
        resolve_plan=lambda count: (None, None, "Invalid commit_actions: plan cannot be committed: x."))
    assert commit is None and error == "Invalid commit_actions: plan cannot be committed: x."

    commit, error = _validate(
        {"plan": {}, "guard": {"type": "none"}},
        resolve_plan=_plan([{"action": "ACTION1"}, {"action": "ACTION5"}], start_index=3))
    assert commit is None
    assert error.startswith(
        "Invalid commit_actions: action 5 of the validated plan requests ACTION5, which is not "
        "currently available.")


def test_echo_names_the_count_and_the_first_actions() -> None:
    actions = ([{"action": "ACTION1"}] * 5 + [{"action": "ACTION6", "row": 3, "col": 4}]
               + [{"action": "ACTION2"}] * 2)
    assert compact_action_runs(actions) == "ACTION1 x5, ACTION6(row=3,col=4), ACTION2 x2"
    many = [{"action": f"ACTION{1 + i % 2}"} for i in range(12)]
    assert compact_action_runs(many, limit=3) == "ACTION1, ACTION2, ACTION1, ... (+9 more)"

    assert committed_sequence_echo({"actions": actions}) == ""
    assert committed_sequence_echo({"actions": actions, "repeat_expanded": True}) == (
        "Committed 8 action(s) after expanding repeat: "
        "ACTION1 x5, ACTION6(row=3,col=4), ACTION2 x2.")
    reference = {"start_index": 2, "count": 8, "requested_count": 20, "plan_length": 10}
    assert committed_sequence_echo({"actions": actions, "plan_reference": reference}) == (
        "Committed 8 action(s) from the validated plan (actions 3-10 of 10; 20 requested, 8 "
        "remained): ACTION1 x5, ACTION6(row=3,col=4), ACTION2 x2.")


# ---- the tool as offered ---------------------------------------------------------------------

def _commit_spec(**kwargs):
    from tycho.workspace.agent_tools import tool_specs

    return next(s for s in tool_specs("generic", **kwargs) if s["name"] == "commit_actions")


def test_schema_offers_repeat_and_plan_only_when_asked() -> None:
    plain = _commit_spec()
    assert plain["schema"]["required"] == ["actions", "guard"]
    assert "plan" not in plain["schema"]["properties"]
    assert "repeat" not in plain["schema"]["properties"]["actions"]["items"]["properties"]
    assert "repeat" not in plain["description"] and "plan" not in plain["description"]

    repeat_only = _commit_spec(commit_repeat_max=MAX_ACTION_REPEAT, world_model_enabled=False)
    item = repeat_only["schema"]["properties"]["actions"]["items"]["properties"]
    assert item["repeat"] == {"type": "integer", "minimum": 1, "maximum": 64}
    assert repeat_only["schema"]["required"] == ["actions", "guard"]
    assert "plan" not in repeat_only["schema"]["properties"]
    assert ("Each item has action and, for ACTION6, integer row and col (0-63). An item may also "
            "carry repeat (1-64) to execute its action that many times; each repetition is scored "
            "and guarded as a separate action, and repeat cannot be combined with expect. Choose "
            "exactly one guard") in repeat_only["description"]
    assert "validated plan" not in repeat_only["description"]

    both = _commit_spec(commit_repeat_max=MAX_ACTION_REPEAT, commit_plan=True)
    assert list(both["schema"]["properties"]) == ["actions", "plan", "guard"]
    assert both["schema"]["properties"]["plan"] == {
        "type": "object", "properties": {"count": {"type": "integer", "minimum": 1}}}
    assert both["schema"]["required"] == ["guard"]        # exactly one of actions and plan
    assert (
        "Instead of actions you may pass plan, which commits the remaining actions of the "
        "validated plan recorded in notes/validated_plan.json from its current position (all of "
        'them, or the next N with {"count":N}) under guard world_model or none, e.g. '
        '{"plan":{},"guard":{"type":"world_model"}}; give exactly one of actions and plan and '
        "leave the other out or null. The call is rejected and nothing is executed unless that "
        "plan is still current: world_model.py unchanged since it was validated, and the actions "
        "executed and frames observed since its start matching it. Every executed item is a "
        "scored environment action.") in both["description"]


def test_strict_schema_makes_the_new_fields_nullable_and_required() -> None:
    """Backends with strict tool schemas list every property as required; optional ones are
    nullable, so a model there sends actions=null with a plan and repeat=null without one."""
    from tycho.serving.public_backends import strict_tool_specs
    from tycho.workspace.agent_tools import tool_specs

    strict = strict_tool_specs(tool_specs(
        "generic", commit_repeat_max=MAX_ACTION_REPEAT, commit_plan=True))
    commit = next(t["schema"] for t in strict if t["name"] == "commit_actions")

    assert commit["required"] == ["actions", "plan", "guard"]
    assert commit["additionalProperties"] is False
    assert commit["properties"]["actions"]["type"] == ["array", "null"]
    plan = commit["properties"]["plan"]
    assert plan["type"] == ["object", "null"]
    assert plan["required"] == ["count"] and plan["additionalProperties"] is False
    assert plan["properties"]["count"]["type"] == ["integer", "null"]
    item = commit["properties"]["actions"]["items"]
    assert set(item["required"]) == {"action", "row", "col", "expect", "repeat"}
    assert item["properties"]["repeat"]["type"] == ["integer", "null"]
    assert commit["properties"]["guard"]["type"] == "object"       # still required, not nullable


# ---- the agent: commit machinery, tool result, trace, plan position ---------------------------

# ACTION1 advances the counter in cell (0, 0); ACTION2 does nothing; the level ends at GOAL.
WORLD_MODEL = dedent(
    """
    from dataclasses import dataclass
    import numpy as np

    TRANSITION_RETURNS_NEW_STATE = True
    GOAL = 4

    @dataclass
    class State:
        pos: int

    def init_state(grid, level):
        return State(pos=int(np.asarray(grid)[0, 0]))

    def actions(state):
        return [{"action": "ACTION1", "row": None, "col": None}]

    def transition(state, action):
        return State(pos=state.pos + (1 if action["action"] == "ACTION1" else 0))

    def render(state):
        return np.asarray([[state.pos, 0], [0, 0]], dtype=np.int16)

    def outcome(state):
        return "level_complete" if state.pos >= GOAL else "ongoing"
    """
).strip()

_ACTIONS = [GameAction.ACTION1, GameAction.ACTION2]


@contextmanager
def _agent(mode="single", **extra_env):
    old = dict(os.environ)
    for name in ("TYCHO_COMMIT_PLAN_REFERENCE", "TYCHO_AUTO_PLAN_RECORD",
                 "TYCHO_TRIGGER_INTERRUPT_UNGUARDED"):
        os.environ.pop(name, None)
    os.environ.update({
        "LLM_MODEL": "dummy", "LLM_BACKEND": "openai", "LLM_BASE_URL": "http://127.0.0.1:9",
        "LLM_API_KEY": "dummy", "MPLCONFIGDIR": "/tmp", "TYCHO_MODE": mode,
        "TYCHO_VISION": "0", "TYCHO_TEXT_GRID": "full", "TYCHO_ANIMATION_SUMMARY": "0",
        "TYCHO_SANDBOX_RUNTIME": "host", **extra_env,
    })
    try:
        from tycho.agent.agent import TychoAgent

        class ScriptedTycho(TychoAgent):
            """Replies come from `script`: one list of tool calls per model call."""

            def __init__(self):
                super().__init__()
                self.script: list[list[dict]] = []
                self.builder_reasons: list[str] = []

            def _invoke_builder(self, reason: str, *, reserve_calls: int = 0) -> str:
                self.builder_reasons.append(reason)
                return "World-model builder report (stub)"

            def _chat(self, call_type, max_tokens=None):
                calls = self.script.pop(0) if self.script else [_explicit(["ACTION1"])]
                return {"text": "", "tool_calls": [
                    {"id": f"c{i}", **call} for i, call in enumerate(calls)]}

        with TemporaryDirectory() as td:
            agent = ScriptedTycho()
            agent.reset("plan_reference", _ACTIONS, ws_root=td)
            yield agent
    finally:
        os.environ.clear()
        os.environ.update(old)


def _explicit(names, guard="none"):
    return {"name": "commit_actions", "input": {
        "actions": [{"action": name} for name in names], "guard": {"type": guard}}}


def _by_plan(guard="none", **plan):
    return {"name": "commit_actions", "input": {"plan": plan, "guard": {"type": guard}}}


def _write_model(source=WORLD_MODEL):
    return {"name": "write_file", "input": {"path": "world_model.py", "content": source}}


def _step(agent, pos, levels_completed=0):
    frame = SimpleNamespace(frame=[[[pos, 0], [0, 0]]], levels_completed=levels_completed,
                            state="NOT_FINISHED")
    return agent.choose_action([], frame, _ACTIONS)


def _tool_outputs(agent, name="commit_actions"):
    return [result["output"] for message in agent.history if message.get("role") == "tool"
            for result in message["results"] if result["name"] == name]


def _history_text(agent) -> str:
    out = []
    for message in agent.history:
        content = message.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            out.extend(part.get("text", "") for part in content if isinstance(part, dict))
    return "\n".join(out)


def _commit_trace(choice):
    return next(item for item in choice.reasoning["tool_trace"]
                if item.get("tool") == "commit_actions" and item.get("committed"))


def _record_plan(agent):
    """One explicit action, then a model edit whose feedback records the three-action plan."""
    agent.script = [[_explicit(["ACTION1"])]]
    _step(agent, 0)
    agent.script = [[_write_model()]]


def test_plan_reference_executes_the_recorded_plan_and_tracks_its_position() -> None:
    from tycho.harness.harness import _committed_action_from_reasoning

    with _agent("single") as agent:
        _record_plan(agent)
        agent.script.append([_by_plan("world_model", count=2)])
        first = _step(agent, 1)                       # edit (plan recorded), then plan count=2

        artifact = json.loads((agent.ws.dir / "notes" / "validated_plan.json").read_text())
        assert artifact["start"]["turn"] == 1 and artifact["plan_length"] == 3
        assert first.action == GameAction.ACTION1
        assert first.reasoning["commit_length"] == 2 and first.reasoning["commit_guard"] == "world_model"
        assert _tool_outputs(agent)[-1] == (
            "Action sequence committed. Its aggregate result is shown after completion or guard "
            "interruption. Committed 2 action(s) from the validated plan (actions 1-2 of 3): "
            "ACTION1 x2.")
        # The trace holds the primitives that are executed, plus what they were expanded from.
        trace = _commit_trace(first)
        assert trace["args"]["actions"] == [
            {"action": "ACTION1", "row": None, "col": None}] * 2
        assert trace["args"]["plan_reference"] == {
            "source": "notes/validated_plan.json", "start_index": 0, "count": 2,
            "requested_count": 2, "plan_length": 3,
        }
        assert _committed_action_from_reasoning(first.reasoning) == {"action": "ACTION1"}

        second = _step(agent, 2)                      # queued: no model call, guard passes
        assert second.reasoning["queued_action"] is True and second.action == GameAction.ACTION1

        agent.script = [[_by_plan("none")]]
        third = _step(agent, 3)                       # sequence done; the plan stands at 2/3

        text = _history_text(agent)
        assert "guard=world_model executed=2/2 stop=sequence_complete." in text
        assert ("Validated plan continuation: observed trajectory matches 2/3 action(s); next "
                "action is ACTION1.") in text
        assert _tool_outputs(agent)[-1].endswith(
            "Committed 1 action(s) from the validated plan (action 3 of 3): ACTION1.")
        assert _commit_trace(third)["args"]["plan_reference"]["start_index"] == 2
        assert third.reasoning["commit_length"] == 1


def test_plan_count_beyond_the_remaining_actions_commits_what_remains() -> None:
    with _agent("single") as agent:
        _record_plan(agent)
        agent.script.append([_by_plan("none", count=9)])
        choice = _step(agent, 1)

        assert choice.reasoning["commit_length"] == 3
        assert _tool_outputs(agent)[-1].endswith(
            "Committed 3 action(s) from the validated plan (actions 1-3 of 3; 9 requested, 3 "
            "remained): ACTION1 x3.")


def test_plan_reference_is_rejected_without_a_recorded_plan() -> None:
    with _agent("single") as agent:
        agent.script = [[_by_plan("none")], [_explicit(["ACTION2"])]]
        choice = _step(agent, 0)

        assert _tool_outputs(agent)[0] == (
            "Invalid commit_actions: plan cannot be committed: no validated plan is recorded "
            "(notes/validated_plan.json does not exist). Re-plan (python plan.py) or commit "
            "explicit actions. No action was committed.")
        assert choice.action == GameAction.ACTION2    # only the explicit commitment was executed
        assert choice.reasoning["commit_id"] == "commit_00001"
        invalid = [t for t in choice.reasoning["tool_trace"] if t.get("invalid")]
        assert len(invalid) == 1 and invalid[0]["args"] == {"plan": {}, "guard": {"type": "none"}}


def test_plan_reference_is_rejected_once_the_model_changed() -> None:
    with _agent("single") as agent:
        _record_plan(agent)
        agent.script.append([_explicit(["ACTION1"])])
        _step(agent, 1)                               # the plan is recorded, one action follows it
        # An edit that the feedback does not replace the plan for: a comment changes the bytes only.
        agent.ws.write_file("world_model.py", WORLD_MODEL + "\n# reviewed\n")
        agent.script = [[_by_plan("world_model")], [_explicit(["ACTION1"])]]
        _step(agent, 2)

        assert _tool_outputs(agent)[-2] == (
            "Invalid commit_actions: plan cannot be committed: world_model.py changed after the "
            "plan was validated, so the plan is out of date. Re-plan (python plan.py) or commit "
            "explicit actions. No action was committed.")


def test_plan_reference_is_rejected_when_other_actions_were_executed() -> None:
    with _agent("single") as agent:
        _record_plan(agent)
        agent.script.append([_explicit(["ACTION2"])])  # not the plan's first action
        _step(agent, 1)
        agent.script = [[_by_plan("none")], [_explicit(["ACTION1"])]]
        _step(agent, 1)

        assert _tool_outputs(agent)[-2] == (
            "Invalid commit_actions: plan cannot be committed: the actions executed since the "
            "plan's start differ from it from action 1/3 on, so its remaining actions no longer "
            "apply. Re-plan (python plan.py) or commit explicit actions. No action was committed.")


def test_plan_reference_is_rejected_when_the_observed_frame_diverged() -> None:
    with _agent("single") as agent:
        _record_plan(agent)
        agent.script.append([_explicit(["ACTION1"])])
        _step(agent, 1)
        agent.script = [[_by_plan("none")], [_explicit(["ACTION1"])]]
        _step(agent, 7)                               # the plan predicted 2 in cell (0, 0)

        assert _tool_outputs(agent)[-2] == (
            "Invalid commit_actions: plan cannot be committed: the observed frame diverged from "
            "the plan's prediction after 1/3 planned action(s). Re-plan (python plan.py) or commit "
            "explicit actions. No action was committed.")


def test_plan_reference_under_a_sparse_guard_is_rejected_by_the_agent() -> None:
    with _agent("single") as agent:
        _record_plan(agent)
        agent.script.append([_by_plan("sparse")])
        agent.script.append([_explicit(["ACTION1"])])
        _step(agent, 1)

        assert "plan cannot be combined with guard.type=sparse" in _tool_outputs(agent)[-2]


def test_builder_owned_policy_is_told_to_commit_explicit_actions() -> None:
    from tycho.workspace.sandbox import SandboxResult

    with _agent("trigger") as agent:
        # the model check gives no verdict: its probe prints nothing
        agent.exec._run_python_result = lambda code, timeout=15: SandboxResult("", "", 0)
        agent.script = [[_by_plan("none")], [_explicit(["ACTION1"])]]
        _step(agent, 0)

        assert _tool_outputs(agent)[0] == (
            "Invalid commit_actions: plan cannot be committed: no validated plan is recorded "
            "(notes/validated_plan.json does not exist). Commit explicit actions. No action was "
            "committed.")


def test_repeat_executes_each_repetition_as_its_own_action() -> None:
    with _agent("no_world_model") as agent:
        agent.script = [[{"name": "commit_actions", "input": {
            "actions": [{"action": "ACTION1", "repeat": 3}], "guard": {"type": "none"}}}]]
        first = _step(agent, 0)

        assert first.reasoning["commit_length"] == 3
        assert _tool_outputs(agent)[-1] == (
            "Action sequence committed. Its aggregate result is shown after completion or guard "
            "interruption. Committed 3 action(s) after expanding repeat: ACTION1 x3.")
        trace = _commit_trace(first)
        assert trace["args"]["actions"] == [{"action": "ACTION1", "row": None, "col": None}] * 3
        assert trace["args"]["requested_actions"] == [{"action": "ACTION1", "repeat": 3}]
        assert [_step(agent, pos).reasoning["commit_index"] for pos in (1, 2)] == [1, 2]
        _step(agent, 3)
        assert "executed=3/3 stop=sequence_complete." in _history_text(agent)


def test_explicit_commitments_keep_their_tool_result_and_trace() -> None:
    with _agent("single") as agent:
        agent.script = [[_explicit(["ACTION1", "ACTION2"])]]
        choice = _step(agent, 0)

        assert _tool_outputs(agent)[-1] == (
            "Action sequence committed. Its aggregate result is shown after completion or guard "
            "interruption.")
        assert set(_commit_trace(choice)["args"]) == {"actions", "guard", "commit_id"}


# ---- a run through the game loop, exported and replayed ----------------------------------------

class _CounterEnv:
    """The game WORLD_MODEL describes: ACTION1 counts up in cell (0, 0); the game is won at 4."""

    GOAL = 4

    def __init__(self):
        self.pos = 0
        self.steps: list[str] = []
        self.observation_space = self._frame()

    def _frame(self):
        from arcengine import GameState

        won = self.pos >= self.GOAL
        return SimpleNamespace(
            frame=[[[self.pos, 0], [0, 0]]], levels_completed=int(won),
            state=GameState.WIN if won else GameState.NOT_FINISHED, available_actions=[1, 2])

    def reset(self):
        self.pos = 0
        return self._frame()

    def step(self, action, data=None, reasoning=None):
        self.steps.append(action.name)
        self.pos += 1 if action == GameAction.ACTION1 else 0
        return self._frame()


class _CounterArcade:
    instances: list = []

    def __init__(self, **kwargs):
        self.envs: list[_CounterEnv] = []
        _CounterArcade.instances.append(self)

    def make(self, game_id, seed=0, scorecard_id=None):
        self.envs.append(_CounterEnv())
        return self.envs[-1]

    def create_scorecard(self, **kwargs):
        return "scorecard-test"

    def close_scorecard(self, scorecard_id=None):
        return SimpleNamespace(score=100.0)


def test_a_run_with_a_plan_reference_exports_and_replays(tmp_path, monkeypatch) -> None:
    """The trace of a commitment by reference holds the executed primitives, so the exported
    trace replays through the engine like any other."""
    from dataclasses import asdict

    from tycho.harness import submission_replay as sr
    from tycho.harness.harness import _committed_action_from_reasoning, run_env

    with _agent("single") as agent:
        agent.script = [
            [_explicit(["ACTION1"])],                 # turn 0: one explicit action
            [_write_model()],                         # turn 1: the edit feedback records the plan
            [_by_plan("world_model")],                #         all three remaining actions
        ]
        arcade = _CounterArcade()
        record = run_env(agent, arcade, "cg00-test", [4], keep_frames=True,
                         ws_root=str(tmp_path / "ws"))

    assert record.error is None and record.final_state == "GameState.WIN"
    assert arcade.envs[0].steps == ["ACTION1"] * 4
    assert agent.script == []                         # three model calls decided four actions
    steps = record.trace
    assert [s["action"] for s in steps] == ["ACTION1"] * 4
    by_reference = next(
        item for item in steps[1]["reasoning"]["tool_trace"]
        if item.get("tool") == "commit_actions" and item.get("committed"))
    assert by_reference["args"]["plan_reference"]["count"] == 3
    assert len(by_reference["args"]["actions"]) == 3
    assert [s["reasoning"]["commit_index"] for s in steps[1:]] == [0, 1, 2]
    assert steps[2]["reasoning"]["queued_action"] is True and not steps[2]["reasoning"]["tool_trace"]
    # What the resume path reads back from a step's reasoning is the action that was executed.
    assert all(
        _committed_action_from_reasoning(s["reasoning"]) == {"action": "ACTION1"} for s in steps)

    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"seed": 0, "model": "dummy"}))
    (run / "game_cg00.json").write_text(json.dumps(asdict(record), default=str))
    exported = sr.export_trace(run, tmp_path / "trace.json")
    assert [a["action"] for a in exported["games"][0]["actions"]] == ["ACTION1"] * 4

    _CounterArcade.instances.clear()
    monkeypatch.setattr(sr, "Arcade", _CounterArcade)
    manifest = sr.replay_trace(tmp_path / "trace.json", tmp_path / "replay", mode="offline")

    assert manifest["completed_games"] == ["cg00"] and manifest["failed"] is None
    assert manifest["closed"] is True
    replayed = _CounterArcade.instances[-1].envs[0]
    assert replayed.steps == ["ACTION1"] * 4 and replayed.pos == _CounterEnv.GOAL


@pytest.mark.parametrize(
    ("interrupt", "stop", "executed", "builder_runs"),
    [("0", "sequence_complete", 3, 1), ("1", "trigger_world_model_mismatch", 1, 3)],
)
def test_trigger_policy_through_the_game_loop_with_the_real_model_check(
    tmp_path, interrupt, stop, executed, builder_runs
) -> None:
    """The seed model predicts nothing right, so the real check fails after every action. An
    unguarded sequence runs to its end with one builder run after it; with
    TYCHO_TRIGGER_INTERRUPT_UNGUARDED=1 it is cut after one action, as before."""
    from tycho.harness.harness import run_env

    with _agent("trigger", TYCHO_TRIGGER_INTERRUPT_UNGUARDED=interrupt) as agent:
        agent.script = [[_explicit(["ACTION1"] * 3)]]
        arcade = _CounterArcade()
        record = run_env(agent, arcade, "cg00-test", [10], keep_frames=True,
                         ws_root=str(tmp_path / "ws"))

    assert record.error is None and arcade.envs[0].steps == ["ACTION1"] * 4
    first = next(step["reasoning"]["previous_commit_result"] for step in record.trace
                 if step["reasoning"].get("previous_commit_result"))
    assert first["stop_reason"] == stop and len(first["observations"]) == executed
    assert len(agent.builder_reasons) == builder_runs
    probes = [step["reasoning"].get("wm_probe") for step in record.trace]
    if interrupt == "0":
        assert first["trigger_check"]["failed_after_action"] == 1
        assert first["trigger_check"]["cause"] == "dynamics"
        assert [p and p["probe_status"] for p in probes] == [None, "ok", "not_run", "ok"]
        assert probes[1]["builder"] == "deferred_to_sequence_end" and probes[3]["fired"] is True
    else:
        assert "trigger_check" not in first
        assert [p and p["fired"] for p in probes] == [None, True, True, True]


def test_a_deferred_builder_run_survives_a_resume_through_the_journal(tmp_path) -> None:
    """A worker is interrupted while an unguarded sequence with a recorded check failure is
    still queued. The resumed worker finishes the sequence and runs the builder once."""
    from tycho.harness.harness import run_env
    from tycho.harness.resume import GameJournal

    journal = GameJournal(tmp_path / "resume" / "cg00")
    ws_root = str(tmp_path / "ws")
    with _agent("trigger") as agent:
        agent.script = [[_explicit(["ACTION1"] * 3)]]
        asked = []
        agent.is_done = lambda frames, frame: len(asked.append(1) or asked) > 2
        first = run_env(agent, _CounterArcade(), "cg00-test", [10], keep_frames=True,
                        ws_root=ws_root, journal=journal)
        assert len(first.trace) == 2 and agent.builder_reasons == []
        assert agent.snapshot_state()["pending_commit"]["trigger_check"]["failed_after_action"] == 1

    with _agent("trigger") as resumed:
        second = run_env(resumed, _CounterArcade(), "cg00-test", [10], keep_frames=True,
                         ws_root=ws_root, journal=journal)

    assert second.error is None and len(second.trace) == 4
    assert len(resumed.builder_reasons) == 1
    third, fourth = second.trace[2]["reasoning"], second.trace[3]["reasoning"]
    assert (third["commit_id"], third["commit_index"]) == ("commit_00001", 2)
    assert third["wm_probe"]["probe_status"] == "not_run"
    assert fourth["commit_id"] == "commit_00002" and fourth["wm_probe"]["fired"] is True
    assert fourth["previous_commit_result"]["trigger_check"]["failed_after_action"] == 1


# ---- where the shorthand is offered -----------------------------------------------------------

def _offered(agent):
    schema = next(s["schema"] for s in agent._tools_spec if s["name"] == "commit_actions")
    return ("repeat" in schema["properties"]["actions"]["items"]["properties"],
            "plan" in schema["properties"])


@pytest.mark.parametrize(
    ("mode", "plan_offered"),
    [("single", True), ("orchestrator", True), ("trigger", True), ("no_world_model", False)],
)
def test_plan_is_offered_only_where_a_trackable_plan_can_exist(mode, plan_offered) -> None:
    with _agent(mode) as agent:
        assert _offered(agent) == (True, plan_offered)
        assert ("An action item may carry `repeat` to execute it several times; each repetition "
                "is scored and guarded as its own action.") in agent._sys
        plan_sentence = (
            "To execute a validated plan without retyping it, pass `plan` instead of `actions` "
            '(`{}` for all remaining actions, `{"count": N}` for the next N): the harness takes '
            "them from `notes/validated_plan.json` at the plan's current position, and rejects "
            "the call without executing anything when that plan is no longer current.")
        assert (plan_sentence in agent._sys) is plan_offered


def test_plan_passed_where_it_is_not_offered_is_rejected() -> None:
    with _agent("no_world_model") as agent:
        agent.script = [[_by_plan("none")], [_explicit(["ACTION1"])]]
        _step(agent, 0)

        assert _tool_outputs(agent)[0] == (
            "Invalid commit_actions: plan is unavailable in this mode, which records no validated "
            "plan. Commit explicit actions. No action was committed.")


@pytest.mark.parametrize("mode", ["single", "orchestrator", "trigger", "no_world_model"])
def test_switch_off_restores_the_earlier_tool_and_prompt(mode) -> None:
    from tycho.workspace.agent_tools import _SCHEMAS

    with _agent(mode, TYCHO_COMMIT_PLAN_REFERENCE="0") as agent:
        assert _offered(agent) == (False, False)
        schema = next(s["schema"] for s in agent._tools_spec if s["name"] == "commit_actions")
        assert schema["required"] == _SCHEMAS["commit_actions"]["required"] == ["actions", "guard"]
        description = next(
            s["description"] for s in agent._tools_spec if s["name"] == "commit_actions")
        assert "repeat" not in description and "plan" not in description
        assert "`repeat`" not in agent._sys and "pass `plan`" not in agent._sys
        # A repeat that is sent anyway is ignored, as an unknown field always was.
        agent.script = [[{"name": "commit_actions", "input": {
            "actions": [{"action": "ACTION1", "repeat": 5}], "guard": {"type": "none"}}}]]
        choice = _step(agent, 0)
        assert choice.reasoning["commit_length"] == 1


def test_commit_plan_reference_setting_is_registered_and_recorded(monkeypatch) -> None:
    from tycho.config.run_config import BUILTIN_CONFIG_KEYS, _BY_ENV, _flatten, recorded_config
    from tycho.config.settings import TychoSettings

    name = "TYCHO_COMMIT_PLAN_REFERENCE"
    monkeypatch.delenv(name, raising=False)
    assert TychoSettings.from_env().commit_plan_reference is True
    key = _BY_ENV[name]
    assert key.default == "1" and key.boolean and key.section == "orchestration"
    assert key in BUILTIN_CONFIG_KEYS
    assert _flatten({"orchestration": {"commit_plan_reference": False}}) == {name: False}
    recorded = recorded_config()
    assert recorded["by_section"]["orchestration"][name] == {"value": "1", "source": "default"}

    monkeypatch.setenv(name, "0")
    assert TychoSettings.from_env().commit_plan_reference is False
    recorded = recorded_config()
    assert recorded["by_section"]["orchestration"][name] == {"value": "0", "source": "env"}
