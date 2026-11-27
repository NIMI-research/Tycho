"""Trigger-mode builder dispatch, driven with synthetic frames and no model calls.

Covers which harness events fire the builder (a real level completion vs. a reset back to turn 0 of
a level above 0), what a probe without a verdict does, and the turn label of GAME_OVER evidence.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from arcengine import GameAction

from tycho.workspace.sandbox import SandboxError, SandboxResult


@contextmanager
def _trigger_agent(**extra_env):
    old = dict(os.environ)
    os.environ.pop("TYCHO_TRIGGER_INTERRUPT_UNGUARDED", None)
    os.environ.update({
        "LLM_MODEL": "dummy",
        "LLM_BACKEND": "openai",
        "LLM_BASE_URL": "http://127.0.0.1:9",
        "LLM_API_KEY": "dummy",
        "MPLCONFIGDIR": "/tmp",
        "TYCHO_MODE": "trigger",
        "TYCHO_VISION": "0",
        "TYCHO_TEXT_GRID": "full",
        "TYCHO_ANIMATION_SUMMARY": "0",
        "TYCHO_SANDBOX_RUNTIME": "host",
        **extra_env,
    })
    try:
        from tycho.agent.agent import TychoAgent

        class StubTycho(TychoAgent):
            def __init__(self):
                super().__init__()
                self.builder_reasons: list[str] = []
                self.action_prompts: list[str] = []

            def _invoke_builder(self, reason: str, *, reserve_calls: int = 0) -> str:
                self.builder_reasons.append(reason)
                return "World-model builder report (stub): confidence: high"

            def _chat(self, call_type, max_tokens=None):
                content = self.history[-1].get("content") if self.history else ""
                if isinstance(content, list):
                    content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
                self.action_prompts.append(content if isinstance(content, str) else "")
                return {"text": "act", "tool_calls": [
                    {"id": "a1", "name": "take_action", "input": {"action": "ACTION1"}},
                ]}

        with TemporaryDirectory() as td:
            agent = StubTycho()
            agent.reset("trigger_dispatch", [GameAction.ACTION1], ws_root=td)
            yield agent
    finally:
        os.environ.clear()
        os.environ.update(old)


@pytest.fixture
def trigger_agent():
    with _trigger_agent() as agent:
        yield agent


@pytest.fixture
def interrupting_trigger_agent():
    """The earlier behaviour: a failed model check ends a queued sequence under every guard."""
    with _trigger_agent(TYCHO_TRIGGER_INTERRUPT_UNGUARDED="1") as agent:
        yield agent


def _frame(grid, levels_completed=0):
    return SimpleNamespace(frame=[grid], levels_completed=levels_completed, state="NOT_FINISHED")


def _step(agent, grid, levels_completed=0):
    return agent.choose_action([], _frame(grid, levels_completed), [GameAction.ACTION1])


def _probe_says(agent, stdout="DYN:ACCURATE\nOUTCOME:ok\n", **kwargs):
    result = stdout if isinstance(stdout, BaseException) else SandboxResult(
        stdout, "", kwargs.get("returncode", 0), timed_out=kwargs.get("timed_out", False)
    )

    def run(code, timeout=15):
        if isinstance(result, BaseException):
            raise result
        return result

    agent.exec._run_python_result = run


def _reach_level_one(agent):
    """Solve level 0 with one action and take the first action of level 1."""
    _probe_says(agent)
    first = _step(agent, [[0, 0], [1, 1]])
    agent.ws.record_solved(0, first.action.name)
    agent.ws.record_terminal(0, [[0, 0], [2, 2]], action=first.action.name)
    _step(agent, [[3, 3], [4, 4]], levels_completed=1)
    assert agent.level == 1 and agent.turn_in_level == 1


def test_level_start_fires_once_for_a_completed_level(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    assert len(agent.builder_reasons) == 1
    assert "level 1 just started" in agent.builder_reasons[0]
    assert "just-finished level is now an observed terminal" in agent.builder_reasons[0]


def test_actor_reset_on_a_later_level_does_not_fire_level_start(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    agent.builder_reasons.clear()

    agent.note_actor_reset()
    choice = _step(agent, [[3, 3], [4, 4]], levels_completed=1)

    assert (agent.level, agent.turn_in_level) == (1, 1)
    assert agent.builder_reasons == []
    assert "wm_probe" not in choice.reasoning   # turn 0: no transition, no probe


def test_game_over_reset_on_a_later_level_fires_only_the_game_over_cause(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    _step(agent, [[3, 3], [5, 5]], levels_completed=1)
    agent.builder_reasons.clear()

    agent.note_external_reset({
        "level": 1, "turn": 7, "level_action_count": 7, "action": "ACTION1",
        "row": None, "col": None, "state": "GAME_OVER",
    })
    _step(agent, [[3, 3], [4, 4]], levels_completed=1)

    assert len(agent.builder_reasons) == 1
    assert "GAME_OVER RESET" in agent.builder_reasons[0]
    assert "fresh start of the SAME level, not a new level" in agent.builder_reasons[0]
    assert "just started" not in agent.builder_reasons[0]

    # the attempt after the reset is ordinary play again: nothing fires on an accurate model
    agent.builder_reasons.clear()
    _step(agent, [[3, 3], [5, 5]], levels_completed=1)
    assert agent.builder_reasons == []


def test_game_over_evidence_names_the_frame_of_the_failed_attempt(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    _step(agent, [[3, 3], [5, 5]], levels_completed=1)      # acts from the turn 1 frame
    # The harness count includes earlier attempts and resets and matches no frame of this attempt.
    agent.note_external_reset({
        "level": 1, "turn": 7, "level_action_count": 7, "action": "ACTION1",
        "row": None, "col": None, "state": "GAME_OVER",
    })
    assert agent._pending_game_over_event["attempt_turn"] == 1
    assert agent._pending_game_over_event["turn"] == 7
    _step(agent, [[3, 3], [4, 4]], levels_completed=1)

    texts = [
        part.get("text", "")
        for message in agent.history if isinstance(message.get("content"), list)
        for part in message["content"] if isinstance(part, dict)
    ]
    evidence = next(text for text in texts if "[GAME_OVER evidence]" in text)
    assert ("caused API GAME_OVER on level 1, committed from the turn 1 frame of that attempt. "
            in evidence)
    assert "turn 7" not in evidence
    assert "level_1/death_007.json" in evidence     # evidence files keep their recorded names


def test_recorded_attempt_turn_takes_precedence_over_the_agent_fallback(trigger_agent) -> None:
    agent = trigger_agent
    _reach_level_one(agent)
    agent.note_external_reset({"level": 1, "turn": 9, "action": "ACTION1", "attempt_turn": 0})
    assert agent._pending_game_over_event["attempt_turn"] == 0


@pytest.mark.parametrize(
    ("probe", "kwargs", "status"),
    [
        ("", {"returncode": -1, "timed_out": True}, "timeout"),
        ("partial garbage", {}, "unparsable"),
        (SandboxError("container runtime is not available"), {}, "error"),
    ],
)
def test_probe_without_verdict_does_not_fire_and_is_recorded(
    trigger_agent, probe, kwargs, status
) -> None:
    agent = trigger_agent
    _probe_says(agent)
    _step(agent, [[0, 0], [1, 1]])
    _probe_says(agent, probe, **kwargs)

    choice = _step(agent, [[0, 0], [2, 2]])       # must not raise, must not fire

    assert agent.builder_reasons == []
    assert choice.action.name == "ACTION1"
    assert choice.reasoning["wm_probe"]["probe_status"] == status
    assert choice.reasoning["wm_probe"]["fired"] is False
    assert agent.dispatcher.probe_status_counts == {status: 1}
    assert agent.snapshot_state()["dispatcher"]["probe_status_counts"] == {status: 1}


def test_mismatch_verdict_fires_with_what_was_checked(trigger_agent) -> None:
    agent = trigger_agent
    _probe_says(agent)
    _step(agent, [[0, 0], [1, 1]])
    _step(agent, [[0, 0], [2, 2]])
    _probe_says(
        agent,
        'DETAIL:{"reason":"mismatch","level":0,"turn":1,"action":"ACTION1",'
        '"matched":1,"evaluated":2}\nDYN:INACCURATE\nOUTCOME:skip\n',
    )

    choice = _step(agent, [[0, 0], [3, 3]])

    assert len(agent.builder_reasons) == 1
    assert "the first failing transition is level 0 resulting frame turn 1 (action ACTION1)" in agent.builder_reasons[0]
    assert choice.reasoning["wm_probe"] == {
        "probe_status": "ok", "dynamics_inaccurate": True,
        "outcome_divergence": None, "fired": True,
    }


def _history_text(agent) -> str:
    out = []
    for message in agent.history:
        content = message.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            out.extend(part.get("text", "") for part in content if isinstance(part, dict))
    return "\n".join(out)


_MISMATCH = (
    'DETAIL:{"reason":"mismatch","level":0,"turn":1,"action":"ACTION1",'
    '"matched":0,"evaluated":1}\nDYN:INACCURATE\nOUTCOME:skip\n'
)


def _commits(agent, n, guard=None, **item):
    """Make the actor's next reply a commitment of n ACTION1 items."""
    agent._chat = lambda call_type, max_tokens=None: {"text": "", "tool_calls": [{
        "id": "c1", "name": "commit_actions",
        "input": {"actions": [{"action": "ACTION1", **item}] * n,
                  "guard": guard or {"type": "none"}},
    }]}


def _count_probes(agent, stdout=_MISMATCH, **kwargs):
    """Like _probe_says, and returns the list every probe run is appended to."""
    runs: list[int] = []
    _probe_says(agent, stdout, **kwargs)
    inner = agent.exec._run_python_result

    def run(code, timeout=15):
        runs.append(agent.turn_in_level)
        return inner(code, timeout=timeout)

    agent.exec._run_python_result = run
    return runs


def test_failed_check_does_not_interrupt_a_sequence_without_a_world_model_guard(trigger_agent) -> None:
    """Guard `none`: the sequence runs to its end, then the builder runs once."""
    agent = trigger_agent
    _probe_says(agent)
    _commits(agent, 4)
    _step(agent, [[0, 0], [1, 1]])                       # queues four actions, emits the first
    probes = _count_probes(agent)

    second = _step(agent, [[0, 0], [2, 2]])              # result of action 1: the check fails
    assert agent.builder_reasons == []
    assert second.reasoning["commit_index"] == 1 and second.reasoning["queued_action"] is True
    assert second.reasoning["wm_probe"] == {
        "probe_status": "ok", "dynamics_inaccurate": True, "outcome_divergence": None,
        "fired": True, "builder": "deferred_to_sequence_end",
    }
    assert agent._pending_commit["trigger_check"]["failed_after_action"] == 1

    third = _step(agent, [[0, 0], [3, 3]])               # result of action 2: no check is run
    fourth = _step(agent, [[0, 0], [4, 4]])              # result of action 3: no check is run
    assert agent.builder_reasons == []
    assert third.reasoning["wm_probe"] == {
        "probe_status": "not_run", "fired": False, "builder": "deferred_to_sequence_end"}
    assert fourth.reasoning["commit_index"] == 3
    assert probes == [1]

    _commits(agent, 1)
    after = _step(agent, [[0, 0], [5, 5]])               # result of action 4: the sequence ended

    assert probes == [1, 4]                              # checked again on the evidence as of now
    assert len(agent.builder_reasons) == 1               # one run, not one per failed action
    assert "[auto-trigger #1 this level]" in agent.builder_reasons[0]
    assert after.reasoning["wm_probe"]["fired"] is True
    result = _history_text(agent)
    assert "executed=4/4 stop=sequence_complete." in result
    assert "trigger_world_model_mismatch" not in result
    assert ("The automatic world-model check failed after action 1 of this sequence; the "
            "sequence was not interrupted and the later actions were not checked. The builder "
            "runs once before your next decision, on the evidence up to the end of the sequence, "
            "and may change world_model.py; its report follows.") in result
    # The builder's report follows the sequence result in the transcript.
    assert result.index("The automatic world-model check failed") < result.index(
        "[auto world-model builder fired")
    assert agent.dispatcher.probe_status_counts == {"ok": 2, "not_run": 2}


def test_sparse_stop_after_a_recorded_failure_runs_the_builder_once(trigger_agent) -> None:
    """Guard `sparse` continues past the failed check and still stops on its own mismatch."""
    agent = trigger_agent
    _probe_says(agent)
    _commits(agent, 4, guard={"type": "sparse"}, expect=[{"row": 0, "col": 0, "value": 0}])
    _step(agent, [[0, 0], [1, 1]])
    probes = _count_probes(agent)

    _step(agent, [[0, 0], [2, 2]])                       # check fails, expectation holds
    assert agent.builder_reasons == []
    assert agent._pending_commit["trigger_check"]["failed_after_action"] == 1
    _commits(agent, 1)
    _step(agent, [[9, 0], [3, 3]])                       # the sparse expectation fails here

    assert len(agent.builder_reasons) == 1
    assert probes == [1, 2]
    result = _history_text(agent)
    assert "guard=sparse executed=2/4 stop=sparse_mismatch." in result
    assert "The remaining 2 action(s) were not executed." in result
    assert "The automatic world-model check failed after action 1 of this sequence" in result


def test_failed_check_still_ends_a_world_model_guarded_sequence(trigger_agent, monkeypatch) -> None:
    """Unchanged: under the world_model guard the failed check ends the sequence at once."""
    from tycho.agent import agent as A

    agent = trigger_agent
    _probe_says(agent)
    _commits(agent, 3)
    _step(agent, [[0, 0], [1, 1]])
    # Turn the queued sequence into a world-model-guarded one whose own comparison passes.
    agent._pending_commit["guard"] = "world_model"
    agent._pending_commit["prediction_artifact"] = ".tycho_commits/test"
    monkeypatch.setattr(A, "evaluate_world_model_prediction", lambda *a, **k: {"ok": True})
    _probe_says(agent, _MISMATCH)

    _step(agent, [[0, 0], [2, 2]])

    result = _history_text(agent)
    assert "guard=world_model executed=1/3 stop=trigger_world_model_mismatch." in result
    assert "The remaining 2 action(s) were not executed." in result
    assert "The automatic world-model check failed after action" not in result
    assert len(agent.builder_reasons) == 1


def test_level_completion_inside_the_sequence_leaves_the_run_to_the_level_start(trigger_agent) -> None:
    agent = trigger_agent
    _probe_says(agent)
    _commits(agent, 4)
    _step(agent, [[0, 0], [1, 1]])
    _probe_says(agent, _MISMATCH)
    second = _step(agent, [[0, 0], [2, 2]])              # check fails after action 1, deferred
    assert agent.builder_reasons == []
    agent.ws.record_solved(0, second.action.name)
    agent.ws.record_terminal(0, [[0, 0], [7, 7]], action=second.action.name)
    _commits(agent, 1)

    _step(agent, [[3, 3], [4, 4]], levels_completed=1)   # action 2 completed the level

    assert (agent.level, agent.turn_in_level) == (1, 1)
    assert len(agent.builder_reasons) == 1               # the level-start run, and no second one
    assert "level 1 just started" in agent.builder_reasons[0]
    assert agent._pending_commit is None or "trigger_check" not in agent._pending_commit


def test_game_over_inside_the_sequence_leaves_the_run_to_the_reset(trigger_agent) -> None:
    agent = trigger_agent
    _probe_says(agent)
    _commits(agent, 4)
    _step(agent, [[0, 0], [1, 1]])
    _probe_says(agent, _MISMATCH)
    _step(agent, [[0, 0], [2, 2]])                       # check fails after action 1, deferred
    assert agent.builder_reasons == []

    # Action 2 is fatal: the harness reports the terminal frame, resets, and asks again.
    fatal = SimpleNamespace(frame=[[[0, 0], [9, 9]]], levels_completed=0, state="GAME_OVER")
    agent.note_final_observation(fatal)
    agent.note_external_reset({
        "level": 0, "turn": 2, "level_action_count": 2, "action": "ACTION1",
        "row": None, "col": None, "state": "GAME_OVER",
    })
    _commits(agent, 1)
    _step(agent, [[0, 0], [1, 1]])

    assert len(agent.builder_reasons) == 1               # the reset run, and no second one
    assert "GAME_OVER RESET" in agent.builder_reasons[0]
    result = _history_text(agent)
    assert "executed=2/4 stop=game_over." in result
    assert "The automatic world-model check failed after action 1 of this sequence" in result


def test_recorded_failure_runs_the_builder_when_the_last_probe_has_no_verdict(trigger_agent) -> None:
    agent = trigger_agent
    _probe_says(agent)
    _commits(agent, 2)
    _step(agent, [[0, 0], [1, 1]])
    _probe_says(agent, _MISMATCH)
    _step(agent, [[0, 0], [2, 2]])                       # check fails after action 1, deferred
    _probe_says(agent, "", returncode=-1, timed_out=True)
    _commits(agent, 1)

    choice = _step(agent, [[0, 0], [3, 3]])              # sequence ended; this probe timed out

    assert len(agent.builder_reasons) == 1
    assert "the first failing transition is level 0 resulting frame turn 1" in agent.builder_reasons[0]
    assert choice.reasoning["wm_probe"] == {
        "probe_status": "timeout", "dynamics_inaccurate": False, "outcome_divergence": None,
        "fired": False, "builder": "run_for_recorded_failure",
    }


def test_unavailable_next_action_after_a_recorded_failure_runs_the_builder(trigger_agent) -> None:
    agent = trigger_agent
    _probe_says(agent)
    _commits(agent, 4)
    _step(agent, [[0, 0], [1, 1]])
    _probe_says(agent, _MISMATCH)
    _step(agent, [[0, 0], [2, 2]])
    assert agent.builder_reasons == []
    agent._chat = lambda call_type, max_tokens=None: {"text": "", "tool_calls": [{
        "id": "c2", "name": "commit_actions",
        "input": {"actions": [{"action": "ACTION2"}], "guard": {"type": "none"}},
    }]}

    # ACTION1 is no longer offered, so the queued suffix cannot continue.
    agent.choose_action([], _frame([[0, 0], [3, 3]]), [GameAction.ACTION2])

    assert len(agent.builder_reasons) == 1
    result = _history_text(agent)
    assert "executed=2/4 stop=next_action_unavailable:ACTION1." in result
    assert "The automatic world-model check failed after action 1 of this sequence" in result


def test_a_deferred_builder_run_survives_a_resume(trigger_agent) -> None:
    """The recorded failure travels with the queued sequence in the resumable state."""
    import copy
    import json

    agent = trigger_agent
    _probe_says(agent)
    _commits(agent, 3)
    _step(agent, [[0, 0], [1, 1]])
    _probe_says(agent, _MISMATCH)
    _step(agent, [[0, 0], [2, 2]])                       # check fails after action 1, deferred
    snapshot = json.loads(json.dumps(agent.snapshot_state()))
    assert snapshot["pending_commit"]["trigger_check"]["failed_after_action"] == 1

    # A resumed worker: fresh in-memory state, same workspace, restored snapshot.
    agent._pending_commit = None
    agent.dispatcher = type(agent.dispatcher)()
    agent.restore_state(copy.deepcopy(snapshot))
    probes = _count_probes(agent, "", returncode=-1, timed_out=True)

    _step(agent, [[0, 0], [3, 3]])                       # action 2's result: still queued
    assert agent.builder_reasons == [] and probes == []
    _commits(agent, 1)
    _step(agent, [[0, 0], [4, 4]])                       # action 3's result: the sequence ended

    assert len(agent.builder_reasons) == 1
    assert "the first failing transition is level 0 resulting frame turn 1" in agent.builder_reasons[0]


def test_the_earlier_interrupting_behaviour_is_selectable(interrupting_trigger_agent) -> None:
    """TYCHO_TRIGGER_INTERRUPT_UNGUARDED=1: a failed check ends a queued sequence under `none`."""
    agent = interrupting_trigger_agent
    _probe_says(agent)
    _commits(agent, 3)
    _step(agent, [[0, 0], [1, 1]])                       # queues three actions, emits the first
    _probe_says(agent, _MISMATCH)

    _step(agent, [[0, 0], [2, 2]])                       # its result arrives; the check fails

    result = _history_text(agent)
    assert "executed=1/3 stop=trigger_world_model_mismatch." in result
    assert "The remaining 2 action(s) were not executed." in result
    assert "The automatic world-model check failed after action" not in result
    assert len(agent.builder_reasons) == 1

    # The system prompt names this stop next to the guard list and in the builder paragraph.
    assert ("In this mode it also stops a queued sequence under any guard, `none` included, when "
            "the automatic world-model check fails after an executed action and the builder runs; "
            "the remaining actions are not executed and must be committed again.") in agent._sys
    assert ("the rest of a committed sequence is not executed, under any guard including `none` "
            "(the sequence result reports `stop=trigger_world_model_mismatch`)") in agent._sys
    assert "is not interrupted by a failed check" not in agent._sys
    description = next(
        spec["description"] for spec in agent._tools_spec if spec["name"] == "commit_actions"
    )
    assert ("none executes open-loop. In this mode the harness also checks the builder's world "
            "model after every executed action: when that check fails, the builder runs and the "
            "rest of the sequence is not executed under any guard, none included "
            "(stop=trigger_world_model_mismatch); commit the remaining actions again if they "
            "still apply.") in description


def test_prompt_and_tool_describe_the_deferred_builder_run(trigger_agent) -> None:
    agent = trigger_agent
    assert ("when that check fails, the builder runs before your next decision. A sequence "
            "committed under guard `none` or `sparse` is not interrupted by a failed check: it "
            "runs to its ordinary end or stop, the builder then runs once on the evidence up to "
            "that point, and the sequence result names the action after which the check failed. "
            "Under guard `world_model` a failed check ends the sequence even when the guard's own "
            "comparison passed (the sequence result reports `stop=trigger_world_model_mismatch`); "
            "commit the remaining actions again if they still apply. The builder's report is "
            "advisory") in agent._sys
    assert ("In this mode it also stops a sequence queued under the `world_model` guard when the "
            "automatic world-model check fails after an executed action; the remaining actions "
            "are not executed and must be committed again. Under the other guards a failed check "
            "does not interrupt the sequence, and the builder runs once after it.") in agent._sys
    assert "under any guard" not in agent._sys
    description = next(
        spec["description"] for spec in agent._tools_spec if spec["name"] == "commit_actions"
    )
    assert ("none executes open-loop. In this mode the harness also checks the builder's world "
            "model after every executed action. Under none or sparse a failed check does not "
            "interrupt the sequence: the builder runs once after it, and the sequence result "
            "names the action after which the check failed. Under world_model a failed check "
            "ends the sequence even when the guard's own comparison passed "
            "(stop=trigger_world_model_mismatch); commit the remaining actions again if they "
            "still apply.") in description
    assert "none included" not in description


def test_only_the_trigger_policy_documents_the_automatic_model_check() -> None:
    from tycho.agent import agent as A
    from tycho.prompts.render import render_prompt
    from tycho.workspace.agent_tools import tool_specs

    def system(variant: str, **kwargs) -> str:
        return render_prompt(
            "actor.system", colormap=A._COLORMAP, wm_variant=variant,
            show_grid=False, show_diff=True, vision=True, lossless_cells=False,
            meta_reflect=False, **kwargs,
        )

    def commit_description(**kwargs) -> str:
        return next(
            spec["description"] for spec in tool_specs("generic", **kwargs)
            if spec["name"] == "commit_actions"
        )

    for interrupt in (False, True):
        assert "automatic world-model check" in system(
            "trigger", trigger_interrupt_unguarded=interrupt)
        for variant in ("single", "orch", "none"):
            text = system(variant, trigger_interrupt_unguarded=interrupt)
            assert "automatic world-model check" not in text
            assert "trigger_world_model_mismatch" not in text
        assert "trigger_world_model_mismatch" in commit_description(
            harness_fires_builder=True, trigger_interrupt_unguarded=interrupt)
        for kwargs in ({}, {"include_builder": True}, {"world_model_enabled": False}):
            description = commit_description(trigger_interrupt_unguarded=interrupt, **kwargs)
            assert "trigger_world_model_mismatch" not in description
            assert "none executes open-loop. The optional" in description


def test_trigger_interrupt_setting_is_registered_and_recorded(monkeypatch) -> None:
    from tycho.config.run_config import BUILTIN_CONFIG_KEYS, _BY_ENV, _flatten, recorded_config
    from tycho.config.settings import TychoSettings

    name = "TYCHO_TRIGGER_INTERRUPT_UNGUARDED"
    monkeypatch.delenv(name, raising=False)
    assert TychoSettings.from_env().trigger_interrupt_unguarded is False
    key = _BY_ENV[name]
    assert key.default == "0" and key.boolean and key.section == "orchestration"
    assert key in BUILTIN_CONFIG_KEYS
    assert _flatten({"orchestration": {"trigger_interrupt_unguarded": True}}) == {name: True}
    recorded = recorded_config()
    assert recorded["by_section"]["orchestration"][name] == {"value": "0", "source": "default"}

    monkeypatch.setenv(name, "1")
    assert TychoSettings.from_env().trigger_interrupt_unguarded is True
    recorded = recorded_config()
    assert recorded["by_section"]["orchestration"][name] == {"value": "1", "source": "env"}


def test_actor_and_builder_prompts_follow_the_auto_plan_record_setting() -> None:
    with _trigger_agent() as agent:
        assert "recorded in `notes/validated_plan.json`" in agent.builder.system_prompt
        assert "does not validate or record a plan" not in agent.builder.system_prompt
    with _trigger_agent(TYCHO_AUTO_PLAN_RECORD="0") as agent:
        assert "That search only reports its result: it does not validate or record a plan." in (
            agent.builder.system_prompt)
    with _trigger_agent(TYCHO_MODE="single", TYCHO_AUTO_PLAN_RECORD="0") as agent:
        assert "That search only reports its result: it does not validate or record a plan." in agent._sys
    with _trigger_agent(TYCHO_MODE="single") as agent:
        assert "the feedback says whether a plan was recorded" in agent._sys


def test_builder_coverage_rule_is_in_the_trigger_builder_prompt_only() -> None:
    rule = "asks you for another repair while `render()` claims less than 75% of the cells"
    with _trigger_agent() as agent:
        assert rule in agent.builder.system_prompt
    with _trigger_agent(TYCHO_MODE="orchestrator") as agent:
        assert rule not in agent.builder.system_prompt
        assert "claimed cells must be exact, and a render that claims no cell fails both" in (
            agent.builder.system_prompt)
