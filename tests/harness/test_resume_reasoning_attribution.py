from __future__ import annotations

from arcengine import GameAction

from tycho.harness.agent import ActionChoice
from tycho.harness.harness import (
    _prior_reasoning_by_replay_index,
    _reasoning_for_replayed_choice,
)


def _reasoning(action: str, *, row=None, col=None) -> dict:
    args = {"action": action}
    if row is not None:
        args["row"] = row
    if col is not None:
        args["col"] = col
    return {
        "t": 7,
        "tool_trace": [
            {"tool": "take_action", "args": args, "committed": True},
        ],
    }


def test_resume_reuses_prior_reasoning_when_action_matches():
    prior = _reasoning("ACTION2")
    choice = ActionChoice(GameAction.ACTION2)

    assert _reasoning_for_replayed_choice(choice, prior, 7) is prior


def test_resume_reuses_prior_reasoning_when_click_coordinates_match():
    prior = _reasoning("ACTION6", row=11, col=22)
    choice = ActionChoice(GameAction.ACTION6, x=22, y=11)

    assert _reasoning_for_replayed_choice(choice, prior, 7) is prior


def test_resume_omits_stale_reasoning_when_action_mismatches():
    prior = _reasoning("ACTION1")
    choice = ActionChoice(GameAction.ACTION2)

    got = _reasoning_for_replayed_choice(choice, prior, 7)

    assert got is not prior
    assert got["resume_reasoning_omitted"] is True
    assert got["prior_committed_action"] == {"action": "ACTION1"}
    assert got["replay_action"] == {"action": "ACTION2"}
    assert "tool_trace" not in got


def test_resume_omits_stale_reasoning_when_click_coordinates_mismatch():
    prior = _reasoning("ACTION6", row=11, col=22)
    choice = ActionChoice(GameAction.ACTION6, x=23, y=11)

    got = _reasoning_for_replayed_choice(choice, prior, 7)

    assert got["resume_reasoning_omitted"] is True
    assert got["prior_committed_action"] == {"action": "ACTION6", "x": 22, "y": 11}
    assert got["replay_action"] == {"action": "ACTION6", "x": 23, "y": 11}


def test_resume_reasoning_uses_trace_turn_not_agent_counter_after_automatic_reset():
    before_death = _reasoning("ACTION6", row=48, col=22)
    before_death["t"] = 47
    after_reset = _reasoning("ACTION6", row=16, col=22)
    # Automatic RESET was a scored environment action but not an agent decision, so the actor's
    # counter remains one behind the journal after it.
    after_reset["t"] = 48
    record = {
        "trace": [
            {
                "turn": 48,
                "action": "ACTION6",
                "reasoning": before_death,
            },
            {
                "turn": 49,
                "action": "RESET",
                "reasoning": None,
            },
            {
                "turn": 50,
                "action": "ACTION6",
                "reasoning": after_reset,
            },
        ]
    }

    mapped = _prior_reasoning_by_replay_index(record)

    assert mapped[47] is before_death
    assert 48 not in mapped
    assert mapped[49] is after_reset


def test_resume_reasoning_does_not_propagate_old_omission_markers():
    record = {
        "trace": [
            {
                "turn": 3,
                "action": "ACTION2",
                "reasoning": {
                    "t": 2,
                    "resume_reasoning_omitted": True,
                },
            }
        ]
    }

    assert _prior_reasoning_by_replay_index(record) == {}
