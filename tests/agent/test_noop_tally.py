"""The "produced no visible change N times; treat it as inert" tally.

It is counted per control, and a click is a different control for every target cell. A control
that visibly changes the grid starts again from zero.
"""

from __future__ import annotations

from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from arcengine import GameAction

ACTIONS = [GameAction.ACTION1, GameAction.ACTION6]
START = [[0, 0], [0, 0]]
MOVED = [[5, 0], [0, 0]]


@pytest.fixture
def play(monkeypatch):
    for key, value in {
        "LLM_MODEL": "dummy", "LLM_BACKEND": "openai", "LLM_BASE_URL": "http://127.0.0.1:9",
        "LLM_API_KEY": "dummy", "MPLCONFIGDIR": "/tmp", "TYCHO_MODE": "no_world_model",
        "TYCHO_VISION": "0", "TYCHO_TEXT_GRID": "full", "TYCHO_ANIMATION_SUMMARY": "0",
        "TYCHO_SANDBOX_RUNTIME": "host",
    }.items():
        monkeypatch.setenv(key, value)
    from tycho.agent.agent import TychoAgent

    class Scripted(TychoAgent):
        script: list[list[dict]]
        prompts: list[str]

        def _chat(self, call_type, max_tokens=None):
            content = self.history[-1].get("content") if self.history else ""
            if isinstance(content, list):
                content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
            self.prompts.append(content if isinstance(content, str) else "")
            actions = self.script.pop(0)
            return {"text": "", "tool_calls": [{
                "id": f"c{len(self.prompts)}", "name": "commit_actions",
                "input": {"actions": actions, "guard": {"type": "none"}},
            }]}

    with TemporaryDirectory() as td:
        def run(script: list[list[dict]], grids: list) -> list[str]:
            """Commit `script` one decision at a time; `grids` are the frames the engine returns."""
            agent = Scripted()
            agent.script, agent.prompts = [list(step) for step in script], []
            agent.reset("noop-tally", ACTIONS, ws_root=td)
            for grid in grids:
                frame = SimpleNamespace(frame=[grid], levels_completed=0, state="NOT_FINISHED")
                agent.choose_action([], frame, ACTIONS)
            return agent.prompts

        yield run


def _click(row: int, col: int) -> dict:
    return {"action": "ACTION6", "row": row, "col": col}


INERT = "has now produced no visible change"


def test_clicks_on_different_cells_are_not_counted_together(play) -> None:
    """Two unanswered clicks on two cells are not reported as one control repeated twice."""
    prompts = play(
        [[_click(1, 1)], [_click(0, 0)], [_click(0, 0)], [_click(1, 0)]],
        [START, START, START, START],
    )

    assert "Your last action (ACTION6) produced no visible cell changes" in prompts[1]
    assert INERT not in prompts[1]
    assert "Your last action (ACTION6) produced no visible cell changes" in prompts[2]
    assert INERT not in prompts[2]          # a different target: its own count starts at one
    assert ("ACTION6 at (row=0, col=0) has now produced no visible change 2 times on this level; "
            "treat it as inert here") in prompts[3]


def test_a_visible_change_resets_the_count_for_that_control(play) -> None:
    prompts = play(
        [[{"action": "ACTION1"}]] * 5,
        [START, START, MOVED, MOVED, MOVED],
    )

    assert INERT not in prompts[1]          # first no-change result
    assert INERT not in prompts[2]          # it moved something: the count starts again
    assert INERT not in prompts[3]          # first no-change result since then, not the second
    assert "ACTION1 has now produced no visible change 2 times on this level" in prompts[4]


def test_a_change_inside_a_completed_sequence_also_resets_the_count(play) -> None:
    prompts = play(
        [[{"action": "ACTION1"}], [{"action": "ACTION1"}, _click(1, 1)], [{"action": "ACTION1"}],
         [{"action": "ACTION1"}]],
        # ACTION1 no-op | ACTION1 moves, then the click changes nothing | ACTION1 no-op
        [START, START, MOVED, MOVED, MOVED],
    )

    assert INERT not in prompts[1]
    assert INERT not in prompts[3]          # ACTION1 changed the grid inside the sequence
