"""Every verifier diagnostic says which frame its turn number names.

A dynamics divergence is labelled by the frame the action produced; an outcome misfire by the
decision frame outcome() was wrong on, or by the frame the winning or fatal action was taken from.
The numbers themselves are the ones verify() and verify_outcome() always returned.
"""

from __future__ import annotations

from textwrap import dedent

from tycho.agent import agent as A
from tycho.agent.builder import _verify_state
from tycho.prompts.render import render_prompt
from tycho.workspace.agent_tools import ToolExecutor
from tycho.workspace.sandbox import PythonSandbox
from tycho.workspace.workspace import GameWorkspace

# One cell that counts up by one per ACTION1.
_MODEL = dedent(
    """
    import numpy as np

    def init_state(grid, level):
        return int(np.asarray(grid)[0, 0])

    def actions(state):
        return [{"action": "ACTION1", "row": None, "col": None}]

    def transition(state, action):
        return TRANSITION

    def render(state):
        return np.asarray([[state]], dtype=np.int16)

    def outcome(state):
        return OUTCOME
    """
)


def _executor(tmp_path, *, transition: str = "state + 1", outcome: str = '"ongoing"',
              solved: bool = False):
    ws = GameWorkspace("turn-labels", root=str(tmp_path), render=False, available_actions=["ACTION1"])
    for turn in range(4):
        ws.record([[turn]], level=0, turn_in_level=turn,
                  action="ACTION1" if turn else None, available=["ACTION1"])
    if solved:
        ws.record_terminal(0, [[4]], action="ACTION1")
        ws.record_solved(0, "ACTION1")
    ws.write_file("world_model.py",
                  _MODEL.replace("TRANSITION", transition).replace("OUTCOME", outcome))
    return ToolExecutor(ws, wm_feedback_enabled=False, python_sandbox=PythonSandbox(runtime="host"))


def _reports(executor) -> dict[str, str]:
    kickoff, _ = _verify_state(executor)
    feedback = ToolExecutor(
        executor.ws, python_sandbox=PythonSandbox(runtime="host")
    )._wm_feedback("world_model.py")
    return {"kickoff": kickoff, "feedback": feedback,
            "verify": executor._run_python("python verify.py", timeout=60)}


def test_dynamics_divergence_is_labelled_by_its_resulting_frame(tmp_path) -> None:
    # The model is right for the first action and wrong from the second on.
    executor = _executor(tmp_path, transition="state + 1 if state < 1 else state + 5")
    reports = _reports(executor)

    for name, text in reports.items():
        assert "L0 resulting frame turn 2 action ACTION1 — 1 claimed cells differ" in text, name
    kickoff, coords = _verify_state(executor)
    assert coords == (0, 2)             # still parsed for the two divergence images
    # The labelled transition is the one from frame turn 1 to frame turn 2.
    pair = executor._run_python(
        "t = [x for x in transitions if (x['level'], x['turn']) == (0, 2)][0]\n"
        "print(np.array_equal(t['prev'], frames[(0, 1)]), np.array_equal(t['next'], frames[(0, 2)]))\n"
        "print(int(frames[(0, 1)][0, 0]), int(frames[(0, 2)][0, 0]))\n"
    )
    assert pair == "True True\n1 2\n"


def test_model_error_names_the_resulting_frame(tmp_path) -> None:
    reports = _reports(_executor(tmp_path, transition="1 // 0"))

    for name, text in reports.items():
        assert ("level 0 resulting frame turn 1 action ACTION1: transition()/render() raised "
                "ZeroDivisionError") in text, name


def test_false_positive_names_the_decision_frame(tmp_path) -> None:
    reports = _reports(_executor(tmp_path, outcome='"level_complete" if state >= 2 else "ongoing"'))

    assert ("decision-state false positive: outcome() says level_complete before the level ended: "
            "L0 decision frame turn 2") in reports["kickoff"]
    assert ("decision-state false positive: outcome() says level_complete before the level ended: "
            "L0 decision frame turn 2") in reports["feedback"]
    # verify.py lists misfires once a terminal has been observed.
    solved = _reports(_executor(
        tmp_path / "solved", outcome='"level_complete" if state >= 2 else "ongoing"', solved=True))
    assert "false-level-complete: L0 decision frame turn 2" in solved["verify"]


def test_missed_terminal_names_the_frame_the_winning_action_was_taken_from(tmp_path) -> None:
    reports = _reports(_executor(tmp_path, solved=True))

    assert ("post-winning-action missed terminal: outcome() did not say level_complete: "
            "L0 pre-action frame turn 3") in reports["kickoff"]
    assert ("post-winning-action missed terminal: outcome() did not say level_complete: "
            "L0 pre-action frame turn 3") in reports["feedback"]
    assert "missed-level-complete: L0 pre-action frame turn 3" in reports["verify"]


def test_outcome_error_names_the_decision_frame(tmp_path) -> None:
    reports = _reports(_executor(tmp_path, outcome='"ongoing" if state < 2 else 1 // 0'))

    # (the builder kickoff does not list outcome() errors)
    for name in ("feedback", "verify"):
        assert ("level 0 decision frame turn 2: outcome() raised ZeroDivisionError"
                in reports[name]), name


def test_prompt_example_names_the_frames_of_a_flagged_transition() -> None:
    for variant in ("single", "orch", "trigger"):
        text = render_prompt(
            "actor.system", colormap=A._COLORMAP, wm_variant=variant,
            show_grid=False, show_diff=True, vision=True, lossless_cells=False,
            meta_reflect=False,
        )
        assert ("(e.g. 'L3 resulting frame turn 67': the turn number of a transition is that of "
                "the frame the action produced)") in text
        assert "f=wmlib.frames(); print(f[(3,66)]); print(f[(3,67)])" in text
        assert "np.argwhere(f[(3,66)]!=f[(3,67)])" in text
        assert "(3,68)" not in text

    builder = render_prompt("builder.system", colormap=A._COLORMAP, report_file="notes/r.md",
                            meta_reflect=False)
    assert "turn (of `next`, the resulting frame; `prev` is frames[(level, turn-1)])" in builder
