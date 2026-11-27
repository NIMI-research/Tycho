from __future__ import annotations

import ast
from textwrap import dedent

import pytest

from tycho.agent import wm_signal as wm_signal_module
from tycho.agent.dispatcher import TriggerDispatcher
from tycho.agent.wm_signal import _WM_SIGNAL_PROBE, wm_signal
from tycho.workspace.agent_tools import ToolExecutor
from tycho.workspace.sandbox import PythonSandbox, SandboxError, SandboxResult
from tycho.workspace.workspace import GameWorkspace


def test_wm_signal_probe_script_compiles() -> None:
    ast.parse(_WM_SIGNAL_PROBE)


class _ResultExecutor:
    """Executor exposing the structured probe interface with a canned result."""

    def __init__(self, result):
        self.result = result

    def _run_python_result(self, code, timeout=15):
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


class _TextExecutor:
    """Executor that only has the LLM-facing text interface."""

    def __init__(self, text):
        self.text = text

    def _run_python(self, code, timeout=15):
        return self.text


def _result(stdout="", *, returncode=0, timed_out=False):
    return SandboxResult(stdout, "", returncode, timed_out=timed_out)


@pytest.mark.parametrize(
    ("result", "status"),
    [
        (_result("", returncode=-1, timed_out=True), "timeout"),
        (_result("Traceback (most recent call last):\n", returncode=1), "error"),
        (_result("DYN:ACCUR"), "unparsable"),
        (_result(""), "unparsable"),
        (_result("[output truncated by sandbox]\n"), "unparsable"),
        (SandboxError("container runtime is not available"), "error"),
        (OSError("cannot start process"), "error"),
    ],
)
def test_probe_without_verdict_is_unknown_and_does_not_fire(result, status) -> None:
    executor = _ResultExecutor(result)
    signal = wm_signal(executor)

    assert signal["probe_status"] == status
    assert signal["dynamics_inaccurate"] is False
    assert signal["outcome_divergence"] is None
    assert status in wm_signal_module.PROBE_STATUSES

    dispatcher = TriggerDispatcher()
    assert dispatcher.should_fire(1, executor) is False
    assert dispatcher.last_signal["probe_status"] == status
    assert dispatcher.last_signal["fired"] is False
    assert dispatcher.probe_status_counts == {status: 1}


def test_sandbox_error_is_recorded_with_its_message() -> None:
    signal = wm_signal(_ResultExecutor(SandboxError("runtime unavailable")))
    assert signal["probe_error"] == "SandboxError: runtime unavailable"

    dispatcher = TriggerDispatcher()
    dispatcher.should_fire(0, _ResultExecutor(SandboxError("runtime unavailable")))
    assert dispatcher.last_signal["probe_error"] == "SandboxError: runtime unavailable"


def test_text_interface_timeout_notice_is_not_a_mismatch() -> None:
    timeout = wm_signal(_TextExecutor(
        "(run_python did not finish within 20s; no conclusion about model correctness)"
    ))
    assert (timeout["probe_status"], timeout["dynamics_inaccurate"]) == ("timeout", False)


def test_explicit_verdicts_keep_their_meaning() -> None:
    accurate = wm_signal(_ResultExecutor(_result("DYN:ACCURATE\nOUTCOME:ok\n")))
    assert accurate == {
        "dynamics_inaccurate": False, "outcome_divergence": None,
        "probe_status": "ok", "dynamics_detail": {},
    }
    wrong = wm_signal(_ResultExecutor(_result(
        'DETAIL:{"reason":"mismatch","level":0,"turn":3,"action":"ACTION2"}\n'
        "DYN:INACCURATE\nOUTCOME:skip\n"
    )))
    assert wrong["probe_status"] == "ok"
    assert wrong["dynamics_inaccurate"] is True
    assert wrong["dynamics_detail"]["turn"] == 3
    no_model = wm_signal(_ResultExecutor(_result("DYN:NOMODEL\nOUTCOME:nomodel\n")))
    assert no_model["probe_status"] == "ok" and no_model["dynamics_inaccurate"] is True
    loose = wm_signal(_ResultExecutor(_result(
        "DYN:ACCURATE\nOUTCOME:level_complete_too_loose\n"
    )))
    assert loose["dynamics_inaccurate"] is False
    assert loose["outcome_divergence"] == "level_complete_too_loose"


def test_verdict_received_before_a_timeout_still_counts() -> None:
    # The dynamics verdict was flushed, then the outcome pass ran out of time.
    partial = wm_signal(_ResultExecutor(
        _result("DYN:ACCURATE\n", returncode=-1, timed_out=True)
    ))
    assert partial["probe_status"] == "timeout"
    assert partial["dynamics_inaccurate"] is False
    assert partial["outcome_divergence"] is None


def test_dispatcher_counts_statuses_and_survives_resume() -> None:
    dispatcher = TriggerDispatcher()
    dispatcher.should_fire(0, _ResultExecutor(_result("", returncode=-1, timed_out=True)))
    dispatcher.should_fire(0, _ResultExecutor(_result("", returncode=-1, timed_out=True)))
    assert dispatcher.should_fire(
        0, _ResultExecutor(_result("DYN:INACCURATE\nOUTCOME:skip\n"))
    ) is True
    assert dispatcher.probe_status_counts == {"timeout": 2, "ok": 1}

    restored = TriggerDispatcher()
    restored.restore(dispatcher.snapshot())
    assert restored.probe_status_counts == {"timeout": 2, "ok": 1}
    restored.restore({"fires_this_level": {"0": 1}})   # checkpoint written before the counter existed
    assert restored.probe_status_counts == {}


# ---- kickoff wording -------------------------------------------------------------------------

def _fire(stdout: str) -> str:
    dispatcher = TriggerDispatcher()
    assert dispatcher.should_fire(2, _ResultExecutor(_result(stdout))) is True
    return dispatcher.trigger_reason(2)


def test_dynamics_kickoff_names_the_first_failing_transition() -> None:
    reason = _fire(
        'DETAIL:{"reason":"mismatch","level":0,"turn":3,"action":"ACTION2",'
        '"matched":4,"evaluated":6}\nDYN:INACCURATE\nOUTCOME:skip\n'
    )
    assert reason.startswith("[auto-trigger #1 this level] ")
    assert "the first failing transition is level 0 resulting frame turn 3 (action ACTION2)" in reason
    assert "4/6 graded transitions match" in reason
    assert "not necessarily the action that was just committed" in reason
    assert "A committed action's outcome diverged" not in reason


def test_dynamics_kickoff_reports_a_model_error_as_an_error() -> None:
    reason = _fire(
        'DETAIL:{"reason":"model_error","error":"level 1 turn 2: KeyError: 7","n_errors":3}\n'
        "DYN:NOMODEL\nOUTCOME:skip\n"
    )
    assert "the model raised an error: level 1 turn 2: KeyError: 7 (+2 more). " in reason
    assert "This is a model error, not necessarily a wrong prediction for the last action" in reason


def test_dynamics_kickoff_for_missing_model_and_missing_detail() -> None:
    missing = _fire(
        'DETAIL:{"reason":"no_model","error":"ModuleNotFoundError: world_model"}\n'
        "DYN:NOMODEL\nOUTCOME:nomodel\n"
    )
    assert "world_model.py is missing or could not be imported" in missing
    assert "ModuleNotFoundError" in missing
    generic = _fire("DYN:INACCURATE\nOUTCOME:skip\n")
    assert "either a graded transition is simulated wrong or the model raised an error" in generic
    assert "not necessarily about the action that was just committed" in generic


def test_outcome_kickoffs_quote_labels_the_verify_state_block_prints() -> None:
    from tycho.agent.builder import _VERIFY_STATE_PROBE

    loose = _fire("DYN:ACCURATE\nOUTCOME:level_complete_too_loose\n")
    assert '"decision-state false level_complete" above 0.00' in loose
    assert "decision-state false level_complete=" in _VERIFY_STATE_PROBE
    game_over = _fire("DYN:ACCURATE\nOUTCOME:game_over_too_loose\n")
    assert '"decision-state false game_over" above 0.00' in game_over
    assert "decision-state false game_over=" in _VERIFY_STATE_PROBE


def test_coverage_kickoffs_state_the_share_the_check_requires() -> None:
    """A builder may leave cells unclaimed; where the check asks for more, it says how much."""
    from tycho.agent.wm_signal import min_coverage

    assert min_coverage() == 0.75      # the threshold itself is not changed
    # The probe reads the same variable with the same default inside the sandbox.
    assert 'os.environ.get("TYCHO_WM_MIN_COVERAGE", "0.75")' in wm_signal_module._WM_SIGNAL_PROBE
    low = _fire(
        'DETAIL:{"reason":"low_coverage","matched":3,"evaluated":3,"coverage":0.6}\n'
        "DYN:INACCURATE\nOUTCOME:skip\n"
    )
    assert ("every cell the model claims matches, but render() leaves too many cells UNKNOWN to "
            "count as a prediction (prediction_coverage=0.60, this check requires 0.75).") in low
    terminal = _fire("DYN:ACCURATE\nOUTCOME:terminal_render\n")
    assert ("does NOT render the observed winning grid, or claims less than 0.75 of its cells. "
            "The [verify state] block shows terminal_render_exact<1.0 or the terminal render "
            "coverage.") in terminal


# ---- the real probe in a workspace -----------------------------------------------------------

_MODEL_HEAD = dedent(
    """
    import numpy as np

    def init_state(grid, level):
        return int(np.asarray(grid)[0, 0])

    def actions(state):
        return [{"action": "ACTION1", "row": None, "col": None}]

    def render(state):
        return np.asarray([[state]], dtype=np.int16)

    def outcome(state):
        return "ongoing"
    """
)


def _workspace(tmp_path, transition_body: str, *, timeout: float | None = None):
    ws = GameWorkspace("probe", root=str(tmp_path), render=False, available_actions=["ACTION1"])
    for turn in range(4):
        ws.record([[turn]], level=0, turn_in_level=turn,
                  action="ACTION1" if turn else None, available=["ACTION1"])
    ws.write_file(
        "world_model.py",
        _MODEL_HEAD + "\ndef transition(state, action):\n" + transition_body + "\n",
    )
    executor = ToolExecutor(ws, wm_feedback_enabled=False,
                            python_sandbox=PythonSandbox(runtime="host"))
    if timeout is not None:
        run = executor._run_python_result
        executor._run_python_result = lambda code, timeout=15, _t=timeout: run(code, timeout=_t)
    return executor


def test_real_probe_accepts_a_correct_model(tmp_path) -> None:
    signal = wm_signal(_workspace(tmp_path, "    return state + 1"))
    assert signal["probe_status"] == "ok"
    assert signal["dynamics_inaccurate"] is False
    assert signal["outcome_divergence"] is None


def test_real_probe_verdict_survives_a_model_that_floods_stdout(tmp_path) -> None:
    # Far more than any output cap: the verdict lines must still be the output that is read.
    body = "    print('x' * 200000)\n    return state + 1 if state < 2 else state + 5"
    signal = wm_signal(_workspace(tmp_path, body))
    assert signal["probe_status"] == "ok"
    assert signal["dynamics_inaccurate"] is True
    detail = signal["dynamics_detail"]
    assert detail["reason"] == "mismatch"
    assert (detail["level"], detail["turn"]) == (0, 3)   # same label verify.py prints
    assert (detail["matched"], detail["evaluated"]) == (2, 3)


def test_real_probe_reports_a_raising_model_as_a_model_error(tmp_path) -> None:
    signal = wm_signal(_workspace(tmp_path, "    raise KeyError('missing tile')"))
    assert signal["probe_status"] == "ok"
    assert signal["dynamics_inaccurate"] is True
    assert signal["dynamics_detail"]["reason"] == "model_error"
    assert "KeyError" in signal["dynamics_detail"]["error"]


def test_real_probe_timeout_is_unknown_not_a_mismatch(tmp_path) -> None:
    executor = _workspace(tmp_path, "    import time; time.sleep(60); return state + 1",
                          timeout=3)
    dispatcher = TriggerDispatcher()
    assert dispatcher.should_fire(0, executor) is False
    assert dispatcher.last_signal["probe_status"] == "timeout"
    assert dispatcher.probe_status_counts == {"timeout": 1}


def test_real_probe_keeps_the_dynamics_verdict_when_the_outcome_pass_times_out(tmp_path) -> None:
    # transition() is correct and fast; outcome() hangs, so only the outcome channel is unknown.
    ws_executor = _workspace(tmp_path, "    return state + 1", timeout=4)
    model = ws_executor.ws.dir / "world_model.py"
    model.write_text(model.read_text().replace(
        'def outcome(state):\n    return "ongoing"',
        'def outcome(state):\n    import time; time.sleep(60); return "ongoing"',
    ))
    signal = wm_signal(ws_executor)
    assert signal["probe_status"] == "timeout"
    assert signal["dynamics_inaccurate"] is False
    assert signal["outcome_divergence"] is None
