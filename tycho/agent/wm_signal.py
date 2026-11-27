"""Cheap world-model-divergence signal for the `trigger` mode builder condition.

The `trigger` mode fires the builder when the current world model is detectably wrong on the observed
trace. "Wrong" has TWO independent channels in the Moore machine M=(St,s0,Acts,δ,Ω,ρ,T):

  1. DYNAMICS — δ∘ρ is not accepted for an observed grid (simulation_accuracy < 1.0). A wrong
     transition or canonical render. (s0/hidden-state errors surface here too, as a downstream render
     mismatch.) render() may use UNKNOWN=-1 for genuinely unclaimed cells, but a very low
     prediction_coverage is treated as inaccurate so trigger mode cannot go quiet on an all-unknown
     model.
  2. OUTCOME — outcome() disagrees with observed terminal evidence:
       level_complete too_loose : outcome() returns "level_complete" on a state that was NOT a
                   level end. This is PLANNING-CRITICAL: the planner steers toward a phantom terminal.
       level_complete too_tight : outcome() misses a solved level's terminal. Only knowable once a
                   real terminal is observed, i.e. at a level boundary.
       game_over missed/too_loose: outcome() misses an observed API GAME_OVER, or returns "game_over"
                   on an ordinary decision frame.

Historically this probe checked only channel 1, so a model with perfect dynamics but a wrong terminal
predicate could go quiet. Both channels are checked now, in ONE subprocess (verify + verify_outcome
share the model import).

Computing this must be CHEAP — it runs on every committed turn. It is one sandboxed subprocess: the
AGENT-AUTHORED world_model.py must execute under the SAME sandbox as run_python (it can import the
engine otherwise), so we evaluate it via ToolExecutor._run_python (same sandbox, same stale-.pyc
handling). Both verify and verify_outcome are CPU-only numpy over the observed trace — milliseconds; the
subprocess startup dominates, and combining the two channels into one script pays that once.

Conservative default: if world_model.py is absent/unloadable/crashing, dynamics is reported wrong
(there is no model → the builder SHOULD run to bootstrap one); outcome is reported clean (a model that
can't load can't have a committed-but-wrong outcome — let the dynamics arm drive the first build).

A probe that produced NO verdict is a different thing from a model that is wrong. A timeout, a clipped
or empty output, or a sandbox failure says nothing about world_model.py, so it is reported as
probe_status != "ok" with no divergence, and the builder is not fired on it.
"""

from __future__ import annotations

import json
import os

from tycho.workspace.sandbox import SandboxError


PROBE_STATUSES = ("ok", "timeout", "unparsable", "error")


def min_coverage() -> float:
    """The share of cells render() has to claim before the probe calls a model predictive.

    For text that states the rule (the builder prompt, the kickoff reasons). The probe below reads
    the same variable with the same default, inside the sandbox process.
    """
    try:
        return float(os.environ.get("TYCHO_WM_MIN_COVERAGE", "0.75"))
    except ValueError:
        return 0.75

# A self-contained probe script (text). Run in the workspace via the sandboxed run_python path. The
# verdict is three short lines on the REAL stdout, each flushed as soon as it is known:
#   "DETAIL:<json>"  what the dynamics check found (reason, first failing level/turn, model error)
#   "DYN:ACCURATE|INACCURATE|NOMODEL"
#   "OUTCOME:ok|skip|level_complete_too_loose|level_complete_too_tight|game_over_missed|
#            game_over_too_loose|terminal_render|invalid|nomodel"
# Everything the agent-authored model prints is diverted to a sink, so the verdict lines are the only
# stdout and cannot be pushed out of the retained output by a chatty model; flushing means lines
# already decided survive a timeout that kills the process later.
_WM_SIGNAL_PROBE = r"""
import sys, os, glob, io, json
_real_out = sys.stdout
class _Discard(io.TextIOBase):
    def write(self, s): return len(s)
sys.stdout = _Discard()                               # model prints must not displace the verdict
def _emit(line):
    _real_out.write(line + "\n"); _real_out.flush()
def _detail(**kw):
    _emit("DETAIL:" + json.dumps({k: v for k, v in kw.items() if v is not None}))
def _short(e):
    return (str(e) or type(e).__name__)[:300]
sys.dont_write_bytecode = True
for _pyc in glob.glob("__pycache__/world_model*.pyc") + glob.glob("__pycache__/wmlib*.pyc"):
    try: os.remove(_pyc)
    except OSError: pass
try:
    import wmlib, world_model
except Exception as e:
    _detail(reason="no_model", error=f"{type(e).__name__}: {_short(e)}")
    _emit("DYN:NOMODEL"); _emit("OUTCOME:nomodel"); sys.exit(0)
MIN_COVERAGE = float(os.environ.get("TYCHO_WM_MIN_COVERAGE", "0.75"))
# DYNAMICS — accuracy over ALL observed levels, not just the newest. A model can break a PRIOR
# level (e.g. a transition refactor for the current level regressed an earlier one) while the newest
# level has no graded transitions yet — checking only per[max(per)] would miss that and let the
# trigger go quiet while global verify() is wrong. Use the all-levels simulation_accuracy
# (denominator = graded transitions across all levels); INACCURATE if any level diverges.
dyn_ok = False
try:
    v = wmlib.verify(world_model)
    if v.get("errors"):
        _detail(reason="model_error", error=_short(v["errors"][0]), n_errors=len(v["errors"]))
        _emit("DYN:NOMODEL")                          # a crashing model can't predict → needs building
    else:
        if not v.get("n_changing"):
            _emit("DYN:ACCURATE"); dyn_ok = True       # nothing graded observed anywhere yet
        else:
            acc = v.get("simulation_accuracy")         # over ALL levels' graded transitions
            cov = v.get("prediction_coverage")
            cov_status = v.get("prediction_coverage_status")
            cov_ok = cov is None or (cov_status != "vacuous" and cov >= MIN_COVERAGE)
            dyn_ok = acc is not None and acc >= 0.999 and cov_ok
            if not dyn_ok:
                fd = v.get("first_divergence") or {}
                _detail(reason="mismatch" if not (acc is not None and acc >= 0.999) else "low_coverage",
                        level=fd.get("level"), turn=fd.get("turn"), action=fd.get("action"),
                        matched=v.get("n_matched"), evaluated=v.get("n_changing"),
                        coverage=cov)
            _emit("DYN:ACCURATE" if dyn_ok else "DYN:INACCURATE")
except Exception as e:
    _detail(reason="model_error", error=f"{type(e).__name__}: {_short(e)}")
    _emit("DYN:NOMODEL")
# OUTCOME — only checked when dynamics are already clean: if dynamics mispredict we fire on that
# anyway, so the second forward-simulation (verify_outcome ≈ doubles probe cost) is pure waste.
if not dyn_ok:
    _emit("OUTCOME:skip")                             # dynamics already firing; outcome pass skipped
else:
    try:
        g = wmlib.verify_outcome(world_model)
        lc_false = g.get("level_complete_on_nonterminal") or 0
        go_false = g.get("game_over_on_nonterminal") or 0
        lc_hit = g.get("level_complete_on_terminal")
        go_hit = g.get("game_over_on_death")
        if g.get("outcome_errors"):
            _emit("OUTCOME:invalid")
        elif lc_false > 0:
            _emit("OUTCOME:level_complete_too_loose")
        elif go_false > 0:
            _emit("OUTCOME:game_over_too_loose")
        elif g.get("level_complete_observable") and lc_hit is not None and lc_hit < 0.999:
            _emit("OUTCOME:level_complete_too_tight")
        elif g.get("game_over_observable") and go_hit is not None and go_hit < 0.999:
            _emit("OUTCOME:game_over_missed")
        elif (g.get("terminal_render_exact") is not None
              and (g.get("terminal_render_exact") < 0.999
                   or g.get("terminal_render_coverage_status") == "vacuous"
                   or (g.get("terminal_render_prediction_coverage") is not None
                       and g.get("terminal_render_prediction_coverage") < MIN_COVERAGE))):
            _emit("OUTCOME:terminal_render")
        else:
            _emit("OUTCOME:ok")
    except Exception:
        _emit("OUTCOME:nomodel")
"""

_DYN_VERDICTS = {"ACCURATE", "INACCURATE", "NOMODEL"}
_OUTCOME_DIVERGENCES = {
    "level_complete_too_loose",
    "level_complete_too_tight",
    "game_over_missed",
    "game_over_too_loose",
    "terminal_render",
    "invalid",
}
_OUTCOME_VERDICTS = _OUTCOME_DIVERGENCES | {"ok", "skip", "nomodel"}
_TIMEOUT_MARKER = "(run_python did not finish within"


def _run_probe(executor, timeout: int) -> tuple[str, bool, int]:
    """Run the probe; return (stdout, timed_out, returncode).

    Prefers the executor's structured result (raw, unclipped stdout). Executors that only expose
    the text interface are still supported: its timeout notice is recognised by prefix."""
    structured = getattr(executor, "_run_python_result", None)
    if callable(structured):
        result = structured(_WM_SIGNAL_PROBE, timeout=timeout)
        return (result.stdout or "", bool(result.timed_out), int(result.returncode or 0))
    text = executor._run_python(_WM_SIGNAL_PROBE, timeout=timeout) or ""
    return (text, text.startswith(_TIMEOUT_MARKER), 0)


def wm_signal(executor) -> dict:
    """Run the cheap combined divergence probe in the (sandboxed) workspace. Returns
    {"dynamics_inaccurate": bool, "outcome_divergence": <reason>|None, "probe_status": <status>,
     "dynamics_detail": dict}.

    probe_status is "ok" only when the probe reported both channels. Otherwise it is "timeout",
    "unparsable" or "error" (sandbox failure / probe crash), and
    only the verdict lines that were actually received count: an unreported channel is UNKNOWN,
    which is never a divergence. `executor` is the ToolExecutor (sandboxed + workspace-scoped)."""
    try:
        out, timed_out, returncode = _run_probe(executor, 20)
    except (SandboxError, OSError) as exc:
        return {"dynamics_inaccurate": False, "outcome_divergence": None,
                "probe_status": "error", "dynamics_detail": {},
                "probe_error": f"{type(exc).__name__}: {exc}"[:300]}
    dyn = None
    outcome = None
    detail: dict = {}
    for line in (out or "").splitlines():
        line = line.strip()
        if line.startswith("DYN:"):
            dyn = line[4:]
        elif line.startswith("OUTCOME:"):
            outcome = line[8:]
        elif line.startswith("DETAIL:"):
            try:
                parsed = json.loads(line[7:])
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                detail = parsed
    dyn = dyn if dyn in _DYN_VERDICTS else None
    outcome = outcome if outcome in _OUTCOME_VERDICTS else None
    if dyn is not None and outcome is not None:
        status = "ok"
    elif timed_out:
        status = "timeout"
    elif returncode:
        status = "error"
    else:
        status = "unparsable"
    return {
        # Wrong only when the probe explicitly said so (INACCURATE, or NOMODEL = no usable model
        # → bootstrap/repair one). No DYN line means the probe did not finish: unknown, not wrong.
        "dynamics_inaccurate": dyn in ("INACCURATE", "NOMODEL"),
        "outcome_divergence": (outcome if outcome in _OUTCOME_DIVERGENCES else None),
        "probe_status": status,
        "dynamics_detail": detail if dyn in ("INACCURATE", "NOMODEL") else {},
    }


def wm_has_inaccuracy(executor) -> bool:
    """Back-compat shim: True iff the DYNAMICS channel is wrong (or no usable model). Outcome divergence
    is consulted separately via wm_signal()['outcome_divergence']."""
    return wm_signal(executor)["dynamics_inaccurate"]
