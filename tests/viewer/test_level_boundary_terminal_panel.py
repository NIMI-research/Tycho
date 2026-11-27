"""Viewer contract for level-boundary terminal frames.

The harness trace stores frame[-1] after a level-completing action, which is the
next playable level, not the solved level's terminal frame. The viewer must use
workspace terminal.json when labelling a boundary panel as terminal/final.
"""

from __future__ import annotations

from pathlib import Path

from tycho.viewer.viz import build_steps


VIZ = Path(__file__).resolve().parents[2] / "tycho" / "viewer" / "viz.py"


def _check_boundary_terminal_source() -> dict[str, bool]:
    src = VIZ.read_text()
    return {
        "has_terminal_grid_helper": "function terminalGridForBoundary(s)" in src,
        "helper_reads_previous_level_terminal_json": (
            "level_${prevLevel}/terminal.json" in src
            and "JSON.parse(body)" in src
            and "obj.terminal_grid" in src
        ),
        "helper_prefers_embedded_terminal_txt": (
            "function parseGridText(txt)" in src
            and "level_${prevLevel}/terminal.txt" in src
            and "parseGridText(resolveContent(txtKey,c[txtKey]))" in src
        ),
        "helper_accepts_server_injected_terminal_grid": "isGrid(s.boundary_terminal_grid)" in src,
        "has_completed_step_terminal_helper": "function terminalGridForCompletedStep(s)" in src,
        "winning_step_shows_terminal_grid": (
            "const completedTerm = s.just_completed ? terminalGridForCompletedStep(s) : null;" in src
            and "completed level (L${s.level}) observed TERMINAL frame" in src
        ),
        "boundary_prefers_terminal_grid": (
            "const term=terminalGridForBoundary(s);" in src
            and "const prev=term || DATA()[i-1].grid;" in src
        ),
        "terminal_label_requires_terminal_evidence": "observed TERMINAL frame" in src,
        "legacy_fallback_not_labelled_final": (
            "terminal evidence not captured in this legacy record" in src
            and "const prev=DATA()[i-1].grid;   // the prior level's terminal frame" not in src
        ),
        "boundary_distinguishes_action_and_frame_levels": (
            "Boundary frame:" in src
            and "displayed frame level" in src
            and "The first decision made from this new grid is the next trace step." in src
        ),
        "commit_continuation_links_originating_reasoning": (
            "No new LLM call:" in src
            and "open originating reasoning" in src
        ),
        "repair_gap_is_explicitly_unreviewable": (
            "Repair/replay trace gap:" in src
            and "Do not infer model behavior from this step." in src
            and "repair_attribution_uncertain" in src
            and "An action-name match may be coincidental" in src
        ),
        "boundary_call_is_labeled_as_actor_not_scribe": (
            "actor boundary consolidation" in src
            and "actor boundary callback" in src
            and "c.call_type==='level_boundary'" in src
            and "c.call_type==='level_summary'" in src
            and "scribe (boundary consolidation)" not in src
            and "btn('scribe'" not in src
        ),
    }


def test_level_boundary_terminal_panel() -> None:
    failed = [name for name, passed in _check_boundary_terminal_source().items() if not passed]
    assert not failed


def test_build_steps_labels_next_level_grid_without_reattributing_action() -> None:
    steps = build_steps({
        "trace": [{
            "turn": 13,
            "action": "ACTION6",
            "x": 38,
            "y": 38,
            "state": "GameState.NOT_FINISHED",
            "levels_completed": 1,
            "frame_changed": True,
            "reasoning": {
                "level": 0,
                "turn_in_level": 12,
                "commit_id": "commit_00004",
                "commit_index": 4,
                "commit_length": 5,
            },
            "frame": [[0]],
        }]
    })

    assert steps[0]["level"] == 0
    assert steps[0]["frame_level"] == 1
    assert steps[0]["just_completed"] is True


def test_build_steps_marks_entire_historical_repair_attribution_gap() -> None:
    trace = []
    for turn in range(1, 6):
        reasoning = {"t": turn - 1}
        if turn in (2, 4):
            reasoning = {
                "t": turn - 1,
                "resume_reasoning_omitted": True,
            }
        trace.append({
            "turn": turn,
            "action": "ACTION1",
            "state": "GameState.NOT_FINISHED",
            "levels_completed": 0,
            "frame_changed": True,
            "reasoning": reasoning,
            "frame": [[turn]],
        })

    steps = build_steps({"trace": trace})

    assert "repair_attribution_uncertain" not in steps[0]
    assert all(steps[i]["repair_attribution_uncertain"] for i in (1, 2, 3, 4))


def main() -> int:
    ok = True
    checks = _check_boundary_terminal_source()
    print("=== level_boundary_terminal_panel ===")
    for name, passed in checks.items():
        print(f"  {name}: {passed}")
        ok = ok and passed
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
