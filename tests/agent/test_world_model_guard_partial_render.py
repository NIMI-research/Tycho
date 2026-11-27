"""The world_model guard on a partial render: the contract the actor prompt states.

Unclaimed (-1) cells cannot stop a guarded sequence, claimed cells must be exact, and a render
that claims no cell is a mismatch.
"""

from __future__ import annotations

import json

import numpy as np

from tycho.agent.action_commit import evaluate_world_model_prediction


def _evaluate(tmp_path, predicted, observed, *, outcome="ongoing") -> dict:
    stem = "commit_00001"
    np.savez_compressed(tmp_path / f"{stem}.npz", step_0_candidate_0=np.asarray(predicted, dtype=np.int16))
    (tmp_path / f"{stem}.json").write_text(json.dumps({"steps": [{
        "candidates": [{"key": "step_0_candidate_0", "label": "render"}],
        "outcome": "ongoing",
    }]}))
    return evaluate_world_model_prediction(
        tmp_path, artifact_stem=stem, action_index=0, observed=observed, observed_outcome=outcome,
    )


def test_unclaimed_cells_cannot_stop_a_guarded_sequence(tmp_path) -> None:
    observed = [[1, 2], [3, 4]]
    result = _evaluate(tmp_path, [[1, -1], [-1, -1]], observed)
    assert result["ok"] and result["render_ok"]
    assert result["coverage"] == 0.25
    assert result["mismatch_cells"] == []


def test_claimed_cells_must_be_exact(tmp_path) -> None:
    result = _evaluate(tmp_path, [[9, -1], [-1, -1]], [[1, 2], [3, 4]])
    assert not result["ok"]
    assert result["mismatch_cells"] == [[0, 0]]


def test_render_that_claims_no_cell_is_a_mismatch(tmp_path) -> None:
    result = _evaluate(tmp_path, [[-1, -1], [-1, -1]], [[1, 2], [3, 4]])
    assert not result["ok"] and not result["render_ok"]
    assert result["mismatch_cells"] == []
