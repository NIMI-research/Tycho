from __future__ import annotations

from pathlib import Path

import pytest

from tycho.workspace import wmlib_template as wmlib
from tycho.workspace.workspace import GameWorkspace


def test_transition_index_omits_grids_and_reports_exact_delta(tmp_path: Path) -> None:
    ws = GameWorkspace(
        "transition-index",
        root=str(tmp_path),
        render=False,
        available_actions=["ACTION1", "ACTION6"],
        seed_world_model=False,
    )
    ws.record([[0, 0], [0, 0]], level=0, turn_in_level=0, available=["ACTION1"])
    ws.record(
        [[0, 2], [3, 0]],
        level=0,
        turn_in_level=1,
        action="ACTION6",
        row=0,
        col=1,
        available=["ACTION1"],
    )

    summary = wmlib.transition_index(root=str(ws.dir))

    assert summary == [{
        "level": 0,
        "turn": 1,
        "action": "ACTION6",
        "row": 0,
        "col": 1,
        "changed_cells": 2,
        "changed_bbox": [0, 0, 1, 1],
        "shape": [2, 2],
    }]
    assert "prev" not in summary[0]
    assert "next" not in summary[0]


def test_transition_index_filters_limits_and_optionally_includes_lossless_diff(
    tmp_path: Path,
) -> None:
    ws = GameWorkspace(
        "transition-index-filter",
        root=str(tmp_path),
        render=False,
        available_actions=["ACTION1"],
        seed_world_model=False,
    )
    ws.record([[0]], level=0, turn_in_level=0, available=["ACTION1"])
    ws.record([[1]], level=0, turn_in_level=1, action="ACTION1", available=["ACTION1"])
    ws.record([[1]], level=0, turn_in_level=2, action="ACTION1", available=["ACTION1"])

    latest = wmlib.transition_index(root=str(ws.dir), level=0, last=1, details=True)

    assert len(latest) == 1
    assert latest[0]["turn"] == 2
    assert latest[0]["changed_cells"] == 0
    assert latest[0]["diff"] == "no cells changed"
    assert wmlib.transition_index(root=str(ws.dir), last=0) == []
    with pytest.raises(ValueError, match="requires N >= 0"):
        wmlib.transition_index(root=str(ws.dir), last=-1)
