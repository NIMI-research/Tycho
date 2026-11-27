"""wmlib parses each recorded frame file once per process; results must be unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from arcengine import GameAction

from tycho.workspace import wmlib_template as wmlib
from tycho.workspace.workspace import GameWorkspace


def test_parsed_frames_are_cached_without_changing_results(tmp_path: Path, monkeypatch) -> None:
    ws = GameWorkspace(
        "frame-cache",
        root=str(tmp_path),
        render=False,
        available_actions=[GameAction.ACTION1],
    )
    for turn in range(3):
        ws.record([[turn, 7]], level=0, turn_in_level=turn,
                  action="ACTION1" if turn else None, available=["ACTION1"])
    root = str(ws.dir)
    wmlib._READ_CACHE.clear()
    parses = []
    real_parse = wmlib._parse_grid_file
    monkeypatch.setattr(
        wmlib, "_parse_grid_file", lambda path: parses.append(path) or real_parse(path)
    )

    first = wmlib.frames(root=root)
    n_first = len(parses)
    second = wmlib.frames(root=root)
    transitions = wmlib.transitions(root=root)

    assert n_first == 3 and len(parses) == 3    # each file parsed once, however often it is read
    assert sorted(first) == sorted(second) == [(0, 0), (0, 1), (0, 2)]
    for key in first:
        assert np.array_equal(first[key], second[key])
        assert first[key] is not second[key]    # callers get private copies
    first[(0, 0)][0, 0] = 99                    # mutating a returned grid cannot poison the cache
    assert int(wmlib.frames(root=root)[(0, 0)][0, 0]) == 0
    assert len(transitions) == 2

    # A rewritten frame file is re-read, not served from the cache.
    path = ws.dir / "level_0" / "turn_002.txt"
    ws.reset_level(0)
    ws.record([[5, 5]], level=0, turn_in_level=0, available=["ACTION1"])
    assert wmlib.frames(root=root)[(0, 0)].tolist() == [[5, 5]]
    assert not path.exists()
