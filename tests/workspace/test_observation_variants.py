"""The verifier intentionally ignores legacy multi-grid observation variants."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tycho.workspace import wmlib_template as wmlib


def _write_grid(path: Path, grid: list[list[int]]) -> None:
    path.write_text(
        "\n".join(" ".join(format(value, "x") for value in row) for row in grid)
        + "\n"
    )


def _workspace(root: Path) -> None:
    level = root / "level_0"
    level.mkdir()
    _write_grid(level / "turn_000.txt", [[0, 0]])
    _write_grid(level / "turn_001.txt", [[1, 0]])
    (level / "turn_001.json").write_text(json.dumps({
        "action": "ACTION1",
        "row": None,
        "col": None,
    }))


@dataclass
class State:
    turn: int


class LegacyVariantModel:
    variant_calls = 0

    @staticmethod
    def init_state(grid0, level):
        return State(0)

    @staticmethod
    def transition(state, action):
        return State(state.turn + 1)

    @staticmethod
    def render(state):
        return np.asarray([[0, 0]], dtype=np.int16)

    @classmethod
    def observation_variants(cls, state):
        cls.variant_calls += 1
        return [np.asarray([[1, 0]], dtype=np.int16)]

    @staticmethod
    def outcome(state):
        return "ongoing"


def test_legacy_observation_variants_are_not_called_or_accepted(tmp_path: Path) -> None:
    _workspace(tmp_path)
    LegacyVariantModel.variant_calls = 0

    result = wmlib.verify(LegacyVariantModel, root=str(tmp_path))

    assert result["simulation_accuracy"] == 0
    assert result["strict_simulation_accuracy"] == 0
    assert result["variant_used"] == 0
    assert result["variant_limit"] == 0
    assert LegacyVariantModel.variant_calls == 0
    assert result["first_divergence"] is not None
