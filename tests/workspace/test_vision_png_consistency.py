"""Offline checks of observation pixels and of prompt claims about saved/attached images."""
from __future__ import annotations

import base64
import builtins
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import socket

import numpy as np
from PIL import Image
import pytest

from tycho.workspace.workspace import GameWorkspace


# Independent ARC-AGI-3 display specification, in color-ID order.
PALETTE = [
    "FFFFFF", "CCCCCC", "999999", "666666", "333333", "000000", "E53AA3", "FF7BCC",
    "F93C31", "1E93FF", "88D8F1", "FFDC00", "FF851B", "921231", "4FCC30", "A356D6",
]
RGB = np.array(
    [[int(color[i:i + 2], 16) for i in (0, 2, 4)] for color in PALETTE],
    dtype=np.uint8,
)
GRID = np.tile(np.arange(16, dtype=np.int8).reshape(4, 4), (16, 16))


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("TYCHO_", "LLM_", "OPENAI_", "ANTHROPIC_")):
            monkeypatch.delenv(key)
    for key, value in {
        "LLM_MODEL": "dummy", "LLM_BACKEND": "openai",
        "LLM_BASE_URL": "http://127.0.0.1:9/v1", "LLM_API_KEY": "unused",
        "LLM_RETRY_BUDGET_S": "0", "TYCHO_MODE": "no_world_model",
        "TYCHO_VISION": "1", "TYCHO_RENDER_SCALE": "10", "TYCHO_TEXT_GRID": "diff",
        "TYCHO_ANIMATION_SUMMARY": "0", "TYCHO_SANDBOX_RUNTIME": "host",
        "TYCHO_MAX_TOKENS_RETRY": "0",
    }.items():
        monkeypatch.setenv(key, value)

    def no_socket(*args, **kwargs):
        raise AssertionError("This qualification must not use the network")

    monkeypatch.setattr(socket.socket, "connect", no_socket)
    original = builtins.__import__

    def without_optional_renderer(name, *args, **kwargs):
        if name.split(".")[0] in {"arc_agi", "matplotlib"}:
            raise ModuleNotFoundError(f"No module named '{name}'")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_optional_renderer)


def assert_png(png, grid, scale):
    with Image.open(BytesIO(png)) as image:
        assert image.format == "PNG" and image.mode == "RGB"
        assert image.size == (grid.shape[1] * scale, grid.shape[0] * scale)
        expected = RGB[grid].repeat(scale, axis=0).repeat(scale, axis=1)
        np.testing.assert_array_equal(np.asarray(image), expected)


@pytest.mark.parametrize("scale", [1, 6, 10, 32, None])
def test_real_palette_and_scale_without_optional_arcade_import(tmp_path, monkeypatch, scale):
    monkeypatch.delenv("TYCHO_RENDER_SCALE")
    ws = GameWorkspace("pixels", root=str(tmp_path), render_scale=scale, seed_world_model=False)
    ws.record(GRID, level=0, turn_in_level=0)
    assert_png(ws.current_png(0, 0), GRID, 6 if scale is None else scale)


def test_render_failure_is_visible(tmp_path, monkeypatch):
    ws = GameWorkspace("pixels", root=str(tmp_path), seed_world_model=False)

    def unavailable(*args, **kwargs):
        raise OSError("PNG write failed")

    monkeypatch.setattr(Image.Image, "save", unavailable)
    with pytest.raises(RuntimeError, match="Observation PNG rendering failed.*PNG write failed"):
        ws.record(GRID, level=0, turn_in_level=0)
    assert ws.current_png(0, 0) is None


@pytest.mark.parametrize("grid", [[[16]], [[-1]], [[1.5]], []])
def test_invalid_observation_cannot_become_a_plausible_png(tmp_path, grid):
    ws = GameWorkspace("pixels", root=str(tmp_path), seed_world_model=False)
    with pytest.raises(RuntimeError, match="2D integer array"):
        ws._render_png(ws.dir / "invalid.png", grid)
    assert not (ws.dir / "invalid.png").exists()


@pytest.mark.parametrize(("saved", "attached"), [(False, False), (True, False), (True, True)])
def test_prompt_claims_artifacts_separately_from_configuration(saved, attached):
    from tycho.prompts.render import render_prompt

    text = render_prompt(
        "actor.user", header="frame", level=0, turn_in_level=0, frame_boundary="game_start",
        ld="level_0", turn3="000", wm_variant="none",
        show_grid=False, show_diff=False, diff="", no_op=False, plan_hint=None,
        vision=True, png_saved=saved, image_attached=attached,
    )
    assert ("use the attached image for layout" in text) is attached
    assert (".txt and .png" in text) is saved
