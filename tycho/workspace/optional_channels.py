"""Plugin entry point for additional observation channels.

The built-in channels are the rendered image and the exact text grid. A module named in
``TYCHO_OBSERVATION_PLUGIN`` can add further content parts to each frame message. It provides:

    enabled() -> bool                 whether the channel is switched on for this run
    frame_parts(grid) -> list[dict]   content parts appended to the current frame message
    HEAVY_PART_KEYS: tuple[str, ...]  keys that mark those parts; only the newest frame message
                                      keeps them, older copies are dropped by history retention

A part is a provider-neutral dictionary; the transport in use has to understand its key. Without
the variable no plugin is loaded and every function here is a no-op.
"""

from __future__ import annotations

import importlib
import os

PLUGIN_ENV = "TYCHO_OBSERVATION_PLUGIN"


def _plugin():
    name = os.environ.get(PLUGIN_ENV, "").strip()
    return importlib.import_module(name) if name else None


def enabled() -> bool:
    plugin = _plugin()
    return bool(plugin is not None and plugin.enabled())


def frame_parts(grid) -> list[dict]:
    """Extra content parts for the frame message of `grid`; empty when no channel is active."""
    plugin = _plugin()
    if plugin is None or not plugin.enabled():
        return []
    return [part for part in (plugin.frame_parts(grid) or []) if isinstance(part, dict)]


def heavy_part_keys() -> tuple[str, ...]:
    plugin = _plugin()
    if plugin is None:
        return ()
    return tuple(getattr(plugin, "HEAVY_PART_KEYS", ()) or ())


def is_plugin_part(part) -> bool:
    """Whether a content part was contributed by the observation plugin."""
    return isinstance(part, dict) and any(key in part for key in heavy_part_keys())
