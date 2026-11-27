"""Plugin entry point for the benchmark runner.

A module named in ``TYCHO_RUNNER_PLUGIN`` can provide any of:

    worker_environment(game, rank, game_count) -> (env, metadata)
        extra environment variables for the worker process of one game, plus status metadata
    APPROACH_MODULES: dict[str, str]
        further agent implementations selectable with ``--approach``
    POLICY_PATHS: tuple[str, ...]
        further source trees that belong to the fingerprint of a run

A plugin cannot alter prompts, actions, scoring, or agent state of the built-in approach. Without
the variable no plugin is loaded.
"""

from __future__ import annotations

import importlib
import os

PLUGIN_ENV = "TYCHO_RUNNER_PLUGIN"


def _module():
    name = os.environ.get(PLUGIN_ENV, "").strip()
    return importlib.import_module(name) if name else None


def worker_environment(game: str, rank: int, game_count: int) -> tuple[dict[str, str], dict]:
    """Return extra child environment and non-policy status metadata for one worker."""
    module = _module()
    if module is None or not hasattr(module, "worker_environment"):
        return {}, {}
    env, metadata = module.worker_environment(game=game, rank=rank, game_count=game_count)
    return {str(k): str(v) for k, v in (env or {}).items()}, dict(metadata or {})


def approach_modules() -> dict[str, str]:
    """Approach name -> module path, as registered by the plugin."""
    module = _module()
    return dict(getattr(module, "APPROACH_MODULES", {}) or {}) if module is not None else {}


def policy_paths() -> tuple[str, ...]:
    """Source trees the plugin adds to the run fingerprint."""
    module = _module()
    if module is None:
        return ()
    return tuple(str(path) for path in (getattr(module, "POLICY_PATHS", ()) or ()))
