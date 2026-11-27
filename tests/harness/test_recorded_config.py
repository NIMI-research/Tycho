from __future__ import annotations

import json

from tycho.config.run_config import recorded_config


def test_recorded_config_omits_credentials_and_operational_settings(monkeypatch) -> None:
    monkeypatch.setenv("LLM_BACKEND", "openai_responses")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("RUN_HARDWARE", "test-machine")

    snapshot = recorded_config()
    encoded = json.dumps(snapshot, sort_keys=True)
    model = snapshot["by_section"]["model"]

    assert "LLM_BASE_URL" not in encoded
    assert "OPENAI_API_KEY" not in encoded and "test-key" not in encoded
    assert "RUN_HARDWARE" not in encoded
    assert model["LLM_BACKEND"] == {"value": "openai_responses", "source": "env"}
    assert model["LLM_MODEL"] == {"value": "test-model", "source": "env"}
