"""Smoke-test level-boundary consolidation without calling an LLM.

The level-complete path is easy to regress because the engine has already advanced to the next
level by the time choose_action() re-enters. This test drives that exact shape with synthetic frames:
old level solved, terminal event already written by the harness, then the next level arrives.
"""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from arcengine import GameAction


def _set_env(mode: str) -> dict:
    old = dict(os.environ)
    os.environ.update({
        "LLM_MODEL": "dummy",
        "LLM_BACKEND": "openai",
        "LLM_BASE_URL": "http://127.0.0.1:9",
        "LLM_API_KEY": "dummy",
        "MPLCONFIGDIR": "/tmp",
        "TYCHO_MODE": mode,
        "TYCHO_VISION": "0",
        "TYCHO_TEXT_GRID": "full",
    })
    return old


def _restore_env(old: dict) -> None:
    os.environ.clear()
    os.environ.update(old)


def _frame(grid, levels_completed=0, state="NOT_FINISHED"):
    return SimpleNamespace(frame=grid, levels_completed=levels_completed, state=state)


def _run(mode: str, *, summary_writes_note: bool = True) -> dict[str, bool]:
    """Drive one level boundary. With ``summary_writes_note=False`` the model's summary pass
    writes nothing, so the harness has to produce the carry-forward note itself."""
    old_env = _set_env(mode)
    try:
        from tycho.agent.agent import TychoAgent

        class StubTycho(TychoAgent):
            def __init__(self):
                super().__init__()
                self.summary_prompts: list[str] = []
                self.summary_calls = 0
                self.builder_reasons: list[str] = []
                self.action_prompts: list[str] = []

            def _latest_boundary_prompt(self) -> str:
                for msg in reversed(self.history):
                    content = msg.get("content")
                    if msg.get("role") == "user" and isinstance(content, str) and "COMPLETED level" in content:
                        return content
                return ""

            def _invoke_builder(self, reason: str, *, reserve_calls: int = 0) -> str:
                self.builder_reasons.append(reason)
                return "World-model builder report (stub): confidence: high\nrecommended_action: ACTION1"

            def _chat(self, call_type, max_tokens=None):
                if call_type in {"level_summary", "level_boundary"}:
                    self.summary_calls += 1
                    prompt = self._latest_boundary_prompt()
                    if prompt and not self.summary_prompts:
                        self.summary_prompts.append(prompt)
                    if not summary_writes_note:
                        return {"text": "done", "tool_calls": []}
                    if self.summary_calls == 1:
                        tool_calls = [
                            {"id": "w1", "name": "write_file", "input": {
                                "path": "notes/level_0_insights.md",
                                "content": "terminal showed the goal state\n"}},
                            {"id": "w2", "name": "write_file", "input": {
                                "path": "notes/world_model.md",
                                "content": "terminal-derived model insight\n"}},
                        ]
                        if mode in ("orchestrator", "trigger"):
                            tool_calls.append({"id": "bad-wm", "name": "write_file", "input": {
                                "path": "world_model.py",
                                "content": "BAD = True\n",
                            }})
                        return {"text": "writing boundary notes", "tool_calls": tool_calls}
                    return {"text": "done", "tool_calls": []}

                content = self.history[-1].get("content") if self.history else ""
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    text = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
                else:
                    text = ""
                self.action_prompts.append(text)
                return {"text": "act", "tool_calls": [
                    {"id": "a1", "name": "take_action", "input": {"action": "ACTION1"}},
                ]}

        with TemporaryDirectory() as td:
            agent = StubTycho()
            agent.reset("boundary_smoke", [GameAction.ACTION1], ws_root=td)
            initial = [[0, 0], [1, 1]]
            terminal = [[0, 0], [2, 2]]
            next_init = [[3, 3], [4, 4]]

            first = agent.choose_action([], _frame([initial], 0), [GameAction.ACTION1])
            agent.ws.record_solved(0, first.action.name)
            agent.ws.record_terminal(0, terminal, action=first.action.name)
            second = agent.choose_action([], _frame([terminal, next_init], 1), [GameAction.ACTION1])

            ws = Path(agent.ws.dir)
            history_text = "\n".join(
                msg.get("content", "") if isinstance(msg.get("content"), str) else
                "\n".join(p.get("text", "") for p in msg.get("content", []) if isinstance(p, dict))
                for msg in agent.history
            )
            boundary_prompt = agent.summary_prompts[0] if agent.summary_prompts else ""
            world_model_text = (ws / "world_model.py").read_text()
            level_note = (ws / "notes" / "level_0_insights.md").read_text()
            checks = {
                "level_notes_written": bool(level_note),
                "new_level_prompt_no_previous_terminal_block": "[previous level WON]" not in history_text,
                "new_level_prompt_mentions_carry_files": (
                    "If notes/level_0_insights.md exists, read it." in history_text
                    and "If you have derived a reliable world model" not in history_text
                    and (
                        # Neither the stub actor nor the stub builder ever edits world_model.py, so
                        # it is still the seed template and the level start says so, naming who
                        # has not written it.
                        "world_model.py is still the unedited seed template; it models nothing yet. "
                        "The file persists across levels and is only changed by your own edits."
                        in history_text
                        if agent._mode_spec.actor_writes_wm
                        else "world_model.py is still the unedited seed template; the builder has "
                        "not written a model yet." in history_text
                        and "it models nothing yet" not in history_text
                    )
                ),
                "agent_advanced_to_level_1": agent.level == 1 and agent.turn_in_level == 1,
                "new_level_grid_recorded": (ws / "level_1" / "turn_000.txt").exists(),
                "old_terminal_record_still_present": (ws / "level_0" / "terminal.txt").exists(),
                "actions_returned": first.action.name == "ACTION1" and second.action.name == "ACTION1",
            }
            if summary_writes_note:
                checks.update({
                    "summary_prompt_mentions_terminal": (
                        "terminal.txt" in boundary_prompt
                        and "terminal.json" in boundary_prompt
                    ),
                    "summary_prompt_blocks_action": "Do not take an action" in boundary_prompt,
                    "summary_prompt_says_tool_call_code_is_not_kept": (
                        "code written inside Python tool calls is lost when the conversation is cleared"
                        in boundary_prompt
                        and "save it as a file and name that file in the level insights"
                        in boundary_prompt
                    ),
                    "world_model_notes_written": (
                        (ws / "notes" / "world_model.md").read_text().strip()
                        == "terminal-derived model insight"
                    ),
                })
            else:
                checks.update({
                    "fallback_follows_one_summary_call": agent.summary_calls == 1,
                    "fallback_names_its_reason": (
                        "LLM consolidation did not produce the requested note" in level_note
                    ),
                    "deterministic_summary_is_marked": (
                        "tycho deterministic level carry-forward" in level_note
                    ),
                    "deterministic_summary_contains_exact_evidence": (
                        "Exact solved metadata" in level_note
                        and "Exact terminal metadata" in level_note
                        and '"action":"ACTION1"' in level_note
                    ),
                    "deterministic_summary_is_compact_valid_metadata": (
                        "terminal_grid" not in level_note
                        and "truncated" not in level_note
                        and '"source":"level_0/terminal.json"' in level_note
                        and len(level_note.encode("utf-8")) < 5_000
                    ),
                    "deterministic_summary_mentions_persistent_state": (
                        "notes/playbook.md" in level_note
                        and "world_model.py" in level_note
                    ),
                })
            if mode in ("orchestrator", "trigger"):
                checks["builder_owned_prompt_variant"] = (
                    "world_model.py is builder-owned in this mode" in boundary_prompt
                )
                checks["builder_owned_summary_write_blocked"] = "BAD = True" not in world_model_text
            if mode == "trigger":
                checks.update({
                    "level_start_builder_fired": (
                        len(agent.builder_reasons) == 1
                        and "level 1 just started" in agent.builder_reasons[0]
                    ),
                    "builder_reason_reads_boundary_note": (
                        "If notes/level_0_insights.md exists, read it." in agent.builder_reasons[0]
                        and "reliable world model" in agent.builder_reasons[0]
                        and "init_state/render/outcome" in agent.builder_reasons[0]
                    ),
                    "builder_report_precedes_actor_action": (
                        bool(agent.action_prompts)
                        and agent.action_prompts[-1].startswith("[auto world-model builder fired")
                    ),
                })
            elif mode == "orchestrator":
                checks["orchestrator_builder_not_auto_fired"] = len(agent.builder_reasons) == 0
            elif summary_writes_note:
                checks["single_prompt_can_update_model"] = (
                    "update world_model.py" in boundary_prompt
                )
            else:
                checks["deterministic_single_keeps_world_model"] = (
                    "world_model.py" in level_note
                )
            return checks
    finally:
        _restore_env(old_env)


def test_level_boundary_modes():
    for mode in ("single", "orchestrator", "trigger"):
        checks = _run(mode)
        assert all(checks.values()), {mode: checks}


def test_level_note_falls_back_to_exact_carry_forward_when_the_summary_writes_none():
    checks = _run("single", summary_writes_note=False)
    assert all(checks.values()), checks


def test_level_summary_tool_failure_is_fully_fail_open() -> None:
    old_env = _set_env("no_world_model")
    try:
        from tycho.agent.agent import TychoAgent

        class StubTycho(TychoAgent):
            def _chat(self, call_type, max_tokens=None):
                assert call_type == "level_summary"
                return {
                    "text": "reading exact evidence",
                    "tool_calls": [{
                        "id": "r1",
                        "name": "read_file",
                        "input": {"path": "level_0/terminal.json"},
                    }],
                }

        with TemporaryDirectory() as td:
            agent = StubTycho()
            agent.reset("boundary_tool_failure", [GameAction.ACTION1], ws_root=td)
            agent.ws.record_solved(0, "ACTION1")
            agent.ws.record_terminal(0, [[1]], action="ACTION1")

            def fail_tool(_name, _args):
                raise RuntimeError("synthetic tool failure")

            agent.exec.execute = fail_tool
            agent._summarize_level()

            note = (Path(agent.ws.dir) / "notes" / "level_0_insights.md").read_text()
            assert "RuntimeError during level consolidation" in note
    finally:
        _restore_env(old_env)


def _consolidation_cut_off(rounds: str | None) -> tuple[int, str, str]:
    """Run one consolidation in which every reply still calls a tool and none writes the note."""
    old_env = _set_env("single")
    os.environ["TYCHO_SANDBOX_RUNTIME"] = "host"
    if rounds is None:
        os.environ.pop("TYCHO_LEVEL_SUMMARY_MAX_ROUNDS", None)
    else:
        os.environ["TYCHO_LEVEL_SUMMARY_MAX_ROUNDS"] = rounds
    try:
        from tycho.agent.agent import TychoAgent

        class StubTycho(TychoAgent):
            def __init__(self):
                super().__init__()
                self.summary_calls = 0

            def _chat(self, call_type, max_tokens=None):
                assert call_type == "level_summary"
                self.summary_calls += 1
                return {"text": "still inspecting", "tool_calls": [{
                    "id": f"r{self.summary_calls}", "name": "read_file",
                    "input": {"path": "level_0/terminal.json"},
                }]}

        with TemporaryDirectory() as td:
            agent = StubTycho()
            agent.reset("boundary_rounds", [GameAction.ACTION1], ws_root=td)
            agent.ws.record_solved(0, "ACTION1")
            agent.ws.record_terminal(0, [[1]], action="ACTION1")
            agent._summarize_level()
            prompt = next(
                message["content"] for message in agent.history
                if message.get("role") == "user" and isinstance(message.get("content"), str)
                and "COMPLETED level" in message["content"]
            )
            note = (Path(agent.ws.dir) / "notes" / "level_0_insights.md").read_text()
            return agent.summary_calls, prompt, note
    finally:
        _restore_env(old_env)


def test_consolidation_prompt_states_the_reply_limit_the_loop_enforces() -> None:
    calls, prompt, note = _consolidation_cut_off(None)

    # Unchanged behaviour: three replies, then the deterministic fallback note.
    assert calls == 3
    assert "LLM consolidation did not produce the requested note" in note
    assert "summary pass did not create the requested note" in note
    # The prompt now says so and asks for the required note before anything else.
    assert "This step gives you at most 3 replies and ends earlier when a reply contains no tool call" in prompt
    assert prompt.index("First, in your first reply, write a concise carry-forward summary") < prompt.index(
        "After that, with the replies that remain, use the terminal evidence"
    )


def test_consolidation_reply_limit_follows_the_setting() -> None:
    calls, prompt, _note = _consolidation_cut_off("5")

    assert calls == 5
    assert "This step gives you at most 5 replies" in prompt


def test_consolidation_reply_limit_setting_is_validated_and_recorded() -> None:
    import pytest

    from tycho.config.run_config import BUILTIN_CONFIG_KEYS, _BY_ENV, _flatten, recorded_config
    from tycho.config.settings import TychoSettings

    old_env = _set_env("single")
    try:
        os.environ.pop("TYCHO_LEVEL_SUMMARY_MAX_ROUNDS", None)
        assert TychoSettings.from_env().level_summary_max_rounds == 3
        key = _BY_ENV["TYCHO_LEVEL_SUMMARY_MAX_ROUNDS"]
        assert key.default == "3" and key.section == "orchestration"
        assert key in BUILTIN_CONFIG_KEYS
        assert _flatten({"orchestration": {"level_summary_max_rounds": 6}}) == {
            "TYCHO_LEVEL_SUMMARY_MAX_ROUNDS": 6}
        recorded = recorded_config()
        assert recorded["by_section"]["orchestration"]["TYCHO_LEVEL_SUMMARY_MAX_ROUNDS"] == {
            "value": "3", "source": "default"}

        os.environ["TYCHO_LEVEL_SUMMARY_MAX_ROUNDS"] = "6"
        assert TychoSettings.from_env().level_summary_max_rounds == 6
        recorded = recorded_config()
        assert recorded["by_section"]["orchestration"]["TYCHO_LEVEL_SUMMARY_MAX_ROUNDS"] == {
            "value": "6", "source": "env"}

        os.environ["TYCHO_LEVEL_SUMMARY_MAX_ROUNDS"] = "0"
        with pytest.raises(ValueError, match="level_summary_max_rounds"):
            TychoSettings.from_env()
    finally:
        _restore_env(old_env)


def test_builder_handoff_during_consolidation_is_refused_by_name() -> None:
    """In the orchestrator policy the call is answered by name, not as an unknown tool."""
    old_env = _set_env("orchestrator")
    os.environ["TYCHO_SANDBOX_RUNTIME"] = "host"
    try:
        from tycho.agent.agent import TychoAgent
        from tycho.workspace.agent_tools import canonical

        class StubTycho(TychoAgent):
            def __init__(self):
                super().__init__()
                self.summary_calls = 0
                self.builder_reasons: list[str] = []
                self.offered: set[str] = set()

            def _invoke_builder(self, reason: str, *, reserve_calls: int = 0) -> str:
                self.builder_reasons.append(reason)
                return "World-model builder report (stub)"

            def _chat(self, call_type, max_tokens=None):
                assert call_type == "level_summary"
                self.summary_calls += 1
                self.offered = {
                    canonical(tool["name"])
                    for tool in getattr(self, "_active_tools_spec", self._tools_spec)
                }
                if self.summary_calls == 1:
                    return {"text": "asking the builder", "tool_calls": [{
                        "id": "b1", "name": "invoke_builder", "input": {"reason": "model the goal"},
                    }]}
                if self.summary_calls == 2:
                    return {"text": "writing the note", "tool_calls": [{
                        "id": "w1", "name": "write_file", "input": {
                            "path": "notes/level_0_insights.md", "content": "goal: reach the mark\n"},
                    }]}
                return {"text": "done", "tool_calls": []}

        with TemporaryDirectory() as td:
            agent = StubTycho()
            agent.reset("boundary_builder_call", [GameAction.ACTION1], ws_root=td)
            agent.ws.record_solved(0, "ACTION1")
            agent.ws.record_terminal(0, [[1]], action="ACTION1")
            agent._summarize_level()

            outputs = [
                result["output"]
                for message in agent.history if message.get("role") == "tool"
                for result in message.get("results", [])
            ]
            prompt = next(
                message["content"] for message in agent.history
                if message.get("role") == "user" and isinstance(message.get("content"), str)
                and "COMPLETED level" in message["content"]
            )
            assert outputs[0] == (
                "(invoke_builder is unavailable during level consolidation; the builder was not "
                "run. Write model-relevant insight to notes/world_model.md and invoke the builder "
                "on the next level.)"
            )
            assert not any("unknown tool" in output for output in outputs)
            assert agent.builder_reasons == []          # nothing ran, as before
            # The tool list of the call is the actor's own (unchanged), so the prompt says it.
            assert "invoke_builder" in agent.offered
            assert ("world_model.py is builder-owned in this mode. `invoke_builder` is not "
                    "available in this step.") in prompt
            assert (Path(agent.ws.dir) / "notes" / "level_0_insights.md").read_text() == (
                "goal: reach the mark\n")
    finally:
        _restore_env(old_env)


def test_only_the_orchestrator_consolidation_prompt_mentions_the_builder_handoff() -> None:
    from tycho.prompts.render import render_prompt

    def scribe(**context) -> str:
        return render_prompt("scribe.user", level=2, max_rounds=3, **context)

    assert "`invoke_builder` is not available in this step." in scribe(
        actor_writes_wm=False, wm_variant="orch")
    for context in (
        {"actor_writes_wm": False, "wm_variant": "trigger"},
        {"actor_writes_wm": False, "wm_variant": "none"},
        {"actor_writes_wm": True, "wm_variant": "single"},
        {"actor_writes_wm": False},
    ):
        assert "invoke_builder" not in scribe(**context), context


def main() -> int:
    ok = True
    for mode in ("single", "orchestrator", "trigger"):
        print(f"=== {mode} ===")
        checks = _run(mode)
        for name, passed in checks.items():
            print(f"  {name}: {passed}")
            ok = ok and passed
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
