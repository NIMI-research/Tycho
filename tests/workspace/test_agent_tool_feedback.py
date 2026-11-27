from __future__ import annotations

from pathlib import Path

from tycho.workspace.agent_tools import ToolExecutor, tool_specs
from tycho.workspace.sandbox import PythonSandbox, SandboxResult
from tycho.workspace.workspace import GameWorkspace


def test_comment_only_model_edit_skips_auto_verification(tmp_path, monkeypatch) -> None:
    ws = GameWorkspace("ast-skip", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws)
    calls = []
    monkeypatch.setattr(executor, "_run_python", lambda code, timeout=15: calls.append(timeout) or "verified")

    executor.execute("write_file", {"path": "world_model.py", "content": "VALUE = 1\n"})
    assert calls == [60]
    result = executor.execute(
        "edit_file",
        {"path": "world_model.py", "old": "VALUE = 1", "new": "# explanatory comment\nVALUE = 1"},
    )
    assert "syntax tree is unchanged" in result
    assert calls == [60]

    executor.execute("edit_file", {"path": "world_model.py", "old": "VALUE = 1", "new": "VALUE = 2"})
    assert calls == [60, 60]


def test_run_python_timeout_reports_observation_without_diagnosis(tmp_path, monkeypatch) -> None:
    ws = GameWorkspace("timeout", root=str(tmp_path), render=False)
    sandbox = PythonSandbox(runtime="host")
    executor = ToolExecutor(ws, python_sandbox=sandbox)
    monkeypatch.setattr(
        sandbox,
        "run_source",
        lambda *args, **kwargs: SandboxResult("checkpoint 12\n", "still searching\n", -1, timed_out=True),
    )
    result = executor._run_python("print('slow')", timeout=7)
    assert result.startswith("(run_python did not finish within 7s; no conclusion about model correctness)")
    assert "[partial stdout before timeout]\ncheckpoint 12" in result
    assert "[partial stderr before timeout]\nstill searching" in result
    assert "infinite" not in result


def test_run_python_tool_accepts_bounded_explicit_timeout(tmp_path, monkeypatch) -> None:
    ws = GameWorkspace("timeout-arg", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws)
    calls = []
    monkeypatch.setattr(
        executor,
        "_run_python",
        lambda code, timeout=15: calls.append((code, timeout)) or "ok",
    )

    assert executor.execute("run_python", {"code": "print(1)", "timeout_s": 120}) == "ok"
    assert calls == [("print(1)", 120)]
    assert "timeout_s must be an integer" in executor.execute(
        "run_python", {"code": "print(1)", "timeout_s": 2.5}
    )


def test_tool_execution_records_wall_time(tmp_path, monkeypatch) -> None:
    ws = GameWorkspace("timing", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws)
    stamps = iter((10.0, 10.125))
    monkeypatch.setattr("tycho.workspace.agent_tools.time.perf_counter", lambda: next(stamps))
    monkeypatch.setattr(executor, "_execute", lambda *_args, **_kwargs: "ok")

    assert executor.execute("ls", {"path": "."}) == "ok"
    assert executor.last_duration_ms == 125


def test_run_python_tool_documents_persistent_helper_modules() -> None:
    wm = next(s for s in tool_specs(world_model_enabled=True) if s["name"] == "run_python")["description"]
    no_wm = next(s for s in tool_specs(world_model_enabled=False) if s["name"] == "run_python")["description"]

    assert "workspace files do" in wm
    assert "reusable Python helper modules" in wm
    assert "`import helper`" in wm
    assert "analysis helper modules" in no_wm
    assert "world_model" not in no_wm
    spec = next(s for s in tool_specs(world_model_enabled=True) if s["name"] == "run_python")
    assert spec["schema"]["properties"]["timeout_s"]["maximum"] == 300


def test_tool_output_hides_host_paths(tmp_path, monkeypatch) -> None:
    ws = GameWorkspace("portable-output", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws)
    workspace_file = ws.dir / "notes" / "evidence.txt"
    unrelated_host_file = Path.home() / "unrelated-checkout" / ".git" / "config"

    def fail_with_paths(_path: str) -> str:
        raise FileNotFoundError(f"{workspace_file}; {unrelated_host_file}")

    monkeypatch.setattr(ws, "ls", fail_with_paths)
    result = executor.execute("ls", {"path": "."})

    assert "/workspace/notes/evidence.txt" in result
    assert "<host-path>" in result
    assert str(tmp_path) not in result
    assert str(Path.home()) not in result
    assert "unrelated-checkout" not in result


def _feedback_executor(tmp_path, monkeypatch, **kwargs):
    """Executor whose run_python really runs, with the feedback probe replaced by a marker."""
    import tycho.workspace.agent_tools as agent_tools

    ws = GameWorkspace("run-python-feedback", root=str(tmp_path), render=False)
    monkeypatch.setattr(agent_tools, "_WM_FEEDBACK_PROBE", "print('PROBE RAN')")
    return ws, ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"), **kwargs)


def test_run_python_write_to_world_model_gets_auto_feedback(tmp_path, monkeypatch) -> None:
    ws, executor = _feedback_executor(tmp_path, monkeypatch)

    result = executor.execute("run_python", {
        "code": "open('world_model.py', 'w').write('VALUE = 1\\n'); print('wrote')",
    })
    assert result.startswith("wrote")
    assert "[auto world-model feedback]\nPROBE RAN" in result
    assert (ws.dir / "world_model.py").read_text() == "VALUE = 1\n"

    # A model left unparseable is still reported on; the probe says that it does not load.
    broken = executor.execute("run_python", {
        "code": "open('world_model.py', 'w').write('def broken(:\\n')",
    })
    assert "[auto world-model feedback]\nPROBE RAN" in broken


def test_run_python_without_a_model_change_gets_no_feedback(tmp_path, monkeypatch) -> None:
    ws, executor = _feedback_executor(tmp_path, monkeypatch)

    for code in (
        "print(1)",
        "import world_model; print(world_model.outcome(None))",
        # comment-only rewrite: same syntax tree
        "s = open('world_model.py').read(); open('world_model.py', 'w').write(s + '\\n# note\\n')",
        "open('helper.py', 'w').write('VALUE = 1\\n')",
        "import os; os.remove('world_model.py')",
    ):
        assert "auto world-model feedback" not in executor.execute("run_python", {"code": code})


def test_run_python_feedback_respects_the_feedback_switch(tmp_path, monkeypatch) -> None:
    _, executor = _feedback_executor(tmp_path, monkeypatch, wm_feedback_enabled=False)
    result = executor.execute("run_python", {
        "code": "open('world_model.py', 'w').write('VALUE = 1\\n'); print('wrote')",
    })
    assert "auto world-model feedback" not in result


def test_run_python_feedback_probe_runs_only_on_change(tmp_path, monkeypatch) -> None:
    ws = GameWorkspace("run-python-feedback-cost", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws)
    calls = []

    def fake_run(code, timeout=15):
        calls.append(timeout)
        if code == "rewrite":
            (ws.dir / "world_model.py").write_text("VALUE = 2\n")
        return "ran"

    monkeypatch.setattr(executor, "_run_python", fake_run)
    assert executor.execute("run_python", {"code": "inspect"}) == "ran"
    assert calls == [15]
    assert "[auto world-model feedback]" in executor.execute("run_python", {"code": "rewrite"})
    assert len(calls) == 3  # the call itself plus one probe


def test_feedback_probe_receives_planner_limits_and_its_own_budget(tmp_path, monkeypatch) -> None:
    """The sandbox does not inherit the harness environment, so the limits travel in the source."""
    ws = GameWorkspace("probe-limits", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws)
    sources = []
    monkeypatch.setattr(
        executor, "_run_python", lambda code, timeout=15: sources.append((code, timeout)) or "ok"
    )
    monkeypatch.delenv("TYCHO_AUTO_PLAN_MAX_NODES", raising=False)
    monkeypatch.delenv("TYCHO_AUTO_PLAN_TIMEOUT_S", raising=False)

    executor.execute("write_file", {"path": "world_model.py", "content": "VALUE = 1\n"})
    source, timeout = sources[-1]
    assert timeout == 60
    prelude = source.split("\n", 2)[1]
    assert "'TYCHO_AUTO_PLAN_MAX_NODES': '50000'" in prelude
    assert "'TYCHO_AUTO_PLAN_TIMEOUT_S': '30'" in prelude
    assert "'TYCHO_PROBE_BUDGET_S': '60'" in prelude

    monkeypatch.setenv("TYCHO_AUTO_PLAN_MAX_NODES", "1234")
    monkeypatch.setenv("TYCHO_AUTO_PLAN_TIMEOUT_S", "7")
    executor.execute("write_file", {"path": "world_model.py", "content": "VALUE = 2\n"})
    prelude = sources[-1][0].split("\n", 2)[1]
    assert "'TYCHO_AUTO_PLAN_MAX_NODES': '1234'" in prelude
    assert "'TYCHO_AUTO_PLAN_TIMEOUT_S': '7'" in prelude
    assert "'TYCHO_PROBE_BUDGET_S': '60'" in prelude


