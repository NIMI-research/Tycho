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


def test_run_python_returns_what_was_printed_before_a_timeout(tmp_path) -> None:
    """A print before a slow search is returned when the process is stopped (no flush needed)."""
    ws = GameWorkspace("partial-output", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"))

    result = executor.execute("run_python", {
        "code": "print('candidates:', 5)\nimport time\ntime.sleep(60)\n",
        "timeout_s": 3,
    })

    assert result.startswith("(run_python did not finish within 3s; no conclusion about model correctness)")
    assert "[partial stdout before timeout]\ncandidates: 5" in result


def test_run_python_reports_a_killed_process_next_to_its_partial_output(tmp_path) -> None:
    ws = GameWorkspace("killed-output", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"))

    result = executor.execute("run_python", {
        "code": "import os, signal\nprint('table built')\nos.kill(os.getpid(), signal.SIGKILL)\n",
    })

    assert result == (
        "table built\n"
        "(the process exited with status -9 — it was probably killed, e.g. for exceeding the "
        "memory limit; the output above is what it printed before that)"
    )


def test_run_python_reports_container_kill_status_with_and_without_output(tmp_path, monkeypatch) -> None:
    ws = GameWorkspace("killed-status", root=str(tmp_path), render=False)
    sandbox = PythonSandbox(runtime="host")
    executor = ToolExecutor(ws, python_sandbox=sandbox)
    results = iter([
        SandboxResult("step 1\nstep 2\n", "", 137),
        SandboxResult("", "", 137),
        SandboxResult("done\n", "Traceback (most recent call last):\nValueError: x\n", 1),
        SandboxResult("done\n", "", 0),
    ])
    monkeypatch.setattr(sandbox, "run_source", lambda *args, **kwargs: next(results))

    assert executor._run_python("print(1)") == (
        "step 1\nstep 2\n"
        "(the process exited with status 137 — it was probably killed, e.g. for exceeding the "
        "memory limit; the output above is what it printed before that)"
    )
    assert executor._run_python("print(1)") == (
        "(no output; the process exited with status 137 — it was probably killed, e.g. for "
        "exceeding the memory limit)"
    )
    # An ordinary failure or success is reported as before.
    assert executor._run_python("print(1)") == (
        "done\n\n[stderr]\nTraceback (most recent call last):\nValueError: x\n"
    )
    assert executor._run_python("print(1)") == "done\n"


# Synthetic lines in the shape of a container client's structured log.
_INFRASTRUCTURE_STDERR = (
    'time="2026-01-02T03:04:05Z" level=warning msg="example warning"',
    'time="2026-01-02T03:04:05Z" level=warning msg="example warning" detail="a \\"quoted\\" value"',
    'time="2026-01-02T03:04:05Z" level=error msg="example error: not found"',
    'time="2026-01-02T03:04:05Z" level=warning msg="example retry" attempt=2',
)


def _print_to_stderr(lines) -> str:
    return "import sys\n" + "".join(f"print({line!r}, file=sys.stderr)\n" for line in lines)


def test_run_python_does_not_show_infrastructure_messages_as_stderr(tmp_path) -> None:
    """Log lines of the container client are not output of the program."""
    ws = GameWorkspace("stderr-noise", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"))

    # Only infrastructure lines on stderr: no [stderr] section at all.
    assert executor.execute("run_python", {
        "code": "print('ok')\n" + _print_to_stderr(_INFRASTRUCTURE_STDERR),
    }) == "ok\n"
    assert executor.execute("run_python", {
        "code": _print_to_stderr(_INFRASTRUCTURE_STDERR),
    }) == "(no output)"

    # What the program itself wrote stays, in order and unchanged.
    own = ("DeprecationWarning: old call", "Traceback (most recent call last):", "ValueError: x")
    mixed = (own[0], *_INFRASTRUCTURE_STDERR[:2], *own[1:], *_INFRASTRUCTURE_STDERR[2:])
    assert executor.execute("run_python", {
        "code": "print('ok')\n" + _print_to_stderr(mixed),
    }) == "ok\n\n[stderr]\n" + "\n".join(own) + "\n"


def test_run_python_timeout_does_not_show_infrastructure_messages_as_partial_stderr(tmp_path) -> None:
    ws = GameWorkspace("stderr-noise-timeout", root=str(tmp_path), render=False)
    executor = ToolExecutor(ws, python_sandbox=PythonSandbox(runtime="host"))
    slow = "sys.stderr.flush()\nimport time\ntime.sleep(60)\n"

    result = executor.execute("run_python", {
        "code": "print('candidates:', 5)\n" + _print_to_stderr(_INFRASTRUCTURE_STDERR) + slow,
        "timeout_s": 3,
    })
    assert result == (
        "(run_python did not finish within 3s; no conclusion about model correctness)\n"
        "[partial stdout before timeout]\ncandidates: 5"
    )

    result = executor.execute("run_python", {
        "code": _print_to_stderr(("searching", *_INFRASTRUCTURE_STDERR[2:])) + slow,
        "timeout_s": 3,
    })
    assert result == (
        "(run_python did not finish within 3s; no conclusion about model correctness)\n"
        "[partial stderr before timeout]\nsearching"
    )


def test_run_python_description_states_the_sandbox_memory_limit() -> None:
    from tycho.workspace import sandbox

    assert sandbox.CONTAINER_MEMORY_LIMIT == "1g"
    assert sandbox.container_memory_limit_text() == "1 GB"
    for world_model_enabled in (True, False):
        description = next(
            spec["description"] for spec in tool_specs(world_model_enabled=world_model_enabled)
            if spec["name"] == "run_python"
        )
        assert (
            f"In the container sandbox a call is limited to {sandbox.container_memory_limit_text()} "
            "of memory; a process that exceeds it is killed without a traceback (exit status 137). "
            "Pass the Python source as `code`."
        ) in description


def test_memory_limit_text_follows_the_sandbox_constant(monkeypatch) -> None:
    from tycho.workspace import sandbox

    monkeypatch.setattr(sandbox, "CONTAINER_MEMORY_LIMIT", "512m")
    assert sandbox.container_memory_limit_text() == "512 MB"


_STATE_MODEL = "from dataclasses import dataclass\n\n@dataclass\nclass State:\n    pos: int\n"


def test_edit_file_without_new_is_rejected_instead_of_deleting_the_match(tmp_path) -> None:
    ws = GameWorkspace("edit-missing-new", root=str(tmp_path), render=False, seed_world_model=False)
    executor = ToolExecutor(ws, wm_feedback_enabled=False)
    ws.write_file("helper.py", _STATE_MODEL)

    # The recorded failure: `new` was left out and the State header disappeared.
    result = executor.execute("edit_file", {"path": "helper.py", "old": "@dataclass\nclass State:\n"})

    assert result == (
        "(edit_file: required argument `new` is missing; nothing was changed. Call it again with "
        "`new` (pass an empty string to delete the matched text).)"
    )
    assert ws.read_file("helper.py") == _STATE_MODEL
    assert executor.execute(
        "Edit", {"path": "helper.py", "old": "    pos: int\n", "new": None}
    ).startswith("(Edit: required argument `new` is missing; nothing was changed.")
    assert ws.read_file("helper.py") == _STATE_MODEL

    # An explicit empty string is still a deletion, and an ordinary replacement still works.
    assert executor.execute(
        "edit_file", {"path": "helper.py", "old": "    pos: int\n", "new": "    pos: int = 0\n"}
    ) == "edited helper.py (replaced 1 occurrence)"
    assert executor.execute(
        "edit_file", {"path": "helper.py", "old": "@dataclass\n", "new": ""}
    ) == "edited helper.py (replaced 1 occurrence)"
    assert ws.read_file("helper.py") == (
        "from dataclasses import dataclass\n\nclass State:\n    pos: int = 0\n"
    )


def test_write_file_without_content_is_rejected_instead_of_emptying_the_file(tmp_path) -> None:
    ws = GameWorkspace("write-missing-content", root=str(tmp_path), render=False, seed_world_model=False)
    executor = ToolExecutor(ws, wm_feedback_enabled=False)
    ws.write_file("notes/level_0_insights.md", "the goal is the yellow cell\n")

    result = executor.execute("write_file", {"path": "notes/level_0_insights.md"})

    assert result == (
        "(write_file: required argument `content` is missing; nothing was changed. Call it again "
        "with `content` (pass an empty string to write an empty file).)"
    )
    assert ws.read_file("notes/level_0_insights.md") == "the goal is the yellow cell\n"
    # An explicit empty string still writes an empty file.
    assert executor.execute("write_file", {"path": "notes/empty.md", "content": ""}) == (
        "wrote 0 bytes to notes/empty.md"
    )
    assert (ws.dir / "notes" / "empty.md").read_text() == ""


def test_edit_function_without_code_is_rejected_by_name(tmp_path) -> None:
    ws = GameWorkspace("edit-function-missing-code", root=str(tmp_path), render=False, seed_world_model=False)
    executor = ToolExecutor(ws, wm_feedback_enabled=False)
    ws.write_file("helper.py", "def f():\n    return 1\n")

    result = executor.execute("edit_function", {"path": "helper.py", "name": "f"})

    assert result == (
        "(edit_function: required argument `code` is missing; nothing was changed. Call it again "
        "with `code` (pass the full new definition of the function).)"
    )
    assert ws.read_file("helper.py") == "def f():\n    return 1\n"
    assert executor.execute(
        "edit_function", {"path": "helper.py", "name": "f", "code": "def f():\n    return 2\n"}
    ).startswith("edit_function: replaced `f` in helper.py")


def test_commit_actions_example_is_a_valid_call_in_every_mode() -> None:
    """The description shown without a world model gave an example with guard type world_model."""
    import json

    from tycho.agent.action_commit import validate_commit_request

    def commit(**kwargs) -> dict:
        return next(spec for spec in tool_specs("generic", **kwargs) if spec["name"] == "commit_actions")

    variants = [
        {},
        {"world_model_enabled": False},
        {"include_builder": True},
        {"harness_fires_builder": True},
    ]
    for kwargs in variants:
        spec = commit(**kwargs)
        example = json.loads(spec["description"].split("Example: ", 1)[1].rstrip("."))
        offered = spec["schema"]["properties"]["guard"]["properties"]["type"]["enum"]
        assert example["guard"]["type"] in offered, kwargs
        normalized, error = validate_commit_request(
            example, available=["RESET", "ACTION4"], last_control=None,
            world_model_enabled=kwargs.get("world_model_enabled", True),
        )
        assert error == "" and normalized is not None, (kwargs, error)

    without_model = commit(world_model_enabled=False)["description"]
    assert "world_model" not in without_model
    assert without_model.endswith(
        'Example: {"actions":[{"action":"ACTION4"},{"action":"ACTION4"}],"guard":{"type":"none"}}.')
    # Modes with a world model keep their example.
    assert commit()["description"].endswith(
        'Example: {"actions":[{"action":"ACTION4"},{"action":"ACTION4"}],"guard":{"type":"world_model"}}.')
