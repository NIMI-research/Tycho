from __future__ import annotations

import json
from pathlib import Path

import pytest

from tycho.workspace import sandbox as sandbox_module
from tycho.workspace.sandbox import PythonSandbox, SandboxError, SandboxResult


def test_auto_runtime_tries_docker_first(monkeypatch) -> None:
    monkeypatch.setattr(sandbox_module, "_runtime_usable", lambda name, timeout=8.0: True)

    assert sandbox_module.resolve_runtime("auto") == "docker"


def test_auto_runtime_uses_healthy_backend(monkeypatch) -> None:
    monkeypatch.setattr(
        sandbox_module,
        "_runtime_usable",
        lambda name, timeout=8.0: name == "bubblewrap",
    )

    assert sandbox_module.resolve_runtime("auto") == "bubblewrap"


def test_named_compatible_cli_is_used_when_it_answers(monkeypatch) -> None:
    probed = []

    def usable(name, timeout=8.0):
        probed.append(name)
        return name == "compat-cli"

    monkeypatch.setattr(sandbox_module, "_runtime_usable", usable)

    assert sandbox_module.resolve_runtime("compat-cli") == "compat-cli"
    assert probed == ["compat-cli"]  # an explicit name is never replaced by another runtime
    with pytest.raises(SandboxError, match="unknown TYCHO_SANDBOX_RUNTIME"):
        sandbox_module.resolve_runtime("not a cli; rm")


def test_explicit_unavailable_runtime_fails(monkeypatch) -> None:
    monkeypatch.setattr(sandbox_module, "_runtime_usable", lambda *args, **kwargs: False)

    with pytest.raises(SandboxError, match="did not succeed"):
        sandbox_module.resolve_runtime("docker")


def test_container_command_has_fixed_isolation_policy(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox_module, "_runtime_usable", lambda *args, **kwargs: True)
    script = tmp_path / "probe.py"
    script.write_text("print('ok')\n")
    runner = PythonSandbox(runtime="docker", image="example/sandbox@sha256:123")

    command = runner.command(tmp_path, script, name="probe")

    assert command[:3] == ["docker", "run", "--rm"]
    assert "--init" in command
    assert ["--network", "none"] == command[
        command.index("--network") : command.index("--network") + 2
    ]
    assert ["--log-driver", "none"] == command[
        command.index("--log-driver") : command.index("--log-driver") + 2
    ]
    assert "--read-only" in command
    assert ["--cap-drop", "ALL"] == command[
        command.index("--cap-drop") : command.index("--cap-drop") + 2
    ]
    assert ["--security-opt", "no-new-privileges"] == command[
        command.index("--security-opt") : command.index("--security-opt") + 2
    ]
    assert "nofile=256:256" in command
    assert "fsize=16777216:16777216" in command
    assert not any("API_KEY" in value for value in command)
    assert ["--memory", sandbox_module.CONTAINER_MEMORY_LIMIT] == command[
        command.index("--memory") : command.index("--memory") + 2
    ]
    assert command[-5:] == [
        "example/sandbox@sha256:123",
        "python",
        "-B",
        "-u",
        "/workspace/probe.py",
    ]


def test_bubblewrap_command_has_fixed_isolation_policy(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox_module, "_runtime_usable", lambda *args, **kwargs: True)
    script = tmp_path / "probe.py"
    script.write_text("print('ok')\n")
    runner = PythonSandbox(runtime="bubblewrap")

    command = runner.command(tmp_path, script, name="unused")

    assert command[0] == "bwrap"
    assert "--unshare-net" in command
    assert "--clearenv" in command
    assert ["--cap-drop", "ALL"] == command[
        command.index("--cap-drop") : command.index("--cap-drop") + 2
    ]
    assert ["--dir", "/proc"] == command[
        command.index("/proc") - 1 : command.index("/proc") + 1
    ]
    assert "--proc" not in command
    assert [str(tmp_path.resolve()), "/workspace"] == command[
        command.index("--bind") + 1 : command.index("--bind") + 3
    ]
    assert command[-3:] == ["-B", "-u", "/workspace/probe.py"]


def test_host_runner_executes_workspace_source(tmp_path) -> None:
    runner = PythonSandbox(runtime="host")

    result = runner.run_source(tmp_path, "print(6 * 7)\n", timeout=5)

    assert result.returncode == 0
    assert result.stdout.strip() == "42"
    assert not result.timed_out
    assert not list(Path(tmp_path).glob(".tycho-run-*.py"))


def test_runner_bounds_captured_output(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox_module, "MAX_STDOUT_CHARS", 32)
    runner = PythonSandbox(runtime="host")

    result = runner.run_source(tmp_path, "print('x' * 1000)\n", timeout=5)

    assert result.returncode == 0
    assert result.stdout.startswith("x" * 32)
    assert "output truncated by sandbox" in result.stdout


def test_timeout_returns_partial_output_and_cleans_source(tmp_path) -> None:
    runner = PythonSandbox(runtime="host")

    result = runner.run_source(
        tmp_path,
        "import time\nprint('before', flush=True)\ntime.sleep(10)\n",
        timeout=0.1,
    )

    assert result.timed_out
    assert result.stdout.strip() == "before"
    assert not list(Path(tmp_path).glob(".tycho-run-*.py"))


def test_output_printed_without_a_flush_survives_a_timeout(tmp_path) -> None:
    """Block-buffered stdout lost everything a program printed before it was stopped."""
    runner = PythonSandbox(runtime="host")

    assert runner.command(tmp_path, _script(tmp_path), name="unused")[1:3] == ["-B", "-u"]
    result = runner.run_source(
        tmp_path,
        "import time\nprint('before the search')\ntime.sleep(30)\n",
        timeout=1.5,
    )

    assert result.timed_out
    assert result.stdout.strip() == "before the search"


def _script(tmp_path) -> Path:
    script = tmp_path / "probe.py"
    script.write_text("print('ok')\n")
    return script


# Synthetic lines in the shape of a container client's structured log.
_CLIENT_LOG_LINES = [
    'time="2026-01-02T03:04:05+01:00" level=warning msg="example warning" '
    'detail="a \\"quoted\\" value"',
    'time="2026-01-02T03:04:05Z" level=error msg="example error: not found"',
    'time="2026-01-02T03:04:05Z" level=warning msg="example retry" attempt=2 source=example',
]
# Lines that only a pattern from TYCHO_SANDBOX_STDERR_IGNORE removes.
_CONFIGURED_LINES = [
    "example-client: connection reused",
    "example-client: 3 warnings",
]
_CONFIGURED_PATTERNS = r"example-client: connection \w+;;example-client: \d+ warnings"
_INFRASTRUCTURE_LINES = _CLIENT_LOG_LINES + _CONFIGURED_LINES


@pytest.fixture
def configured_patterns(monkeypatch) -> None:
    monkeypatch.setenv(sandbox_module.STDERR_IGNORE_ENV, _CONFIGURED_PATTERNS)


def test_infrastructure_lines_are_separated_from_the_program_stderr(configured_patterns) -> None:
    program = [
        "Traceback (most recent call last):",
        '  File "/workspace/solver.py", line 3, in <module>',
        "MemoryError",
        # Not an infrastructure line: another level, text before or after the pattern, a
        # message that only resembles one, an empty line.
        'time="2026-01-02T03:04:05Z" level=info msg="started"',
        'time="2026-01-02T03:04:05Z" level=fatal msg="stopped"',
        'print: time="2026-01-02T03:04:05Z" level=warning msg="x"',
        'time="2026-01-02T03:04:05Z" level=warning msg="x" and then free text',
        'level=warning msg="example warning"',
        "example warning",
        "my-example-client: connection reused",
        "example-client: connection",
        "note: example-client: 3 warnings",
        "",
    ]
    mixed = [program[0], _INFRASTRUCTURE_LINES[0], *program[1:3], *_INFRASTRUCTURE_LINES[1:],
             *program[3:], _INFRASTRUCTURE_LINES[3]]

    kept, removed = sandbox_module.split_infrastructure_stderr("\n".join(mixed) + "\n")

    assert kept == "\n".join(program) + "\n"
    assert removed == "\n".join(
        [_INFRASTRUCTURE_LINES[0], *_INFRASTRUCTURE_LINES[1:], _INFRASTRUCTURE_LINES[3]]) + "\n"
    assert sandbox_module.split_infrastructure_stderr("") == ("", "")
    # Windows line ends, and a last line without a line end.
    assert sandbox_module.split_infrastructure_stderr(
        "warn\r\n" + _INFRASTRUCTURE_LINES[3] + "\r\n" + _INFRASTRUCTURE_LINES[4]
    ) == ("warn\r\n", _INFRASTRUCTURE_LINES[3] + "\r\n" + _INFRASTRUCTURE_LINES[4])


def _stderr_program(lines: list[str], *, then: str = "") -> str:
    """A program that prints one result, a warning of its own and `lines` to stderr."""
    return (
        "import sys\n"
        "print('first result')\n"
        "print('warning from the program', file=sys.stderr)\n"
        + "".join(f"print({line!r}, file=sys.stderr)\n" for line in lines)
        + then
    )


def test_configured_patterns_are_optional_and_checked(monkeypatch) -> None:
    text = "\n".join([*_CONFIGURED_LINES, _CLIENT_LOG_LINES[0]]) + "\n"

    # Without the setting only the built-in pattern applies.
    monkeypatch.delenv(sandbox_module.STDERR_IGNORE_ENV, raising=False)
    assert sandbox_module.split_infrastructure_stderr(text) == (
        "\n".join(_CONFIGURED_LINES) + "\n", _CLIENT_LOG_LINES[0] + "\n")
    # Patterns may be separated by ;; or by a newline; empty entries are skipped.
    for value in (_CONFIGURED_PATTERNS, _CONFIGURED_PATTERNS.replace(";;", "\n") + "\n;;"):
        monkeypatch.setenv(sandbox_module.STDERR_IGNORE_ENV, value)
        assert sandbox_module.split_infrastructure_stderr(text) == ("", text)
    # A pattern has to match the whole line.
    monkeypatch.setenv(sandbox_module.STDERR_IGNORE_ENV, "example-client")
    assert sandbox_module.split_infrastructure_stderr(_CONFIGURED_LINES[0] + "\n")[1] == ""
    monkeypatch.setenv(sandbox_module.STDERR_IGNORE_ENV, "example-client: (")
    with pytest.raises(SandboxError, match="TYCHO_SANDBOX_STDERR_IGNORE"):
        sandbox_module.split_infrastructure_stderr(text)


def test_stderr_ignore_setting_is_registered() -> None:
    from tycho.config.run_config import BUILTIN_CONFIG_KEYS

    key = next(key for key in BUILTIN_CONFIG_KEYS if key.env == sandbox_module.STDERR_IGNORE_ENV)
    assert (key.section, key.default) == ("runtime", "")


@pytest.mark.parametrize("runtime", ["host", "compat-cli"])
def test_run_returns_the_program_stderr_without_infrastructure_lines(
    tmp_path, monkeypatch, runtime, configured_patterns
) -> None:
    """The lines are kept out of stderr under every runtime, not only after a timeout."""
    monkeypatch.setattr(sandbox_module, "_runtime_usable", lambda *args, **kwargs: True)
    runner = PythonSandbox(runtime=runtime, image="example/sandbox")
    host = PythonSandbox(runtime="host")
    # Run the program directly, also through the container code path of run_script.
    monkeypatch.setattr(
        runner, "command",
        lambda ws, script, *, name, args=(): host.command(ws, script, name=name, args=args),
    )

    result = runner.run_source(tmp_path, _stderr_program(_INFRASTRUCTURE_LINES), timeout=20)

    assert not result.timed_out and result.returncode == 0
    assert result.stdout == "first result\n"
    assert result.stderr == "warning from the program\n"
    assert result.runtime_stderr == "\n".join(_INFRASTRUCTURE_LINES) + "\n"

    only_noise = runner.run_source(
        tmp_path,
        "import sys\n" + "".join(
            f"print({line!r}, file=sys.stderr)\n" for line in _CONFIGURED_LINES),
        timeout=20,
    )
    assert (only_noise.stdout, only_noise.stderr) == ("", "")


def test_timed_out_container_run_returns_stderr_without_the_cleanup_warning(
    tmp_path, monkeypatch
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(sandbox_module, "_runtime_usable", lambda *args, **kwargs: True)
    runner = PythonSandbox(runtime="compat-cli", image="example/sandbox")
    host = PythonSandbox(runtime="host")
    # Run the program directly, but through the container code path of run_script.
    monkeypatch.setattr(
        runner, "command",
        lambda ws, script, *, name, args=(): host.command(ws, script, name=name, args=args),
    )
    removed: list[list[str]] = []

    def fake_run(command, **kwargs):
        removed.append(list(command))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sandbox_module.subprocess, "run", fake_run)
    source = _stderr_program(_CLIENT_LOG_LINES[:2], then="import time\ntime.sleep(30)\n")

    result = runner.run_source(tmp_path, source, timeout=1.5)

    assert result.timed_out
    assert removed and removed[0][:3] == ["compat-cli", "rm", "-f"]
    assert result.stdout == "first result\n"
    assert result.stderr == "warning from the program\n"
    assert result.runtime_stderr == "\n".join(_CLIENT_LOG_LINES[:2]) + "\n"


def test_failed_check_reports_what_the_runtime_logged(monkeypatch) -> None:
    """The lines are kept apart, not discarded: a failing runtime check still shows them."""
    runner = PythonSandbox(runtime="host")
    monkeypatch.setattr(runner, "runtime", "compat-cli")
    monkeypatch.setattr(
        runner, "run_source",
        lambda *args, **kwargs: SandboxResult("", "", 125, runtime_stderr=_CLIENT_LOG_LINES[1] + "\n"),
    )

    with pytest.raises(SandboxError, match="example error: not found"):
        runner.check()


def test_runner_normalizes_host_paths_in_output(tmp_path) -> None:
    runner = PythonSandbox(runtime="host")

    result = runner.run_source(
        tmp_path,
        f"print({str(tmp_path)!r})\nprint({str(Path.home())!r})\n",
        timeout=5,
    )

    assert result.stdout.splitlines() == ["/workspace", "<home>"]


def test_script_must_be_inside_workspace(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('no')\n")
    runner = PythonSandbox(runtime="host")

    with pytest.raises(SandboxError, match="outside workspace"):
        runner.command(workspace, outside, name="probe")


def test_benchmark_check_rejects_host_runtime() -> None:
    runner = PythonSandbox(runtime="host")

    with pytest.raises(SandboxError, match="requires a container runtime"):
        runner.check(require_isolation=True)


def test_container_check_verifies_live_policy(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox_module, "_runtime_usable", lambda *args, **kwargs: True)
    runner = PythonSandbox(runtime="docker", image="example/sandbox")
    payload = {
        "python": True,
        "numpy": "2.4.6",
        "pillow": "Image",
        "outside_readable": False,
        "network": False,
        "workspace_write": True,
        "cwd": "/workspace",
        "home": "/tmp",
        "root_read_only": True,
        "cap_eff": "0000000000000000",
        "no_new_privs": "1",
    }
    monkeypatch.setattr(
        runner,
        "run_source",
        lambda *args, **kwargs: SandboxResult(
            stdout=json.dumps(payload),
            stderr="",
            returncode=0,
        ),
    )

    result = runner.check(require_isolation=True)

    assert result == {"runtime": "docker", "image": "example/sandbox", **payload}


def test_container_check_fails_closed_on_policy_mismatch(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sandbox_module, "_runtime_usable", lambda *args, **kwargs: True)
    runner = PythonSandbox(runtime="docker", image="example/sandbox")
    payload = {
        "outside_readable": True,
        "network": False,
        "workspace_write": True,
        "cwd": "/workspace",
        "home": "/tmp",
        "root_read_only": True,
        "cap_eff": "0000000000000000",
        "no_new_privs": "1",
    }
    monkeypatch.setattr(
        runner,
        "run_source",
        lambda *args, **kwargs: SandboxResult(
            stdout=json.dumps(payload),
            stderr="",
            returncode=0,
        ),
    )

    with pytest.raises(SandboxError, match="unexpected sandbox policy"):
        runner.check(require_isolation=True)
