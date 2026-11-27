"""Container-backed execution for Python authored inside a Tycho workspace.

``TYCHO_SANDBOX_RUNTIME`` selects the runtime: ``auto`` (Docker, then Bubblewrap), ``docker``,
``bubblewrap``, ``host`` (no isolation; trusted local development only), or the name of another
Docker-compatible command-line client on ``PATH`` such as ``podman`` or ``finch``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid


DEFAULT_IMAGE = "tycho-python-sandbox:0.2"
# Runtimes tried by `auto`, in this order. Any other value of TYCHO_SANDBOX_RUNTIME is taken as
# the name of a Docker-compatible command-line client.
RUNTIMES = ("docker", "bubblewrap")
_NON_CLI_RUNTIMES = ("bubblewrap", "host")
_CLI_NAME = re.compile(r"[a-z0-9][a-z0-9._-]*")
MAX_STDOUT_CHARS = 16 * 1024 * 1024
MAX_STDERR_CHARS = 1024 * 1024
# Memory available to one sandboxed process under the container runtimes (their `--memory`
# option). The host and bubblewrap runtimes set no limit.
CONTAINER_MEMORY_LIMIT = "1g"

# Lines that the execution infrastructure, not the workspace program, writes to the stderr of a
# sandboxed call. A container client logs its own warnings and errors there: after a timeout,
# for example, the harness removes the container itself and the client's `run --rm` then reports
# that it could not remove it. Such a line says nothing about the program; it is kept out of
# `SandboxResult.stderr` under every runtime. A pattern has to match one whole line, so a line
# the program wrote is never altered or dropped in part.
_INFRASTRUCTURE_STDERR_LINES = (
    # structured log line of a container client:
    #   time="…" level=warning|error msg="…" [key=value …]
    re.compile(
        r'time="[^"\n]*" level=(?:warning|error) msg="(?:[^"\\\n]|\\.)*"'
        r'(?: [A-Za-z_][\w.-]*=(?:"(?:[^"\\\n]|\\.)*"|[^\s"]*))*'
    ),
)
# Further patterns of the same kind: regular expressions, separated by a newline or `;;`, each
# matched against a whole stderr line. Empty by default.
STDERR_IGNORE_ENV = "TYCHO_SANDBOX_STDERR_IGNORE"


def container_memory_limit_text() -> str:
    """CONTAINER_MEMORY_LIMIT as written in model-facing text, e.g. "1 GB"."""
    value = CONTAINER_MEMORY_LIMIT.strip()
    unit = {"k": "KB", "m": "MB", "g": "GB"}.get(value[-1:].lower())
    return f"{value[:-1]} {unit}" if unit else f"{value} bytes"


@lru_cache(maxsize=8)
def _configured_stderr_patterns(value: str) -> tuple[re.Pattern, ...]:
    """The patterns named in a TYCHO_SANDBOX_STDERR_IGNORE value."""
    patterns = []
    for text in re.split(r"\n|;;", value):
        text = text.strip()
        if not text:
            continue
        try:
            patterns.append(re.compile(text))
        except re.error as exc:
            raise SandboxError(
                f"{STDERR_IGNORE_ENV}: invalid regular expression {text!r}: {exc}"
            ) from exc
    return tuple(patterns)


def split_infrastructure_stderr(stderr: str) -> tuple[str, str]:
    """Separate what the program wrote to stderr from what the infrastructure wrote.

    Returns ``(program, infrastructure)``. Both keep their lines whole and in order; a line
    belongs to the infrastructure only if one of ``_INFRASTRUCTURE_STDERR_LINES`` or of the
    patterns in ``TYCHO_SANDBOX_STDERR_IGNORE`` matches all of it.
    """
    patterns = (
        *_INFRASTRUCTURE_STDERR_LINES,
        *_configured_stderr_patterns(os.environ.get(STDERR_IGNORE_ENV, "")),
    )
    program: list[str] = []
    infrastructure: list[str] = []
    for line in stderr.splitlines(keepends=True):
        text = line.rstrip("\r\n")
        if any(pattern.fullmatch(text) for pattern in patterns):
            infrastructure.append(line)
        else:
            program.append(line)
    return "".join(program), "".join(infrastructure)


class SandboxError(RuntimeError):
    """The configured workspace execution runtime is unavailable or invalid."""


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of one sandboxed call.

    ``stderr`` is what the program wrote. ``runtime_stderr`` holds the lines the execution
    infrastructure wrote to the same stream (see ``split_infrastructure_stderr``); it is for
    diagnosing the runtime and is not part of a tool result.
    """

    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False
    runtime_stderr: str = ""


@lru_cache(maxsize=8)
def _runtime_usable(name: str, *, timeout: float = 8.0) -> bool:
    if name == "bubblewrap":
        executable = shutil.which("bwrap")
        if executable is None:
            return False
        try:
            result = subprocess.run(
                [
                    executable,
                    "--unshare-user",
                    "--unshare-net",
                    "--unshare-pid",
                    "--die-with-parent",
                    "--ro-bind",
                    "/",
                    "/",
                    "--",
                    "true",
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0
    executable = shutil.which(name)
    if executable is None:
        return False
    try:
        result = subprocess.run(
            [executable, "info"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def resolve_runtime(requested: str | None = None) -> str:
    value = (requested or os.environ.get("TYCHO_SANDBOX_RUNTIME", "auto")).strip().lower()
    if value == "host":
        return value
    if value != "auto":
        if not _CLI_NAME.fullmatch(value):
            raise SandboxError(
                f"unknown TYCHO_SANDBOX_RUNTIME={value!r}; expected auto, docker, bubblewrap, "
                "host, or the name of a Docker-compatible command-line client"
            )
        if not _runtime_usable(value):
            raise SandboxError(
                f"TYCHO_SANDBOX_RUNTIME={value!r}, but `{value} info` did not succeed"
            )
        return value
    for candidate in RUNTIMES:
        if _runtime_usable(candidate):
            return candidate
    raise SandboxError(
        "no usable sandbox runtime found; install Docker (or a compatible command-line client "
        "and name it in TYCHO_SANDBOX_RUNTIME) or Bubblewrap, or explicitly set "
        "TYCHO_SANDBOX_RUNTIME=host for trusted local development"
    )


class PythonSandbox:
    """Execute a fresh Python process with only one workspace mounted from the host."""

    def __init__(self, runtime: str | None = None, image: str | None = None):
        self.runtime = resolve_runtime(runtime)
        self.image = image or os.environ.get("TYCHO_SANDBOX_IMAGE", DEFAULT_IMAGE)

    @staticmethod
    def _workspace(path: str | Path) -> Path:
        workspace = Path(path).resolve(strict=True)
        if not workspace.is_dir():
            raise SandboxError(f"workspace is not a directory: {workspace}")
        return workspace

    @staticmethod
    def _script(workspace: Path, path: str | Path) -> Path:
        script = Path(path).resolve(strict=True)
        try:
            script.relative_to(workspace)
        except ValueError as exc:
            raise SandboxError(f"script is outside workspace: {script}") from exc
        if not script.is_file():
            raise SandboxError(f"script is not a file: {script}")
        return script

    @staticmethod
    def _portable_output(value: str, workspace: Path) -> str:
        text = value or ""
        replacements = (
            (str(workspace), "/workspace"),
            (str(Path.home()), "<home>"),
        )
        for source, target in replacements:
            if source:
                text = text.replace(source, target)
        return text

    def command(
        self,
        workspace: str | Path,
        script: str | Path,
        *,
        name: str,
        args: tuple[str, ...] = (),
    ) -> list[str]:
        ws = self._workspace(workspace)
        script_path = self._script(ws, script)
        # -u: stdout/stderr are unbuffered in every runtime, so what a program printed before a
        # timeout or a kill has reached the pipe and is returned as partial output.
        if self.runtime == "host":
            return [sys.executable, "-B", "-u", str(script_path), *args]
        if self.runtime == "bubblewrap":
            relative_script = script_path.relative_to(ws).as_posix()
            runtime_prefix = Path(sys.prefix).resolve()
            interpreter = sys.executable
            runtime_mount: list[str] = []
            if not runtime_prefix.is_relative_to("/usr"):
                runtime_mount = ["--ro-bind", str(runtime_prefix), "/runtime"]
                interpreter = f"/runtime/bin/{Path(sys.executable).name}"
            return [
                "bwrap",
                "--unshare-user",
                "--unshare-net",
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--die-with-parent",
                "--new-session",
                "--clearenv",
                "--cap-drop",
                "ALL",
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/usr/local",
                "/usr/local",
                "--ro-bind",
                "/lib",
                "/lib",
                "--ro-bind-try",
                "/lib64",
                "/lib64",
                "--ro-bind",
                "/etc",
                "/etc",
                "--dir",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                *runtime_mount,
                "--dir",
                "/workspace",
                "--bind",
                str(ws),
                "/workspace",
                "--remount-ro",
                "/",
                "--chdir",
                "/workspace",
                "--setenv",
                "PATH",
                "/runtime/bin:/usr/local/bin:/usr/bin:/bin",
                "--setenv",
                "HOME",
                "/tmp",
                "--setenv",
                "PYTHONDONTWRITEBYTECODE",
                "1",
                "--setenv",
                "PYTHONNOUSERSITE",
                "1",
                "--setenv",
                "OMP_NUM_THREADS",
                "1",
                "--setenv",
                "OPENBLAS_NUM_THREADS",
                "1",
                "--setenv",
                "MKL_NUM_THREADS",
                "1",
                "--",
                interpreter,
                "-B",
                "-u",
                f"/workspace/{relative_script}",
                *args,
            ]
        relative_script = script_path.relative_to(ws).as_posix()
        mount = f"type=bind,src={ws},dst=/workspace"
        command = [
            self.runtime,
            "run",
            "--rm",
            "--name",
            name,
            "--init",
            "--network",
            "none",
            "--log-driver",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "64",
            "--memory",
            CONTAINER_MEMORY_LIMIT,
            "--cpus",
            "1",
            "--ulimit",
            "nofile=256:256",
            "--ulimit",
            "fsize=16777216:16777216",
            "--mount",
            mount,
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=128m",
            "--workdir",
            "/workspace",
            "--env",
            "HOME=/tmp",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "PYTHONNOUSERSITE=1",
            "--env",
            "OMP_NUM_THREADS=1",
            "--env",
            "OPENBLAS_NUM_THREADS=1",
            "--env",
            "MKL_NUM_THREADS=1",
        ]
        if hasattr(os, "getuid") and hasattr(os, "getgid"):
            command.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        command.extend(
            [
                self.image,
                "python",
                "-B",
                "-u",
                f"/workspace/{relative_script}",
                *args,
            ]
        )
        return command

    def run_script(
        self,
        workspace: str | Path,
        script: str | Path,
        *,
        timeout: int | float,
        args: tuple[str, ...] = (),
    ) -> SandboxResult:
        ws = self._workspace(workspace)
        container_name = f"tycho-python-{uuid.uuid4().hex[:16]}"
        command = self.command(ws, script, name=container_name, args=args)
        process = subprocess.Popen(
            command,
            cwd=ws,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        captured: dict[str, list[str]] = {"stdout": [], "stderr": []}

        def drain(name: str, stream, limit: int) -> None:
            retained = 0
            truncated = False
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                remaining = max(0, limit - retained)
                if remaining:
                    captured[name].append(chunk[:remaining])
                    retained += min(len(chunk), remaining)
                if len(chunk) > remaining:
                    truncated = True
            if truncated:
                captured[name].append("\n[output truncated by sandbox]\n")

        readers = [
            threading.Thread(
                target=drain,
                args=("stdout", process.stdout, MAX_STDOUT_CHARS),
                daemon=True,
            ),
            threading.Thread(
                target=drain,
                args=("stderr", process.stderr, MAX_STDERR_CHARS),
                daemon=True,
            ),
        ]
        for reader in readers:
            reader.start()
        timed_out = False
        cleanup_error: BaseException | None = None
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if self.runtime not in _NON_CLI_RUNTIMES:
                try:
                    cleanup = subprocess.run(
                        [self.runtime, "rm", "-f", container_name],
                        capture_output=True,
                        text=True,
                        timeout=8,
                        check=False,
                    )
                    if cleanup.returncode:
                        cleanup_error = SandboxError(
                            f"{self.runtime} could not stop timed-out workspace container"
                        )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    cleanup_error = exc
            if process.poll() is None:
                process.kill()
            process.wait()
        for reader in readers:
            reader.join(timeout=5)
        if cleanup_error is not None:
            raise SandboxError(
                f"{self.runtime} could not stop timed-out workspace container"
            ) from cleanup_error
        stderr, runtime_stderr = split_infrastructure_stderr("".join(captured["stderr"]))
        return SandboxResult(
            self._portable_output("".join(captured["stdout"]), ws),
            self._portable_output(stderr, ws),
            -1 if timed_out else (process.returncode or 0),
            timed_out=timed_out,
            runtime_stderr=self._portable_output(runtime_stderr, ws),
        )

    def run_source(
        self,
        workspace: str | Path,
        source: str,
        *,
        timeout: int | float,
        args: tuple[str, ...] = (),
    ) -> SandboxResult:
        ws = self._workspace(workspace)
        with tempfile.NamedTemporaryFile(
            "w",
            suffix=".py",
            prefix=".tycho-run-",
            dir=ws,
            delete=False,
        ) as handle:
            handle.write(source)
            script = Path(handle.name)
        try:
            return self.run_script(ws, script, timeout=timeout, args=args)
        finally:
            script.unlink(missing_ok=True)

    def check(self, *, require_isolation: bool = False) -> dict:
        """Verify the runtime before agents can execute workspace-authored Python."""
        if require_isolation and self.runtime == "host":
            raise SandboxError(
                "benchmark execution requires a container runtime; "
                "TYCHO_SANDBOX_RUNTIME=host is only for trusted local development"
            )
        with tempfile.TemporaryDirectory(prefix="tycho-sandbox-check-") as root:
            base = Path(root)
            workspace = base / "workspace"
            workspace.mkdir()
            outside = base / "outside.txt"
            outside.write_text(uuid.uuid4().hex)
            if self.runtime == "host":
                source = (
                    "import json, numpy\nfrom PIL import Image\n"
                    "print(json.dumps({'python': True, 'numpy': numpy.__version__, "
                    "'pillow': Image.__name__}))\n"
                )
            else:
                source = (
                    "import ctypes, json, os, socket, numpy\n"
                    "from PIL import Image\n"
                    f"_outside = {str(outside)!r}\n"
                    "try:\n"
                    "    open(_outside).read(); outside_readable = True\n"
                    "except OSError:\n"
                    "    outside_readable = False\n"
                    "try:\n"
                    "    socket.create_connection(('1.1.1.1', 53), timeout=1).close()\n"
                    "    network = True\n"
                    "except OSError:\n"
                    "    network = False\n"
                    "open('workspace-write.txt', 'w').write('ok')\n"
                    "class _CapHeader(ctypes.Structure):\n"
                    "    _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]\n"
                    "class _CapData(ctypes.Structure):\n"
                    "    _fields_ = [('effective', ctypes.c_uint32), "
                    "('permitted', ctypes.c_uint32), ('inheritable', ctypes.c_uint32)]\n"
                    "_libc = ctypes.CDLL(None, use_errno=True)\n"
                    "_header = _CapHeader(0x20080522, 0)\n"
                    "_data = (_CapData * 2)()\n"
                    "if _libc.capget(ctypes.byref(_header), ctypes.byref(_data)) != 0:\n"
                    "    raise OSError(ctypes.get_errno(), 'capget failed')\n"
                    "cap_eff = f'{((_data[1].effective << 32) | _data[0].effective):016x}'\n"
                    "_no_new_privs = _libc.prctl(39, 0, 0, 0, 0)\n"
                    "if _no_new_privs < 0:\n"
                    "    raise OSError(ctypes.get_errno(), 'prctl failed')\n"
                    "no_new_privs = str(_no_new_privs)\n"
                    "payload = {\n"
                    "    'python': True,\n"
                    "    'numpy': numpy.__version__,\n"
                    "    'pillow': Image.__name__,\n"
                    "    'outside_readable': outside_readable,\n"
                    "    'network': network,\n"
                    "    'workspace_write': os.path.exists('workspace-write.txt'),\n"
                    "    'cwd': os.getcwd(),\n"
                    "    'home': os.environ.get('HOME'),\n"
                    "    'root_read_only': bool(os.statvfs('/').f_flag & os.ST_RDONLY),\n"
                    "    'cap_eff': cap_eff,\n"
                    "    'no_new_privs': no_new_privs,\n"
                    "}\n"
                    "print(json.dumps(payload))\n"
                )
            result = self.run_source(workspace, source, timeout=20)
        if result.timed_out:
            raise SandboxError(f"{self.runtime} sandbox check timed out")
        if result.returncode != 0:
            detail = (result.stderr or result.runtime_stderr or result.stdout).strip()
            raise SandboxError(
                f"{self.runtime} sandbox check failed"
                + (f": {detail}" if detail else "")
            )
        try:
            payload = json.loads(result.stdout.strip())
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SandboxError(
                f"{self.runtime} sandbox check returned invalid output"
            ) from exc
        if self.runtime != "host":
            expected = {
                "outside_readable": False,
                "network": False,
                "workspace_write": True,
                "cwd": "/workspace",
                "home": "/tmp",
                "root_read_only": True,
                "cap_eff": "0000000000000000",
                "no_new_privs": "1",
            }
            observed = {key: payload.get(key) for key in expected}
            if observed != expected:
                raise SandboxError(f"unexpected sandbox policy result: {observed}")
        return {"runtime": self.runtime, "image": self.image, **payload}


def _containerfile() -> Path:
    return Path(__file__).resolve().parent / "container" / "Containerfile"


def _build(runtime: str, image: str) -> None:
    containerfile = _containerfile()
    if not containerfile.is_file():
        raise SandboxError(f"container definition is missing: {containerfile}")
    subprocess.run(
        [
            runtime,
            "build",
            "--tag",
            image,
            "--file",
            str(containerfile),
            str(containerfile.parent),
        ],
        check=True,
    )


def _doctor(runtime: str | None, image: str | None) -> dict:
    sandbox = PythonSandbox(runtime=runtime, image=image)
    return sandbox.check(require_isolation=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime",
        default=None,
        help="auto | docker | bubblewrap | host | name of another Docker-compatible command-line "
             "client such as podman or finch",
    )
    parser.add_argument("--image", default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("doctor")
    subparsers.add_parser("build")
    args = parser.parse_args()
    runtime = resolve_runtime(args.runtime)
    image = args.image or os.environ.get("TYCHO_SANDBOX_IMAGE", DEFAULT_IMAGE)
    if args.command == "build":
        if runtime == "host":
            raise SystemExit("the host runtime does not build container images")
        _build(runtime, image)
        print(f"built {image} with {runtime}")
        return
    try:
        payload = _doctor(runtime, image)
    except SandboxError as exc:
        raise SystemExit(f"sandbox check failed: {exc}") from exc
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
