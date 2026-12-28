"""Hardened fail-closed sandbox: Docker cleanup, shared 16 KB cap, and deadlock-free stdin."""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import IO

from aegis_harness.models import SandboxResult

_MAX_OUTPUT_BYTES = 16 * 1024
_READ_CHUNK_BYTES = 4096
_DOCKER_CACHE_TTL_S = 30.0
_SAFE_ENV_KEYS = ("PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP", "LANG")


class SandboxUnavailableError(RuntimeError):
    """Raised when Docker is unavailable and unsafe subprocess fallback is not enabled."""


def _minimal_env() -> dict[str, str]:
    """Strip host secrets/tokens and retain only OS runtime essentials."""
    return {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Terminate the sandbox process and any child processes it spawned."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=3.0,
                check=False,
            )
        else:
            killpg = getattr(os, "killpg", None)
            getpgid = getattr(os, "getpgid", None)
            sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
            if killpg is not None and getpgid is not None:
                killpg(getpgid(proc.pid), sigkill)
            else:
                proc.kill()
    except (OSError, subprocess.SubprocessError):
        try:
            proc.kill()
        except OSError:
            pass


def _run_bounded(
    cmd: list[str],
    *,
    timeout_seconds: float,
    stdin_bytes: bytes | None = None,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, bool, bool]:
    """Run command with async stdin writer and ONE shared 16 KB output cap across both streams."""
    creationflags = (
        int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) if os.name == "nt" else 0
    )
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        start_new_session=(os.name != "nt"),
        creationflags=creationflags,
    )

    stdout_buf = bytearray()
    stderr_buf = bytearray()
    buf_lock = threading.Lock()
    overflow = threading.Event()

    def _drain(stream: IO[bytes] | None, target: bytearray) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                with buf_lock:
                    used = len(stdout_buf) + len(stderr_buf)
                    remaining = max(0, _MAX_OUTPUT_BYTES - used)
                    if remaining > 0:
                        target.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        overflow.set()
                        _kill_process_tree(proc)
                        break
        finally:
            stream.close()

    def _feed_stdin() -> None:
        if stdin_bytes is None or proc.stdin is None:
            return
        try:
            proc.stdin.write(stdin_bytes)
            proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_buf), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_buf), daemon=True)
    t_out.start()
    t_err.start()
    t_in: threading.Thread | None = None
    if stdin_bytes is not None:
        t_in = threading.Thread(target=_feed_stdin, daemon=True)
        t_in.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_tree(proc)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass

    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    if t_in is not None:
        t_in.join(timeout=1.0)

    truncated = overflow.is_set()
    stdout_txt = stdout_buf.decode("utf-8", errors="replace")
    stderr_txt = stderr_buf.decode("utf-8", errors="replace")
    if truncated:
        marker = "\n[output exceeded 16 KB combined limit; process killed]"
        stderr_txt = (stderr_txt + marker).strip()
    if timed_out:
        stderr_txt = (stderr_txt + "\nExecution timed out.").strip()
    exit_code = -1 if (timed_out or truncated) else int(proc.returncode or 0)
    return exit_code, stdout_txt, stderr_txt, timed_out, truncated


class SandboxExecutor:
    """Executes untrusted Python inside hardened Docker; fails closed without Docker by default."""

    def __init__(self, *, docker_image: str = "python:3.12-slim") -> None:
        self.docker_image = docker_image
        self._docker_available: bool | None = None
        self._docker_checked_at: float = 0.0

    def docker_available(self) -> bool:
        """Probe Docker daemon availability with a short TTL cache."""
        now = time.monotonic()
        if (
            self._docker_available is not None
            and (now - self._docker_checked_at) < _DOCKER_CACHE_TTL_S
        ):
            return self._docker_available
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.OSType}}"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            # Require Linux containers because hardened flags (--read-only, --cap-drop, --user)
            # are Linux-only; Windows container daemons return exit 125.
            self._docker_available = (
                proc.returncode == 0 and proc.stdout.strip().lower() == "linux"
            )
        except (OSError, subprocess.TimeoutExpired):
            self._docker_available = False
        self._docker_checked_at = now
        return self._docker_available

    def run_python(
        self,
        code: str,
        *,
        timeout_seconds: float = 5.0,
        prefer_docker: bool = True,
        allow_unsafe_subprocess: bool = False,
        memory_mb: int = 128,
    ) -> SandboxResult:
        """Run Python in hardened Docker, or fail closed unless allow_unsafe_subprocess=True."""
        if not code.strip():
            raise ValueError("Sandbox code must not be empty.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be a finite positive number.")
        if memory_mb <= 0:
            raise ValueError("memory_mb must be positive.")

        if prefer_docker and self.docker_available():
            return self._run_docker(code, timeout_seconds=timeout_seconds, memory_mb=memory_mb)
        if not allow_unsafe_subprocess:
            raise SandboxUnavailableError(
                "Docker daemon unavailable; refusing unsafe subprocess fallback "
                "(pass allow_unsafe_subprocess=True only for trusted local dev/tests)."
            )
        return self._run_subprocess(code, timeout_seconds=timeout_seconds)

    def _run_docker(
        self, code: str, *, timeout_seconds: float, memory_mb: int
    ) -> SandboxResult:
        t0 = time.perf_counter()
        container_name = f"aegis-sbx-{uuid.uuid4().hex[:12]}"
        cmd = [
            "docker",
            "run",
            "--name",
            container_name,
            "--rm",
            "--user",
            "65534:65534",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--ipc=none",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "--memory",
            f"{memory_mb}m",
            "--memory-swap",
            f"{memory_mb}m",
            "--cpus",
            "0.5",
            "--pids-limit",
            "64",
            "--ulimit",
            "nofile=64:64",
            "-i",
            self.docker_image,
            "python",
            "-I",
            "-",
        ]
        try:
            exit_code, stdout, stderr, timed_out, truncated = _run_bounded(
                cmd,
                timeout_seconds=timeout_seconds,
                stdin_bytes=code.encode("utf-8"),
            )
        finally:
            # Guarantee no orphaned container survives timeout or output overflow.
            try:
                subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    capture_output=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        return SandboxResult(
            backend="docker",
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            truncated=truncated,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def _run_subprocess(self, code: str, *, timeout_seconds: float) -> SandboxResult:
        # shortcut: dev-only subprocess fallback isolates env/cwd/timeout/output only — NOT OS,
        # filesystem, or network access. Never enable for untrusted code.
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(
            prefix="aegis-sbx-", ignore_cleanup_errors=True
        ) as tmp_dir:
            exit_code, stdout, stderr, timed_out, truncated = _run_bounded(
                [sys.executable, "-I", "-c", code],
                timeout_seconds=timeout_seconds,
                cwd=tmp_dir,
                env=_minimal_env(),
            )
        return SandboxResult(
            backend="subprocess",
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            truncated=truncated,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
