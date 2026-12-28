"""Isolated code execution sandbox: hardened Docker mode with restricted subprocess fallback."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

from aegis_harness.models import SandboxResult

_MAX_OUTPUT_BYTES = 16 * 1024
_SAFE_ENV_KEYS = ("PATH", "SYSTEMROOT", "WINDIR", "TMP", "TEMP", "LANG")


def _clip(text: str) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= _MAX_OUTPUT_BYTES:
        return text
    return encoded[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace") + "\n...[truncated]"


def _minimal_env() -> dict[str, str]:
    """Strip all host secrets/tokens and keep only OS runtime basics."""
    return {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}


class SandboxExecutor:
    """Runs untrusted agent Python snippets inside Docker or an isolated temp subprocess."""

    def __init__(self, *, docker_image: str = "python:3.12-slim") -> None:
        self.docker_image = docker_image
        self._docker_available: bool | None = None

    def docker_available(self) -> bool:
        """Probe Docker daemon availability once and cache the result."""
        if self._docker_available is not None:
            return self._docker_available
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            self._docker_available = proc.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            self._docker_available = False
        return self._docker_available

    def run_python(
        self,
        code: str,
        *,
        timeout_seconds: float = 5.0,
        prefer_docker: bool = True,
        memory_mb: int = 128,
    ) -> SandboxResult:
        """Execute Python code in Docker (--network none --read-only) or restricted subprocess."""
        if not code.strip():
            raise ValueError("Sandbox code must not be empty.")
        if timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive.")

        if prefer_docker and self.docker_available():
            return self._run_docker(code, timeout_seconds=timeout_seconds, memory_mb=memory_mb)
        return self._run_subprocess(code, timeout_seconds=timeout_seconds)

    def _run_docker(
        self, code: str, *, timeout_seconds: float, memory_mb: int
    ) -> SandboxResult:
        t0 = time.perf_counter()
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "--memory",
            f"{memory_mb}m",
            "--cpus",
            "0.5",
            "--pids-limit",
            "64",
            "-i",
            self.docker_image,
            "python",
            "-I",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            latency = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(
                backend="docker",
                exit_code=proc.returncode,
                stdout=_clip(proc.stdout),
                stderr=_clip(proc.stderr),
                timed_out=False,
                latency_ms=round(latency, 2),
            )
        except subprocess.TimeoutExpired as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(
                backend="docker",
                exit_code=-1,
                stdout=_clip(str(exc.stdout or "")),
                stderr="Execution timed out.",
                timed_out=True,
                latency_ms=round(latency, 2),
            )

    def _run_subprocess(self, code: str, *, timeout_seconds: float) -> SandboxResult:
        # shortcut: subprocess fallback isolates env/cwd/timeout only; enable Docker for
        # kernel/network isolation.
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="aegis-sbx-") as tmp_dir:
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", code],
                    cwd=tmp_dir,
                    env=_minimal_env(),
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                latency = (time.perf_counter() - t0) * 1000.0
                return SandboxResult(
                    backend="subprocess",
                    exit_code=proc.returncode,
                    stdout=_clip(proc.stdout),
                    stderr=_clip(proc.stderr),
                    timed_out=False,
                    latency_ms=round(latency, 2),
                )
            except subprocess.TimeoutExpired as exc:
                latency = (time.perf_counter() - t0) * 1000.0
                out = exc.stdout.decode("utf-8", errors="replace") if isinstance(
                    exc.stdout, bytes
                ) else str(exc.stdout or "")
                return SandboxResult(
                    backend="subprocess",
                    exit_code=-1,
                    stdout=_clip(out),
                    stderr="Execution timed out.",
                    timed_out=True,
                    latency_ms=round(latency, 2),
                )
