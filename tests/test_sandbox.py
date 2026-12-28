from __future__ import annotations

import os

import pytest

from aegis_harness.sandbox import SandboxExecutor, SandboxUnavailableError


def test_sandbox_executes_isolates_env_and_times_out() -> None:
    sbx = SandboxExecutor()
    os.environ["AEGIS_TEST_SECRET"] = "top-secret-value"
    try:
        res = sbx.run_python(
            "import os; print(os.getenv('AEGIS_TEST_SECRET', 'STRIPPED'))",
            prefer_docker=False,
            allow_unsafe_subprocess=True,
        )
        assert res.backend == "subprocess"
        assert res.exit_code == 0
        assert res.timed_out is False
        assert res.truncated is False
        assert "STRIPPED" in res.stdout
        assert "top-secret-value" not in res.stdout
    finally:
        os.environ.pop("AEGIS_TEST_SECRET", None)

    timeout_res = sbx.run_python(
        "import time\ntime.sleep(5)",
        timeout_seconds=0.4,
        prefer_docker=False,
        allow_unsafe_subprocess=True,
    )
    assert timeout_res.timed_out is True
    assert timeout_res.exit_code == -1

    with pytest.raises(ValueError):
        sbx.run_python("   ", prefer_docker=False, allow_unsafe_subprocess=True)


def test_sandbox_fails_closed_without_docker() -> None:
    sbx = SandboxExecutor()
    with pytest.raises(SandboxUnavailableError):
        sbx.run_python("print('should not run')", prefer_docker=False)


def test_sandbox_streaming_output_cap_kills_process() -> None:
    sbx = SandboxExecutor()
    res = sbx.run_python(
        "print('A' * (2 * 1024 * 1024), flush=True)",
        timeout_seconds=5.0,
        prefer_docker=False,
        allow_unsafe_subprocess=True,
    )
    assert res.truncated is True
    assert res.exit_code == -1
    assert len(res.stdout.encode("utf-8")) <= 16 * 1024


def test_sandbox_docker_network_none_and_readonly() -> None:
    sbx = SandboxExecutor()
    if not sbx.docker_available():
        pytest.skip("Docker daemon unavailable")

    code = (
        "import os, socket\n"
        "uid = os.getuid()\n"
        "try:\n"
        "    open('/ro_probe.txt', 'w').write('x')\n"
        "    ro_ok = False\n"
        "except OSError:\n"
        "    ro_ok = True\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 443), timeout=1)\n"
        "    net_blocked = False\n"
        "except OSError:\n"
        "    net_blocked = True\n"
        "print(f'uid={uid} ro_ok={ro_ok} net_blocked={net_blocked}')\n"
    )
    res = sbx.run_python(code, timeout_seconds=15.0, prefer_docker=True)
    assert res.backend == "docker"
    assert res.exit_code == 0
    assert res.timed_out is False
    assert "uid=65534 ro_ok=True net_blocked=True" in res.stdout
