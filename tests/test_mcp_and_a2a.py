from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

from aegis_harness.a2a import A2AClient
from aegis_harness.mcp_bridge import MCPBridge
from aegis_harness.models import A2ATaskRequest
from aegis_harness.ui import create_app


@pytest.mark.anyio
async def test_mcp_allowlist_and_live_stdio_roundtrip(tmp_path: Path) -> None:
    bridge = MCPBridge(allowlist={"echo_note"}, allowed_commands={sys.executable})
    with pytest.raises(PermissionError):
        bridge.call_local("context_search", {"query": "blocked"})

    server_script = tmp_path / "echo_mcp.py"
    server_script.write_text(
        "from mcp.server.mcpserver import MCPServer\n"
        "mcp = MCPServer('echo-test', log_level='WARNING')\n"
        "@mcp.tool()\n"
        "def echo_note(text: str) -> str:\n"
        "    return f'echo:{text}'\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )
    out = await bridge.call_stdio_tool(
        sys.executable, [str(server_script)], "echo_note", {"text": "hello-mcp"}
    )
    assert "echo:hello-mcp" in out


@pytest.mark.anyio
async def test_a2a_discovery_submit_get_and_unknown_skill() -> None:
    app = create_app(db_path=":memory:")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://aegis.local") as http:
        client = A2AClient("http://aegis.local", client=http)
        card = await client.get_card()
        assert card.name == "aegis-specialist"
        assert {s.id for s in card.skills} == {"summarize_evidence", "code_audit", "verify_math"}

        task = await client.submit_task(
            A2ATaskRequest(skill="code_audit", prompt="eval(user_input)")
        )
        assert task.state == "completed"
        assert "dynamic-eval" in task.artifact

        fetched = await client.get_task(task.task_id)
        assert fetched.task_id == task.task_id

        bad = await client.submit_task(A2ATaskRequest(skill="nonexistent", prompt="x"))
        assert bad.state == "failed"
        assert bad.error is not None
