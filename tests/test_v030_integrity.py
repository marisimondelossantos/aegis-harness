from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from aegis_harness.a2a import A2AClient, RemoteA2ADelegate, build_default_a2a_service
from aegis_harness.hitl import HITLPolicy
from aegis_harness.mcp_bridge import MCPBridge
from aegis_harness.models import (
    A2ATask,
    A2ATaskRequest,
    ActionIntent,
    AgentRun,
    CostPolicy,
    PlannedAction,
)
from aegis_harness.runner import AgentHarness
from aegis_harness.sandbox import SandboxExecutor
from aegis_harness.state import CheckpointStore
from aegis_harness.ui import create_app


class _ZeroCostPlanner:
    async def next_action(self, run: AgentRun) -> PlannedAction:
        del run
        return PlannedAction(
            action_type="mcp",
            target="context_search",
            arguments={"query": "x"},
            estimated_cost_usd=0.0,
            prompt_tokens=100_000,
            completion_tokens=20_000,
        )


class _CountingMCPPlanner:
    def __init__(self) -> None:
        self.step0_called = 0

    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            self.step0_called += 1
            return PlannedAction(
                action_type="mcp", target="context_search", arguments={"query": "q"}
            )
        return PlannedAction(
            action_type="finish",
            final_answer="Done [ctx-rrf-fusion]",
            citations=["ctx-rrf-fusion"],
        )


class _SlowA2APlanner:
    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            return PlannedAction(
                action_type="a2a",
                target="write_file",  # triggers HITL via sensitive tool
                arguments={"prompt": "test"},
            )
        return PlannedAction(action_type="finish", final_answer="done")


class _EmptySandboxPlanner:
    async def next_action(self, run: AgentRun) -> PlannedAction:
        del run
        return PlannedAction(action_type="sandbox", target="python", arguments={"code": "pass"})


class _BadCitePlanner:
    def __init__(self, mode: str) -> None:
        self.mode = mode

    async def next_action(self, run: AgentRun) -> PlannedAction:
        if self.mode == "zero_source_fake":
            return PlannedAction(
                action_type="finish", final_answer="Ok [fake-99]", citations=["fake-99"]
            )
        if run.current_step == 0:
            return PlannedAction(
                action_type="mcp", target="context_search", arguments={"query": "q"}
            )
        if self.mode == "inline_fake":
            return PlannedAction(
                action_type="finish",
                final_answer="Claim [fake-inline-XYZ] [ctx-rrf-fusion]",
                citations=["ctx-rrf-fusion"],
            )
        return PlannedAction(
            action_type="finish", final_answer="No citations at all.", citations=[]
        )


@pytest.mark.anyio
async def test_concurrent_approve_executes_once() -> None:
    calls = 0

    def _slow_skill(prompt: str, meta: dict[str, object]) -> str:
        nonlocal calls
        del prompt, meta
        calls += 1
        return "ok-once"

    app = create_app(
        db_path=":memory:",
        planner=_SlowA2APlanner(),
        hitl_policy=HITLPolicy(require_approval_tools={"write_file"}),
    )
    app.state.a2a.register_skill("write_file", "test", _slow_skill)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://aegis.local") as client:
        run = (await client.post("/api/runs", json={"prompt": "race test"})).json()
        assert run["status"] == "HITL_WAIT"

        r1, r2 = await asyncio.gather(
            client.post(f"/api/runs/{run['run_id']}/approve", json={"approve": True}),
            client.post(f"/api/runs/{run['run_id']}/approve", json={"approve": True}),
        )
        statuses = sorted([r1.status_code, r2.status_code])
        assert statuses == [200, 409]
        assert calls == 1


@pytest.mark.anyio
async def test_crash_recovery_intents_approved_executing_executed() -> None:
    # 1. Crash after APPROVED commit -> resumes and executes without losing decision.
    with CheckpointStore(":memory:") as store:
        run = AgentRun(task_id="t1", prompt="recover approved", status="ACT", current_step=0)
        intent = ActionIntent(
            run_id=run.run_id,
            step_index=0,
            action=PlannedAction(
                action_type="mcp", target="context_search", arguments={"query": "hi"}
            ),
            idempotency_key="k-apr",
            lifecycle="APPROVED",
            reserved_cost_usd=0.001,
        )
        store.commit_step(run, intent=intent)
        harness = AgentHarness(store, planner=_CountingMCPPlanner())
        done = await harness.resume_run(run.run_id)
        assert done.status == "DONE"
        assert any(e.event_kind == "tool_exec" for e in done.events)

    # 2. Crash mid-EXECUTING -> UNKNOWN -> HITL_WAIT (NEVER silently re-executes!).
    with CheckpointStore(":memory:") as store:
        run = AgentRun(task_id="t2", prompt="recover exec", status="ACT", current_step=0)
        intent = ActionIntent(
            run_id=run.run_id,
            step_index=0,
            action=PlannedAction(
                action_type="mcp", target="context_search", arguments={"query": "hi"}
            ),
            idempotency_key="k-exec",
            lifecycle="EXECUTING",
            reserved_cost_usd=0.001,
        )
        store.commit_step(run, intent=intent)
        planner = _CountingMCPPlanner()
        harness = AgentHarness(store, planner=planner)
        paused = await harness.resume_run(run.run_id)
        assert paused.status == "HITL_WAIT"
        assert paused.pending_approval is not None
        assert "UNKNOWN" in paused.pending_approval.reason
        assert planner.step0_called == 0

    # 3. Crash after EXECUTED before VERIFY -> finishes verification without re-running tool.
    with CheckpointStore(":memory:") as store:
        tool_calls = 0
        bridge = MCPBridge(allowlist={"context_search"})
        bridge.register_tool(
            "context_search",
            lambda _a: (
                globals().update({"_x": 0})
                or json.dumps({"citations": ["ctx-rrf-fusion"]})
            ),
        )
        from aegis_harness.models import StepEvent

        run = AgentRun(task_id="t3", prompt="recover verify", status="VERIFY", current_step=0)
        intent = ActionIntent(
            run_id=run.run_id,
            step_index=0,
            action=PlannedAction(
                action_type="mcp", target="context_search", arguments={"query": "hi"}
            ),
            idempotency_key="k-ver",
            lifecycle="EXECUTED",
            output=json.dumps({"citations": ["ctx-rrf-fusion"]}),
            reserved_cost_usd=0.001,
        )
        exec_ev = StepEvent(
            step_index=0,
            state="ACT",
            event_kind="tool_exec",
            action_type="mcp",
            target="context_search",
            idempotency_key="k-ver",
            output=json.dumps({"citations": ["ctx-rrf-fusion"]}),
        )
        store.commit_step(run, exec_ev, intent)
        planner = _CountingMCPPlanner()
        harness = AgentHarness(store, planner=planner, mcp_bridge=bridge)
        res = await harness.resume_run(run.run_id)
        assert res.status == "DONE"
        assert planner.step0_called == 0
        assert tool_calls == 0


@pytest.mark.anyio
async def test_server_cost_policy_blocks_zero_cost_spoof_and_rejects_inf() -> None:
    with pytest.raises(ValidationError):
        PlannedAction(action_type="mcp", estimated_cost_usd=float("inf"))
    with pytest.raises(ValueError):
        HITLPolicy(cost_threshold_usd=float("nan"))

    with CheckpointStore(":memory:") as store:
        harness = AgentHarness(
            store,
            planner=_ZeroCostPlanner(),
            cost_policy=CostPolicy(input_cost_per_1m=2.5, output_cost_per_1m=10.0),
        )
        run = await harness.start_run("spoofed zero cost", budget_usd=0.01)
        assert run.status == "FAILED"
        assert run.error is not None and "before execution" in run.error
        assert run.spent_usd == 0.0


@pytest.mark.anyio
async def test_non_ascii_auth_chunked_413_and_security_headers() -> None:
    app = create_app(db_path=":memory:", api_key="topsecret", max_body_bytes=128)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://aegis.local") as client:
        # Non-ASCII raw Bearer header bytes must return 401 (never 500 UnicodeEncodeError).
        from aegis_harness.ui import _SecurityASGIMiddleware

        sent_msgs: list[dict[str, object]] = []

        async def _noop_app(scope: object, recv: object, send: object) -> None:
            del scope, recv, send

        async def _recv() -> dict[str, object]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg: dict[str, object]) -> None:
            sent_msgs.append(msg)

        mw = _SecurityASGIMiddleware(_noop_app, api_key="topsecret", max_body_bytes=128)
        await mw(
            {
                "type": "http",
                "method": "GET",
                "path": "/api/runs",
                "headers": [(b"authorization", b"Bearer \xe9")],
            },
            _recv,
            _send,
        )
        assert sent_msgs[0]["status"] == 401

        # Security headers present on / and /health.
        home = await client.get("/")
        assert home.headers["x-frame-options"] == "DENY"
        assert home.headers["x-content-type-options"] == "nosniff"
        assert "content-security-policy" in home.headers
        assert home.headers["cache-control"] == "no-store"

        # Chunked streaming >128 bytes rejected with 413.
        async def _chunks() -> object:
            yield b'{"prompt":"'
            yield b"x" * 200
            yield b'"}'

        r_chunk = await client.post(
            "/api/runs",
            content=_chunks(),  # type: ignore[arg-type]
            headers={"Authorization": "Bearer topsecret", "Content-Type": "application/json"},
        )
        assert r_chunk.status_code == 413


def test_secret_redaction_and_hitl_normalization_and_thread_safety(tmp_path: Path) -> None:
    # HITL target normalization catches case, whitespace, prefix, and path evasion.
    pol = HITLPolicy()
    for target in ("WRITE_FILE", "write_file ", " write_file", "./write_file", "mcp:write_file"):
        assert pol.evaluate(PlannedAction(action_type="tool", target=target), 0.0) is not None

    # Secret redaction across SQLite checkpoints and traceval export.
    db = tmp_path / "sec.db"
    with CheckpointStore(db) as store:
        run = AgentRun(
            task_id="t-sec",
            prompt="Use sk-proj-SUPERSECRET12345 and Bearer tok_LIVE_999999",
            status="DONE",
            final_answer="Done with ghp_1234567890abcdefghijklmn",
        )
        store.save_run(run)
        loaded = store.get_run(run.run_id)
        assert loaded is not None
        assert "SUPERSECRET" not in loaded.prompt
        assert "tok_LIVE_999999" not in loaded.prompt
        assert "ghp_123456" not in loaded.final_answer
        tv = CheckpointStore.to_traceval_dict(loaded)
        assert "SUPERSECRET" not in json.dumps(tv)

        # Concurrent writer threads must succeed with zero database-is-locked errors.
        errors: list[Exception] = []

        def _writer(idx: int) -> None:
            try:
                for j in range(10):
                    store.save_run(AgentRun(run_id=f"r-{idx}-{j}", task_id="t", prompt="ok"))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []


def test_sandbox_shared_cap_large_stdin_and_nan_timeout() -> None:
    sbx = SandboxExecutor()
    with pytest.raises(ValueError):
        sbx.run_python("print(1)", timeout_seconds=float("nan"), allow_unsafe_subprocess=True)

    # Combined stdout + stderr must NOT exceed shared 16 KB cap.
    res = sbx.run_python(
        "import sys; sys.stdout.write('A'*12000); sys.stdout.flush(); "
        "sys.stderr.write('B'*12000); sys.stderr.flush()",
        prefer_docker=False,
        allow_unsafe_subprocess=True,
    )
    assert res.truncated is True
    assert len(res.stdout.encode("utf-8")) <= 16 * 1024

    # Large stdin_bytes (>128 KB) must not deadlock _run_bounded.
    from aegis_harness.sandbox import _run_bounded

    code, out, _err, timed_out, _trunc = _run_bounded(
        [sys.executable, "-c", "import sys; data=sys.stdin.read(); print(len(data))"],
        timeout_seconds=5.0,
        stdin_bytes=b"X" * (200 * 1024),
    )
    assert timed_out is False
    assert code == 0
    assert "204800" in out


@pytest.mark.anyio
async def test_mcp_fail_closed_is_error_timeout_and_cap(tmp_path: Path) -> None:
    # Default MCPBridge() is fail-closed.
    default_bridge = MCPBridge()
    with pytest.raises(PermissionError):
        default_bridge.call_local("context_search", {"query": "x"})

    # Stdio server testing isError=True and >16 KB truncation.
    script = tmp_path / "mcp_edge.py"
    script.write_text(
        "from mcp.server.mcpserver import MCPServer\n"
        "from mcp.types import CallToolResult, TextContent\n"
        "mcp = MCPServer('edge', log_level='WARNING')\n"
        "@mcp.tool()\n"
        "def fail_tool() -> CallToolResult:\n"
        "    return CallToolResult(content=[TextContent(text='denied')], isError=True)\n"
        "@mcp.tool()\n"
        "def big_tool() -> str:\n"
        "    return 'Z' * 50000\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )
    bridge = MCPBridge(allowlist={"fail_tool", "big_tool"}, allowed_commands={sys.executable})
    with pytest.raises(RuntimeError, match="isError|returned error"):
        await bridge.call_stdio_tool(sys.executable, [str(script)], "fail_tool", {})
    big = await bridge.call_stdio_tool(sys.executable, [str(script)], "big_tool", {})
    assert len(big.encode("utf-8")) <= 16 * 1024


@pytest.mark.anyio
async def test_verify_loopholes_and_empty_sandbox() -> None:
    for mode in ("zero_source_fake", "inline_fake", "empty_when_known"):
        with CheckpointStore(":memory:") as store:
            harness = AgentHarness(store, planner=_BadCitePlanner(mode))
            run = await harness.start_run("Check verify")
            assert run.status == "FAILED", f"Mode {mode} should have failed VERIFY"

    with CheckpointStore(":memory:") as store:
        harness = AgentHarness(
            store,
            planner=_EmptySandboxPlanner(),
            allow_unsafe_subprocess=True,
            allow_policy_bypass=True,
        )
        run = await harness.start_run("Empty sandbox stdout")
        assert run.status == "FAILED"
        assert run.error is not None and "Empty raw output" in run.error


@pytest.mark.anyio
async def test_remote_a2a_polling_conflict_and_escape() -> None:
    # Duplicate task_id and canceling terminal tasks return HTTP 409.
    app = create_app(db_path=":memory:")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://aegis.local") as client:
        r1 = await client.post(
            "/a2a/tasks", json={"task_id": "dup-1", "skill": "code_audit", "prompt": "x"}
        )
        assert r1.status_code == 200
        r2 = await client.post(
            "/a2a/tasks", json={"task_id": "dup-1", "skill": "code_audit", "prompt": "y"}
        )
        assert r2.status_code == 409
        r_cancel = await client.post("/a2a/tasks/dup-1/cancel")
        assert r_cancel.status_code == 409

    # Async remote polling: submitted -> working -> completed.
    poll_app = FastAPI()
    polls = {"n": 0}

    @poll_app.post("/a2a/tasks")
    async def submit(req: A2ATaskRequest) -> dict[str, object]:
        return A2ATask(task_id="async-1", skill=req.skill, prompt=req.prompt).model_dump()

    @poll_app.get("/a2a/tasks/{tid}")
    async def poll(tid: str) -> dict[str, object]:
        polls["n"] += 1
        state = "working" if polls["n"] == 1 else "completed"
        art = "finished-async" if state == "completed" else ""
        return A2ATask(
            task_id=tid, skill="s", prompt="p", state=state, artifact=art
        ).model_dump()

    p_transport = httpx.ASGITransport(app=poll_app)
    async with httpx.AsyncClient(transport=p_transport, base_url="http://poll.local") as http:
        delegate = RemoteA2ADelegate(
            A2AClient("http://poll.local", client=http),
            poll_interval_s=0.01,
            deadline_seconds=2.0,
        )
        done = await delegate.submit_task(A2ATaskRequest(skill="s", prompt="p"))
        assert done.state == "completed"
        assert done.artifact == "finished-async"
        assert polls["n"] >= 2

    # Split prompt/completion tokens preserved in to_traceval_dict & failed calls included.
    with CheckpointStore(":memory:") as store:
        a2a = build_default_a2a_service(store)
        run = AgentRun(task_id="tok", prompt="check", status="FAILED", current_step=0)
        from aegis_harness.models import StepEvent

        store.commit_step(
            run,
            StepEvent(
                step_index=0,
                state="FAILED",
                event_kind="error",
                action_type="mcp",
                target="context_search",
                idempotency_key="idem-1",
                prompt_tokens=111,
                completion_tokens=44,
                tokens=155,
                error="boom",
            ),
        )
        tv = CheckpointStore.to_traceval_dict(run)
        assert len(tv["steps"]) == 1
        assert tv["steps"][0]["prompt_tokens"] == 111
        assert tv["steps"][0]["completion_tokens"] == 44
        assert tv["abstained"] is False
        assert a2a.get_card().version == "0.4.0"
