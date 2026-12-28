from __future__ import annotations

import httpx
import pytest

from aegis_harness.a2a import A2AClient, RemoteA2ADelegate
from aegis_harness.cli import main
from aegis_harness.models import AgentRun, PlannedAction
from aegis_harness.runner import AgentHarness
from aegis_harness.state import CheckpointStore
from aegis_harness.ui import create_app


class _FailingSandboxPlanner:
    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            return PlannedAction(
                action_type="sandbox",
                target="python",
                arguments={"code": "raise RuntimeError('boom')"},
                estimated_cost_usd=0.0005,
            )
        return PlannedAction(action_type="finish", final_answer="should never run")


class _ExpensivePlanner:
    def __init__(self) -> None:
        self.called = 0

    async def next_action(self, run: AgentRun) -> PlannedAction:
        del run
        self.called += 1
        return PlannedAction(
            action_type="mcp",
            target="context_search",
            arguments={"query": "x"},
            estimated_cost_usd=0.50,
        )


class _FabricatedCitationPlanner:
    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            return PlannedAction(
                action_type="mcp",
                target="context_search",
                arguments={"query": "docs"},
                estimated_cost_usd=0.0002,
            )
        return PlannedAction(
            action_type="finish",
            final_answer="Claim [invented-source-99]",
            citations=["invented-source-99"],
            estimated_cost_usd=0.0002,
        )


class _RemoteA2APlanner:
    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            return PlannedAction(
                action_type="a2a",
                target="code_audit",
                arguments={"prompt": "eval(x)"},
                estimated_cost_usd=0.0002,
            )
        return PlannedAction(
            action_type="finish",
            final_answer="Audit complete.",
            estimated_cost_usd=0.0002,
        )


@pytest.mark.anyio
async def test_approved_action_failure_stays_failed() -> None:
    """Regression test for v0.1.0 bug where resume_run overwrote FAILED with PLAN."""
    with CheckpointStore(":memory:") as store:
        harness = AgentHarness(
            store,
            planner=_FailingSandboxPlanner(),
            allow_unsafe_subprocess=True,
        )
        paused = await harness.start_run("Trigger failing sandbox")
        assert paused.status == "HITL_WAIT"

        after = await harness.resume_run(paused.run_id, approve=True, reviewer_note="try it")
        assert after.status == "FAILED"
        assert after.error is not None
        assert after.current_step == 0
        assert not any(e.action_type == "finish" for e in after.events)


@pytest.mark.anyio
async def test_pre_execution_budget_blocks_action() -> None:
    planner = _ExpensivePlanner()
    with CheckpointStore(":memory:") as store:
        harness = AgentHarness(store, planner=planner)
        run = await harness.start_run("Too costly", budget_usd=0.10)
        assert run.status == "FAILED"
        assert run.error is not None and "before execution" in run.error
        assert run.spent_usd == 0.0
        assert all(e.event_kind != "tool_exec" for e in run.events)


@pytest.mark.anyio
async def test_verify_stage_blocks_fabricated_citations() -> None:
    with CheckpointStore(":memory:") as store:
        harness = AgentHarness(store, planner=_FabricatedCitationPlanner())
        run = await harness.start_run("Cite grounded sources")
        assert run.status == "FAILED"
        assert run.error is not None and "Fabricated citation" in run.error


@pytest.mark.anyio
async def test_api_auth_payload_limit_and_non_loopback_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(db_path=":memory:", api_key="secret-token-123", max_body_bytes=200)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://aegis.local") as client:
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/health")).json() == {"status": "ok"}
        assert (await client.get("/api/runs")).status_code == 401
        assert (
            await client.get("/api/runs", headers={"Authorization": "Bearer wrong"})
        ).status_code == 401
        assert (
            await client.post("/a2a/tasks", json={"skill": "code_audit", "prompt": "x"})
        ).status_code == 401

        ok = await client.get(
            "/api/runs", headers={"Authorization": "Bearer secret-token-123"}
        )
        assert ok.status_code == 200

        too_big = await client.post(
            "/api/runs",
            json={"prompt": "A" * 500},
            headers={"Authorization": "Bearer secret-token-123"},
        )
        assert too_big.status_code == 413

        # Unauth oversized body MUST return 401 BEFORE reading/returning 413.
        unauth_big = await client.post("/api/runs", json={"prompt": "A" * 500})
        assert unauth_big.status_code == 401

    monkeypatch.delenv("AEGIS_API_KEY", raising=False)
    assert main(["ui", "--host", "0.0.0.0"]) == 2
    monkeypatch.setenv("AEGIS_API_KEY", "   ")
    assert main(["ui", "--host", "0.0.0.0"]) == 2


@pytest.mark.anyio
async def test_remote_a2a_delegate_and_foreign_keys() -> None:
    server_app = create_app(db_path=":memory:", api_key="a2a-key")
    transport = httpx.ASGITransport(app=server_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://remote.a2a") as http:
        delegate = RemoteA2ADelegate(A2AClient("http://remote.a2a", api_key="a2a-key", client=http))
        with CheckpointStore(":memory:") as store:
            fk = int(store._conn.execute("PRAGMA foreign_keys").fetchone()[0])
            assert fk == 1
            harness = AgentHarness(store, planner=_RemoteA2APlanner(), a2a_delegate=delegate)
            run = await harness.start_run("Delegate remotely")
            assert run.status == "DONE"
            a2a_ev = next(e for e in run.events if e.event_kind == "tool_exec")
            assert "dynamic-eval" in a2a_ev.output
