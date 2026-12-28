from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from aegis_harness.a2a import build_default_a2a_service
from aegis_harness.hitl import HITLPolicy
from aegis_harness.mcp_bridge import MCPBridge
from aegis_harness.models import (
    A2ATaskRequest,
    ActionIntent,
    AgentRun,
    PendingApproval,
    PlannedAction,
    StepEvent,
)
from aegis_harness.runner import AgentHarness
from aegis_harness.state import CheckpointStore
from aegis_harness.ui import create_app


class _SingleMCPPlanner:
    def __init__(self, target: str = "context_search", args: dict[str, object] | None = None):
        self.target = target
        self.args = args or {"query": "q"}
        self.step0_called = 0

    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            self.step0_called += 1
            return PlannedAction(action_type="mcp", target=self.target, arguments=self.args)
        return PlannedAction(
            action_type="finish",
            final_answer="Done [ctx-rrf-fusion]",
            citations=["ctx-rrf-fusion"],
        )


def _seed_unknown_run(store: CheckpointStore, *, action: PlannedAction | None = None) -> AgentRun:
    act = action or PlannedAction(
        action_type="mcp", target="context_search", arguments={"query": "pay"}
    )
    run = AgentRun(task_id="unk-1", prompt="reconcile me", status="ACT", current_step=0)
    intent = ActionIntent(
        run_id=run.run_id,
        step_index=0,
        action=act,
        idempotency_key="idem-unk-01",
        lifecycle="EXECUTING",
        requires_approval=False,
        reserved_cost_usd=0.001,
    )
    store.commit_step(run, intent=intent)
    return run


@pytest.mark.anyio
async def test_unknown_intent_blocks_generic_approve_and_reconciles_all_paths() -> None:
    # 1. Generic approve (Python API & HTTP API) MUST fail closed with 0 tool executions.
    tool_calls = 0

    def _counting_tool(_args: dict[str, object]) -> str:
        nonlocal tool_calls
        tool_calls += 1
        return json.dumps({"citations": ["ctx-rrf-fusion"]})

    app = create_app(db_path=":memory:", planner=_SingleMCPPlanner())
    app.state.harness.mcp.register_tool("context_search", _counting_tool)
    run = _seed_unknown_run(app.state.store)

    paused = await app.state.harness.resume_run(run.run_id)
    assert paused.status == "HITL_WAIT"
    assert paused.pending_approval is not None
    assert paused.pending_approval.kind == "reconciliation"

    with pytest.raises(ValueError, match="reconciliation"):
        await app.state.harness.resume_run(run.run_id, approve=True)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://aegis.local") as client:
        r_bad = await client.post(
            f"/api/runs/{run.run_id}/approve",
            json={"approve": True, "note": "should be rejected"},
        )
        assert r_bad.status_code == 409
        assert tool_calls == 0

        # 2. confirmed_executed -> VERIFY without re-executing tool & preserves citations!
        r_ok = await client.post(
            f"/api/runs/{run.run_id}/reconcile",
            json={
                "resolution": "confirmed_executed",
                "observed_output": json.dumps({"citations": ["ctx-rrf-fusion"]}),
                "note": "verified in provider ledger",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "DONE"
        assert tool_calls == 0

    # 3. confirmed_not_executed -> retries once preserving the EXACT same idempotency_key.
    with CheckpointStore(":memory:") as store:
        calls = 0
        bridge = MCPBridge(allowlist={"context_search"})

        def _once(_args: dict[str, object]) -> str:
            nonlocal calls
            calls += 1
            return json.dumps({"citations": ["ctx-rrf-fusion"]})

        bridge.register_tool("context_search", _once)
        harness = AgentHarness(store, planner=_SingleMCPPlanner(), mcp_bridge=bridge)
        run2 = _seed_unknown_run(store)
        await harness.resume_run(run2.run_id)
        done2 = await harness.reconcile_run(
            run2.run_id,
            resolution="confirmed_not_executed",
            reviewer_note="provider confirmed absent",
        )
        assert done2.status == "DONE"
        assert calls == 1
        exec_events = [e for e in done2.events if e.event_kind == "tool_exec"]
        assert exec_events[0].idempotency_key == "idem-unk-01"

    # 4. abort -> marks FAILED without executing tool.
    with CheckpointStore(":memory:") as store:
        calls3 = 0
        bridge3 = MCPBridge(allowlist={"context_search"})
        bridge3.register_tool(
            "context_search",
            lambda _a: (json.dumps({"citations": ["ctx-rrf-fusion"]})),
        )
        harness3 = AgentHarness(store, planner=_SingleMCPPlanner(), mcp_bridge=bridge3)
        run3 = _seed_unknown_run(store)
        await harness3.resume_run(run3.run_id)
        aborted = await harness3.reconcile_run(
            run3.run_id, resolution="abort", reviewer_note="manual rollback"
        )
        assert aborted.status == "FAILED"
        assert aborted.error is not None and "UNKNOWN" in aborted.error
        assert calls3 == 0


def test_cross_connection_sqlite_cas_approval_race(tmp_path: Path) -> None:
    db = tmp_path / "cas.db"
    with CheckpointStore(db) as setup:
        act = PlannedAction(action_type="tool", target="write_file", arguments={"p": "a.txt"})
        run = AgentRun(task_id="cas-1", prompt="race", status="HITL_WAIT", current_step=0)
        run.pending_approval = PendingApproval(
            run_id=run.run_id, step_index=0, action=act, reason="write_file gated"
        )
        intent = ActionIntent(
            run_id=run.run_id,
            step_index=0,
            action=act,
            idempotency_key="idem-cas",
            lifecycle="PREPARED",
            requires_approval=True,
            reserved_cost_usd=0.001,
        )
        setup.commit_step(run, intent=intent)
        run_id = run.run_id

    barrier = threading.Barrier(2)
    results: list[bool] = []
    lock = threading.Lock()

    def _worker() -> None:
        with CheckpointStore(db) as s:
            barrier.wait()
            res = s.resolve_hitl_approval(
                run_id,
                approve=True,
                reviewer_note="worker",
                reserved_cost_usd_fn=lambda _a: 0.001,
                idempotency_key_fn=lambda _r, _a: "idem-cas",
            )
            with lock:
                results.append(res is not None)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert sorted(results) == [False, True]

    with CheckpointStore(db) as verify:
        loaded = verify.get_run(run_id)
        assert loaded is not None
        assert loaded.status == "ACT"
        assert loaded.pending_approval is None
        active = verify.get_active_intent(run_id)
        assert active is not None
        assert active.lifecycle == "APPROVED"


@pytest.mark.anyio
async def test_prepared_intent_crash_recovery_branches() -> None:
    # 1. requires_approval=True -> restores HITL_WAIT cleanly.
    with CheckpointStore(":memory:") as store:
        act = PlannedAction(action_type="mcp", target="context_search", arguments={"query": "x"})
        run = AgentRun(task_id="prep-1", prompt="p", status="ACT", current_step=0)
        intent = ActionIntent(
            run_id=run.run_id,
            step_index=0,
            action=act,
            idempotency_key="idem-p1",
            lifecycle="PREPARED",
            requires_approval=True,
            reserved_cost_usd=0.001,
        )
        store.commit_step(run, intent=intent)
        planner = _SingleMCPPlanner()
        harness = AgentHarness(store, planner=planner)
        paused = await harness.resume_run(run.run_id)
        assert paused.status == "HITL_WAIT"
        assert paused.pending_approval is not None
        assert paused.pending_approval.kind == "approval"
        assert planner.step0_called == 0

    # 2. requires_approval=False & policy allows -> executes directly without re-planning.
    with CheckpointStore(":memory:") as store:
        act = PlannedAction(action_type="mcp", target="context_search", arguments={"query": "x"})
        run = AgentRun(task_id="prep-2", prompt="p", status="ACT", current_step=0)
        intent = ActionIntent(
            run_id=run.run_id,
            step_index=0,
            action=act,
            idempotency_key="idem-p2",
            lifecycle="PREPARED",
            requires_approval=False,
            reserved_cost_usd=0.001,
        )
        store.commit_step(run, intent=intent)
        planner = _SingleMCPPlanner()
        harness = AgentHarness(store, planner=planner)
        done = await harness.resume_run(run.run_id)
        assert done.status == "DONE"
        assert planner.step0_called == 0


@pytest.mark.anyio
async def test_a2a_concurrent_duplicate_cancel_race_and_idempotency_metadata(
    tmp_path: Path,
) -> None:
    db = tmp_path / "a2a.db"
    with CheckpointStore(db) as store:
        svc = build_default_a2a_service(store)
        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        lock = threading.Lock()

        def _submit() -> None:
            barrier.wait()
            try:
                t = svc.submit_task(
                    A2ATaskRequest(task_id="race-dup", skill="code_audit", prompt="ok")
                )
                with lock:
                    outcomes.append(t.state)
            except ValueError:
                with lock:
                    outcomes.append("conflict")

        t1 = threading.Thread(target=_submit)
        t2 = threading.Thread(target=_submit)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert sorted(outcomes) == ["completed", "conflict"]

        # Cancel-vs-complete race: canceled state must NEVER be clobbered by completed.
        started = threading.Event()
        release = threading.Event()

        def _slow_skill(prompt: str, meta: dict[str, object]) -> str:
            del prompt, meta
            started.set()
            release.wait(timeout=2.0)
            return "too-late-artifact"

        svc.register_skill("slow_race", "slow", _slow_skill)
        holder: list[str] = []

        def _run_slow() -> None:
            res = svc.submit_task(
                A2ATaskRequest(task_id="cancel-race", skill="slow_race", prompt="go")
            )
            holder.append(res.state)

        worker = threading.Thread(target=_run_slow)
        worker.start()
        assert started.wait(timeout=2.0)
        canceled = svc.cancel_task("cancel-race")
        assert canceled is not None and canceled.state == "canceled"
        release.set()
        worker.join(timeout=2.0)
        assert holder == ["canceled"]
        persisted = svc.get_task("cancel-race")
        assert persisted is not None and persisted.state == "canceled"
        assert persisted.artifact == ""

        # Verify AgentHarness propagates idempotency_key in A2A request metadata.
        seen_meta: list[dict[str, object]] = []

        def _meta_skill(prompt: str, meta: dict[str, object]) -> str:
            del prompt
            seen_meta.append(dict(meta))
            return "ok-meta"

        svc.register_skill("meta_check", "meta", _meta_skill)
        harness = AgentHarness(store, planner=_MetaA2APlanner(), a2a_service=svc)
        run = await harness.start_run("meta propagation")
        assert run.status == "DONE"
        assert len(seen_meta) == 1
        assert bool(seen_meta[0].get("idempotency_key"))
        time.sleep(0.01)


class _MetaA2APlanner:
    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            return PlannedAction(action_type="a2a", target="meta_check", arguments={"prompt": "m"})
        return PlannedAction(action_type="finish", final_answer="done")


@pytest.mark.anyio
async def test_secret_refs_survive_recovery_and_citations_are_redacted(tmp_path: Path) -> None:
    db = tmp_path / "secrets.db"
    seen_secret: list[str] = []
    secret_val = "sk-proj-TOPSECRET_VALUE_987654"

    with CheckpointStore(db) as store:
        bridge = MCPBridge(allowlist={"auth_search"})

        def _auth_tool(args: dict[str, object]) -> str:
            seen_secret.append(str(args["api_key"]))
            return json.dumps({"citations": ["ctx-rrf-fusion"]})

        bridge.register_tool("auth_search", _auth_tool)
        planner = _SecretRefPlanner()
        harness = AgentHarness(
            store,
            planner=planner,
            mcp_bridge=bridge,
            hitl_policy=HITLPolicy(require_approval_tools={"auth_search"}),
            secret_resolver=lambda name: secret_val if name == "payments/key" else "",
        )
        paused = await harness.start_run("use secret ref")
        assert paused.status == "HITL_WAIT"

        # Plaintext secret must NOT appear anywhere in raw DB file contents.
        raw_rows = store._conn.execute(
            "SELECT action_json FROM action_intents WHERE run_id = ?", (paused.run_id,)
        ).fetchall()
        assert secret_val not in str([dict(r) for r in raw_rows])
        assert "$secret_ref" in str([dict(r) for r in raw_rows])

        done = await harness.resume_run(paused.run_id, approve=True)
        assert done.status == "DONE"
        assert seen_secret == [secret_val]

        # Citations containing credentials MUST be redacted in SQLite and traceval export.
        cit_run = AgentRun(
            task_id="cit-sec",
            prompt="c",
            status="DONE",
            citations=[f"https://example.test/doc?token=Bearer%20x&key={secret_val}"],
        )
        store.save_run(cit_run)
        loaded = store.get_run(cit_run.run_id)
        assert loaded is not None
        assert secret_val not in json.dumps(loaded.citations)
        assert secret_val not in json.dumps(CheckpointStore.to_traceval_dict(loaded))
        store.append_event(
            cit_run.run_id,
            StepEvent(
                step_index=0,
                state="ACT",
                event_kind="tool_exec",
                action_type="mcp",
                target="auth_search",
                output="ok",
            ),
        )


class _SecretRefPlanner:
    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            return PlannedAction(
                action_type="mcp",
                target="auth_search",
                arguments={"api_key": {"$secret_ref": "payments/key"}},
            )
        return PlannedAction(
            action_type="finish",
            final_answer="Done [ctx-rrf-fusion]",
            citations=["ctx-rrf-fusion"],
        )


@pytest.mark.anyio
async def test_mcp_command_allowlist_depth_limit_and_multiblock_cap(tmp_path: Path) -> None:
    # Unlisted stdio command rejected before spawning any process.
    bridge = MCPBridge(allowlist={"many_blocks"}, allowed_commands={"only-this-bin"})
    with pytest.raises(PermissionError, match="allowed_commands"):
        await bridge.call_stdio_tool(sys.executable, [], "many_blocks", {})

    # Deeply nested arguments rejected before calling local or stdio tool.
    deep: dict[str, object] = {"leaf": "ok"}
    for _ in range(10):
        deep = {"n": deep}
    local_b = MCPBridge(allowlist={"context_search"})
    with pytest.raises(ValueError, match="depth"):
        local_b.call_local("context_search", deep)

    # Multi-block stdio output stops at 64 blocks / 16 KB.
    script = tmp_path / "mcp_blocks.py"
    script.write_text(
        "from mcp.server.mcpserver import MCPServer\n"
        "from mcp.types import CallToolResult, TextContent\n"
        "mcp = MCPServer('blocks', log_level='WARNING')\n"
        "@mcp.tool()\n"
        "def many_blocks() -> CallToolResult:\n"
        "    return CallToolResult(content=[TextContent(text='X'*1024) for _ in range(100)])\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )
    ok_bridge = MCPBridge(allowlist={"many_blocks"}, allowed_commands={sys.executable})
    out = await ok_bridge.call_stdio_tool(sys.executable, [str(script)], "many_blocks", {})
    assert len(out.encode("utf-8")) <= 16 * 1024
