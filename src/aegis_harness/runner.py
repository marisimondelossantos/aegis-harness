"""Durable state-machine agent harness (PLAN -> ACT -> VERIFY -> HITL_WAIT -> DONE/FAILED)."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Protocol

import httpx

from aegis_harness.a2a import A2AService
from aegis_harness.hitl import HITLPolicy
from aegis_harness.mcp_bridge import MCPBridge
from aegis_harness.models import (
    A2ATaskRequest,
    AgentRun,
    PendingApproval,
    PlannedAction,
    StepEvent,
)
from aegis_harness.sandbox import SandboxExecutor
from aegis_harness.state import CheckpointStore


class Planner(Protocol):
    """Protocol implemented by deterministic mock and live OpenAI-compatible planners."""

    async def next_action(self, run: AgentRun) -> PlannedAction: ...


class MockPlanner:
    """Deterministic 4-step planner exercising MCP, A2A, HITL sandbox, and grounded finish."""

    def __init__(self, *, crash_after_step: int | None = None) -> None:
        self.crash_after_step = crash_after_step
        self._did_crash = False

    async def next_action(self, run: AgentRun) -> PlannedAction:
        step = run.current_step
        if (
            self.crash_after_step is not None
            and step == self.crash_after_step
            and not self._did_crash
        ):
            self._did_crash = True
            raise RuntimeError(f"Simulated worker crash before step {step}.")

        if step == 0:
            return PlannedAction(
                action_type="mcp",
                target="context_search",
                arguments={"query": run.prompt},
                thought="Gather relevant grounded context via allowlisted MCP tool.",
                estimated_cost_usd=0.0004,
            )
        if step == 1:
            return PlannedAction(
                action_type="a2a",
                target="summarize_evidence",
                arguments={"prompt": f"Summarize context for: {run.prompt}"},
                thought="Delegate evidence condensation to A2A specialist agent.",
                estimated_cost_usd=0.0006,
            )
        if step == 2:
            return PlannedAction(
                action_type="sandbox",
                target="python",
                arguments={"code": "print(f'verified_savings={(1152.4 - 401.6) / 1152.4:.1%}')"},
                thought="Run verification calculation inside isolated sandbox (HITL gated).",
                estimated_cost_usd=0.0005,
            )
        return PlannedAction(
            action_type="finish",
            thought="Emit grounded final response citing MCP sources and sandbox result.",
            final_answer=(
                f"Completed task '{run.prompt}' using MCP context retrieval, A2A specialist "
                "delegation, and sandboxed verification [ctx-rrf-fusion] [ctx-sandbox-policy]."
            ),
            citations=["ctx-rrf-fusion", "ctx-sandbox-policy"],
            estimated_cost_usd=0.0003,
        )


class OpenAICompatPlanner:
    """Async JSON planner compatible with OpenAI, Gemini, Ollama, or infergate."""

    def __init__(
        self,
        *,
        model: str = "auto",
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds

    async def next_action(self, run: AgentRun) -> PlannedAction:
        api_key = os.getenv(self.api_key_env, "")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        history_summary = [
            {"step": e.step_index, "type": e.action_type, "target": e.target, "out": e.output[:300]}
            for e in run.events[-6:]
        ]
        prompt = (
            "Return ONLY JSON matching PlannedAction "
            "(action_type in tool|sandbox|mcp|a2a|finish, target, arguments, thought, "
            "final_answer, citations).\n"
            f"Task: {run.prompt}\nHistory: {json.dumps(history_summary)}"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}],
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            content = str(resp.json()["choices"][0]["message"]["content"])
        return PlannedAction.model_validate_json(content)


class AgentHarness:
    """Durable state-machine runtime coordinating MCP, A2A, Sandbox, and HITL gates."""

    def __init__(
        self,
        store: CheckpointStore,
        *,
        planner: Planner | None = None,
        mcp_bridge: MCPBridge | None = None,
        a2a_service: A2AService | None = None,
        sandbox: SandboxExecutor | None = None,
        hitl_policy: HITLPolicy | None = None,
    ) -> None:
        self.store = store
        self.planner: Planner = planner or MockPlanner()
        self.mcp = mcp_bridge or MCPBridge(allowlist={"context_search"})
        self.a2a = a2a_service
        self.sandbox = sandbox or SandboxExecutor()
        self.hitl = hitl_policy or HITLPolicy()

    async def start_run(
        self,
        prompt: str,
        *,
        task_id: str | None = None,
        max_steps: int = 8,
        budget_usd: float = 0.25,
        auto_approve: bool = False,
    ) -> AgentRun:
        """Create and execute a new durable agent run until DONE, FAILED, or HITL_WAIT."""
        run = AgentRun(
            task_id=task_id or f"task-{int(time.time() * 1000) % 1_000_000}",
            prompt=prompt,
            max_steps=max_steps,
            budget_usd=budget_usd,
        )
        self.store.save_run(run)
        return await self._drive(run, auto_approve=auto_approve)

    async def resume_run(
        self,
        run_id: str,
        *,
        approve: bool | None = None,
        reviewer_note: str = "",
        auto_approve: bool = False,
        retry_failed: bool = False,
    ) -> AgentRun:
        """Resume a paused (HITL_WAIT) or explicitly retried crashed run from checkpoint."""
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(f"Unknown run_id: {run_id!r}")
        if run.status == "DONE" or (run.status == "FAILED" and not retry_failed):
            return run
        if run.status == "FAILED" and retry_failed:
            run.error = None

        if run.status == "HITL_WAIT" and run.pending_approval is not None:
            if approve is None:
                return run
            approval = run.pending_approval
            approval.reviewer_note = reviewer_note
            if not approve:
                approval.status = "denied"
                run.status = "FAILED"
                run.error = f"Denied by operator: {reviewer_note or approval.reason}"
                ev = StepEvent(
                    step_index=run.current_step,
                    state="FAILED",
                    action_type=approval.action.action_type,
                    target=approval.action.target,
                    arguments=approval.action.arguments,
                    error=run.error,
                )
                self.store.append_event(run.run_id, ev)
                run.events.append(ev)
                run.pending_approval = approval
                self.store.save_run(run)
                return run

            # Execute approved action immediately, then continue state loop.
            approval.status = "approved"
            approved_action = approval.action
            run.pending_approval = None
            await self._execute_action(run, approved_action)

        run.status = "PLAN"
        self.store.save_run(run)
        return await self._drive(run, auto_approve=auto_approve)

    async def replay_from_step(
        self,
        source_run_id: str,
        from_step: int,
        *,
        auto_approve: bool = False,
    ) -> AgentRun:
        """Fork an existing run at from_step and replay forward into a new run_id."""
        forked = self.store.fork_run(source_run_id, from_step)
        return await self._drive(forked, auto_approve=auto_approve)

    async def _drive(self, run: AgentRun, *, auto_approve: bool) -> AgentRun:
        while run.status not in {"DONE", "FAILED", "HITL_WAIT"}:
            if run.current_step >= run.max_steps:
                run.status = "FAILED"
                run.error = f"Exceeded max_steps ({run.max_steps})."
                self.store.save_run(run)
                return run
            if run.spent_usd >= run.budget_usd:
                run.status = "FAILED"
                run.error = f"Exceeded budget_usd (${run.budget_usd:.4f})."
                self.store.save_run(run)
                return run

            run.status = "PLAN"
            self.store.save_run(run)
            try:
                action = await self.planner.next_action(run)
            except Exception as exc:
                run.status = "FAILED"
                run.error = f"Planner error at step {run.current_step}: {exc}"
                self.store.save_run(run)
                return run

            if not auto_approve:
                pause_reason = self.hitl.evaluate(action, run.spent_usd)
                if pause_reason is not None:
                    run.status = "HITL_WAIT"
                    run.pending_approval = PendingApproval(
                        run_id=run.run_id,
                        step_index=run.current_step,
                        action=action,
                        reason=pause_reason,
                    )
                    ev = StepEvent(
                        step_index=run.current_step,
                        state="HITL_WAIT",
                        action_type=action.action_type,
                        target=action.target,
                        arguments=action.arguments,
                        output=f"Paused for HITL approval: {pause_reason}",
                    )
                    self.store.append_event(run.run_id, ev)
                    run.events.append(ev)
                    self.store.save_run(run)
                    return run

            await self._execute_action(run, action)

        return run

    async def _execute_action(self, run: AgentRun, action: PlannedAction) -> None:
        run.status = "ACT"
        self.store.save_run(run)
        t0 = time.perf_counter()
        output = ""
        error: str | None = None

        try:
            if action.action_type == "mcp":
                output = self.mcp.call_local(action.target, action.arguments)
            elif action.action_type == "tool":
                output = self.mcp.call_local(action.target, action.arguments)
            elif action.action_type == "a2a":
                if self.a2a is None:
                    raise RuntimeError("A2A service is not configured.")
                task = self.a2a.submit_task(
                    A2ATaskRequest(
                        skill=action.target,
                        prompt=str(action.arguments.get("prompt", run.prompt)),
                    )
                )
                if task.state != "completed":
                    raise RuntimeError(task.error or f"A2A task ended in {task.state}")
                output = f"[{task.task_id}:{task.state}] {task.artifact}"
            elif action.action_type == "sandbox":
                code = str(action.arguments.get("code", ""))
                sbx = self.sandbox.run_python(code, prefer_docker=True)
                output = f"[{sbx.backend} exit={sbx.exit_code}] {sbx.stdout.strip()}"
                if sbx.exit_code != 0 or sbx.timed_out:
                    error = sbx.stderr.strip() or f"Sandbox exit {sbx.exit_code}"
            elif action.action_type == "finish":
                run.final_answer = action.final_answer
                run.citations = list(action.citations)
                output = action.final_answer
            else:
                raise ValueError(f"Unsupported action_type: {action.action_type!r}")
        except Exception as exc:
            error = str(exc)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        est_tokens = max(20, len(output) // 4 + 24)
        next_state: str = (
            "DONE" if action.action_type == "finish" and error is None else "VERIFY"
        )
        if error is not None:
            next_state = "FAILED"

        ev = StepEvent(
            step_index=run.current_step,
            state="DONE" if next_state == "DONE" else ("FAILED" if error else "ACT"),
            action_type=action.action_type,
            target=action.target,
            arguments=action.arguments,
            output=output,
            error=error,
            tokens=est_tokens,
            cost_usd=action.estimated_cost_usd,
            latency_ms=latency_ms,
        )
        self.store.append_event(run.run_id, ev)
        run.events.append(ev)
        run.spent_usd = round(run.spent_usd + action.estimated_cost_usd, 6)
        run.total_tokens += est_tokens
        run.current_step += 1

        if error is not None:
            run.status = "FAILED"
            run.error = error
        elif action.action_type == "finish":
            run.status = "DONE"
        else:
            run.status = "VERIFY"
        self.store.save_run(run)
