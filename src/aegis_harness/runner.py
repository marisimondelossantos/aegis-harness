"""Hardened state-machine agent harness with pre-exec budgets, atomic checkpoints, and VERIFY."""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Protocol

import httpx

from aegis_harness.a2a import A2AService, AgentDelegate, LocalA2ADelegate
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


def _idempotency_key(run: AgentRun, action: PlannedAction) -> str:
    canon = json.dumps(action.arguments, sort_keys=True, ensure_ascii=False)
    raw = f"{run.run_id}:{run.current_step}:{action.action_type}:{action.target}:{canon}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _extract_retrieved_citations(run: AgentRun) -> set[str]:
    """Collect citation ids explicitly returned by prior mcp/tool execution outputs."""
    known: set[str] = set()
    for ev in run.events:
        if ev.event_kind != "tool_exec" or ev.action_type not in {"mcp", "tool"}:
            continue
        try:
            payload = json.loads(ev.output)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            raw_cites = payload.get("citations")
            if isinstance(raw_cites, list):
                known.update(str(c) for c in raw_cites)
            blocks = payload.get("blocks")
            if isinstance(blocks, list):
                for b in blocks:
                    if isinstance(b, dict) and str(b.get("kind")) == "retrieval":
                        label = str(b.get("label", ""))
                        if label.startswith("Source (") and label.endswith(")"):
                            known.add(label.removeprefix("Source (").removesuffix(")"))
    return known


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
            {
                "step": e.step_index,
                "kind": e.event_kind,
                "type": e.action_type,
                "target": e.target,
                "out": e.output[:300],
            }
            for e in run.events[-6:]
        ]
        remaining = max(0.0, round(run.budget_usd - run.spent_usd, 6))
        prompt = (
            "Propose ONE action as strict JSON matching PlannedAction "
            "(action_type in tool|sandbox|mcp|a2a|finish, target, arguments, thought, "
            "final_answer, citations, estimated_cost_usd).\n"
            "Proposals are validated and authorized by the runtime policy engine.\n"
            f"Remaining budget USD: {remaining}\n"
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
            body = resp.json()
            content = str(body["choices"][0]["message"]["content"])
            usage = body.get("usage") or {}
        action = PlannedAction.model_validate_json(content)
        if isinstance(usage, dict):
            action.prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            action.completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        return action


class AgentHarness:
    """Durable runtime coordinating policy checks, HITL, sandbox, MCP, A2A, and VERIFY."""

    def __init__(
        self,
        store: CheckpointStore,
        *,
        planner: Planner | None = None,
        mcp_bridge: MCPBridge | None = None,
        a2a_service: A2AService | None = None,
        a2a_delegate: AgentDelegate | None = None,
        sandbox: SandboxExecutor | None = None,
        hitl_policy: HITLPolicy | None = None,
        allow_unsafe_subprocess: bool = False,
        allow_policy_bypass: bool = False,
    ) -> None:
        self.store = store
        self.planner: Planner = planner or MockPlanner()
        self.mcp = mcp_bridge or MCPBridge(allowlist={"context_search"})
        if a2a_delegate is not None:
            self.delegate: AgentDelegate | None = a2a_delegate
        elif a2a_service is not None:
            self.delegate = LocalA2ADelegate(a2a_service)
        else:
            self.delegate = None
        self.sandbox = sandbox or SandboxExecutor()
        self.hitl = hitl_policy or HITLPolicy()
        self.allow_unsafe_subprocess = allow_unsafe_subprocess
        self._allow_policy_bypass = allow_policy_bypass

    async def start_run(
        self,
        prompt: str,
        *,
        task_id: str | None = None,
        max_steps: int = 8,
        budget_usd: float = 0.25,
    ) -> AgentRun:
        """Create and execute a new durable agent run until DONE, FAILED, or HITL_WAIT."""
        run = AgentRun(
            task_id=task_id or f"task-{int(time.time() * 1000) % 1_000_000}",
            prompt=prompt,
            max_steps=max_steps,
            budget_usd=budget_usd,
        )
        self.store.save_run(run)
        return await self._drive(run)

    async def resume_run(
        self,
        run_id: str,
        *,
        approve: bool | None = None,
        reviewer_note: str = "",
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
                    event_kind="approval_decision",
                    action_type=approval.action.action_type,
                    target=approval.action.target,
                    arguments=approval.action.arguments,
                    error=run.error,
                )
                run.pending_approval = approval
                self.store.commit_step(run, ev)
                return run

            # Record explicit human approval before executing the approved action.
            approval.status = "approved"
            approved_action = approval.action
            run.pending_approval = None
            dec_ev = StepEvent(
                step_index=run.current_step,
                state="ACT",
                event_kind="approval_decision",
                action_type=approved_action.action_type,
                target=approved_action.target,
                arguments=approved_action.arguments,
                output=f"Approved by operator: {reviewer_note or 'confirmed'}",
            )
            self.store.commit_step(run, dec_ev)

            await self._execute_action(run, approved_action)
            # Stop immediately if the approved action ended DONE or FAILED (do not overwrite).
            if run.status in {"DONE", "FAILED"}:
                return run

        run.status = "PLAN"
        self.store.save_run(run)
        return await self._drive(run)

    async def replay_from_step(self, source_run_id: str, from_step: int) -> AgentRun:
        """Fork an existing run at from_step and replay forward (always honors HITLPolicy)."""
        forked = self.store.fork_run(source_run_id, from_step)
        return await self._drive(forked)

    async def _drive(self, run: AgentRun) -> AgentRun:
        while run.status not in {"DONE", "FAILED", "HITL_WAIT"}:
            if run.current_step >= run.max_steps:
                run.status = "FAILED"
                run.error = f"Exceeded max_steps ({run.max_steps})."
                self.store.save_run(run)
                return run

            run.status = "PLAN"
            self.store.save_run(run)
            try:
                action = await self.planner.next_action(run)
            except Exception as exc:
                run.status = "FAILED"
                run.error = f"Planner error at step {run.current_step}: {exc}"
                ev = StepEvent(
                    step_index=run.current_step,
                    state="FAILED",
                    event_kind="error",
                    action_type="finish",
                    error=run.error,
                )
                self.store.commit_step(run, ev)
                return run

            # Pre-execution budget check: reserve estimated cost BEFORE running any side effect.
            if run.spent_usd + action.estimated_cost_usd > run.budget_usd:
                projected = run.spent_usd + action.estimated_cost_usd
                run.status = "FAILED"
                run.error = (
                    f"Budget exceeded before execution: "
                    f"${projected:.4f} > ${run.budget_usd:.4f}."
                )
                ev = StepEvent(
                    step_index=run.current_step,
                    state="FAILED",
                    event_kind="error",
                    action_type=action.action_type,
                    target=action.target,
                    error=run.error,
                )
                self.store.commit_step(run, ev)
                return run

            # Policy evaluation & HITL pause (bypass disabled by default).
            if not self._allow_policy_bypass:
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
                        event_kind="approval_request",
                        action_type=action.action_type,
                        target=action.target,
                        arguments=action.arguments,
                        output=f"Paused for HITL approval: {pause_reason}",
                    )
                    self.store.commit_step(run, ev)
                    return run

            await self._execute_action(run, action)

        return run

    def _verify_action(
        self, run: AgentRun, action: PlannedAction, output: str, error: str | None
    ) -> tuple[bool, str]:
        """Deterministic VERIFY gate executed after every action."""
        if error is not None:
            return False, f"Action failed: {error}"
        if action.action_type == "finish":
            if not action.final_answer.strip():
                return False, "Final answer is empty."
            known = _extract_retrieved_citations(run)
            if known and action.citations:
                fabricated = sorted(set(action.citations) - known)
                if fabricated:
                    return False, f"Fabricated citation(s) not in retrieved sources: {fabricated}"
            return True, f"Verified completion ({len(action.citations)} citation(s) checked)."
        if not output.strip():
            return False, f"Empty output from {action.action_type}:{action.target}."
        return True, f"Verified {action.action_type}:{action.target} produced non-empty output."

    async def _execute_action(self, run: AgentRun, action: PlannedAction) -> None:
        run.status = "ACT"
        self.store.save_run(run)
        idem_key = _idempotency_key(run, action)
        t0 = time.perf_counter()
        output = ""
        error: str | None = None

        try:
            if action.action_type in {"mcp", "tool"}:
                output = self.mcp.call_local(action.target, action.arguments)
            elif action.action_type == "a2a":
                if self.delegate is None:
                    raise RuntimeError("A2A delegate is not configured.")
                task = await self.delegate.submit_task(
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
                sbx = self.sandbox.run_python(
                    code,
                    prefer_docker=True,
                    allow_unsafe_subprocess=self.allow_unsafe_subprocess,
                )
                output = f"[{sbx.backend} exit={sbx.exit_code}] {sbx.stdout.strip()}"
                if sbx.exit_code != 0 or sbx.timed_out or sbx.truncated:
                    error = sbx.stderr.strip() or f"Sandbox exit {sbx.exit_code}"
            elif action.action_type == "finish":
                output = action.final_answer
            else:
                raise ValueError(f"Unsupported action_type: {action.action_type!r}")
        except Exception as exc:
            error = str(exc)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        measured_tokens = action.prompt_tokens + action.completion_tokens
        tokens = measured_tokens if measured_tokens > 0 else max(20, len(output) // 4 + 24)

        exec_event = StepEvent(
            step_index=run.current_step,
            state="FAILED" if error is not None else "ACT",
            event_kind="error" if error is not None else (
                "completion" if action.action_type == "finish" else "tool_exec"
            ),
            action_type=action.action_type,
            target=action.target,
            arguments=action.arguments,
            output=output,
            error=error,
            idempotency_key=idem_key,
            tokens=tokens,
            cost_usd=action.estimated_cost_usd,
            latency_ms=latency_ms,
        )
        run.spent_usd = round(run.spent_usd + action.estimated_cost_usd, 6)
        run.total_tokens += tokens

        if error is not None:
            run.status = "FAILED"
            run.error = error
            # Do NOT increment current_step on failure so state identifies the exact failed step.
            self.store.commit_step(run, exec_event)
            return

        # Persist execution atomically before running deterministic VERIFY stage.
        run.status = "VERIFY"
        self.store.commit_step(run, exec_event)

        ok, reason = self._verify_action(run, action, output, error)
        v_state: str = (
            "DONE"
            if (ok and action.action_type == "finish")
            else ("VERIFY" if ok else "FAILED")
        )
        verify_ev = StepEvent(
            step_index=run.current_step,
            state=v_state,  # type: ignore[arg-type]
            event_kind="verification",
            action_type=action.action_type,
            target=action.target,
            output=reason,
            error=None if ok else reason,
            idempotency_key=idem_key,
        )
        if not ok:
            run.status = "FAILED"
            run.error = f"Verification failed: {reason}"
            self.store.commit_step(run, verify_ev)
            return

        run.current_step += 1
        if action.action_type == "finish":
            run.final_answer = action.final_answer
            run.citations = list(action.citations)
            run.status = "DONE"
        else:
            run.status = "VERIFY"
        self.store.commit_step(run, verify_ev)
