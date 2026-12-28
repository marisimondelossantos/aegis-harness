"""Hardened durable harness: action intents, per-run locks, server CostPolicy, strict VERIFY."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from typing import Any, Protocol

import httpx

from aegis_harness.a2a import A2AService, AgentDelegate, LocalA2ADelegate
from aegis_harness.hitl import HITLPolicy
from aegis_harness.mcp_bridge import MCPBridge
from aegis_harness.models import (
    A2ATaskRequest,
    ActionIntent,
    AgentRun,
    CostPolicy,
    PendingApproval,
    PlannedAction,
    ReconciliationResolution,
    RunStatus,
    StepEvent,
)
from aegis_harness.redaction import SecretResolver, resolve_secret_refs
from aegis_harness.sandbox import SandboxExecutor
from aegis_harness.state import CheckpointStore

_INLINE_CITE_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.:/-]{1,80})\]")
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class Planner(Protocol):
    """Protocol implemented by deterministic mock and live OpenAI-compatible planners."""

    async def next_action(self, run: AgentRun) -> PlannedAction: ...


def _idempotency_key(run: AgentRun, action: PlannedAction) -> str:
    canon = json.dumps(action.arguments, sort_keys=True, ensure_ascii=False)
    raw = f"{run.run_id}:{run.current_step}:{action.action_type}:{action.target}:{canon}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _extract_retrieved_citations(run: AgentRun) -> set[str]:
    """Collect citation ids ONLY from verified mcp tool_exec JSON payloads (not arbitrary echo)."""
    known: set[str] = set()
    for ev in run.events:
        if ev.event_kind != "tool_exec" or ev.action_type != "mcp":
            continue
        try:
            payload = json.loads(ev.output)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            raw_cites = payload.get("citations")
            if isinstance(raw_cites, list):
                known.update(str(c) for c in raw_cites if str(c).strip())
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
            "final_answer, citations).\n"
            "Proposals are validated, priced, and authorized by the runtime policy engine.\n"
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
            choices = body.get("choices") or []
            if not choices:
                raise ValueError("Planner response contained no choices.")
            raw_content = choices[0].get("message", {}).get("content")
            if not isinstance(raw_content, str):
                raise ValueError("Planner message content must be a JSON string.")
            cleaned = raw_content.strip()
            fence = _JSON_FENCE_RE.match(cleaned)
            if fence:
                cleaned = str(fence.group(1)).strip()
            usage = body.get("usage") or {}
        action_data = json.loads(cleaned)
        if not isinstance(action_data, dict):
            raise ValueError("Planner JSON must be an object.")
        if isinstance(usage, dict):
            pt = usage.get("prompt_tokens", 0)
            ct = usage.get("completion_tokens", 0)
            action_data["prompt_tokens"] = max(0, int(pt)) if isinstance(pt, int | float) else 0
            action_data["completion_tokens"] = max(0, int(ct)) if isinstance(ct, int | float) else 0
        return PlannedAction.model_validate(action_data)


class AgentHarness:
    """Durable runtime with action intents, per-run locks, server CostPolicy, and VERIFY."""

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
        cost_policy: CostPolicy | None = None,
        secret_resolver: SecretResolver | None = None,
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
        self.cost_policy = cost_policy or CostPolicy()
        self.secret_resolver = secret_resolver
        self.allow_unsafe_subprocess = allow_unsafe_subprocess
        self._allow_policy_bypass = allow_policy_bypass
        self._run_locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, run_id: str) -> asyncio.Lock:
        lock = self._run_locks.get(run_id)
        if lock is None:
            lock = asyncio.Lock()
            self._run_locks[run_id] = lock
        return lock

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
        async with self._lock_for(run.run_id):
            return await self._drive(run)

    async def resume_run(
        self,
        run_id: str,
        *,
        approve: bool | None = None,
        reviewer_note: str = "",
        retry_failed: bool = False,
    ) -> AgentRun:
        """Recover/resume a run with per-run lock, DB CAS, and durable action-intent recovery."""
        async with self._lock_for(run_id):
            run = self.store.get_run(run_id)
            if run is None:
                raise KeyError(f"Unknown run_id: {run_id!r}")
            if run.status == "DONE" or (run.status == "FAILED" and not retry_failed):
                return run
            if run.status == "FAILED" and retry_failed:
                run.error = None

            # 1. Explicit HITL_WAIT approval/denial in one atomic cross-process CAS tx.
            if run.status == "HITL_WAIT" and run.pending_approval is not None:
                if approve is None:
                    return run
                resolved = self.store.resolve_hitl_approval(
                    run_id,
                    approve=approve,
                    reviewer_note=reviewer_note,
                    reserved_cost_usd_fn=self.cost_policy.reserve_usd,
                    idempotency_key_fn=_idempotency_key,
                )
                if resolved is None:
                    raise RuntimeError(f"Approval for run {run_id!r} was already processed.")
                run, _approval, active_intent, _dec_ev = resolved
                if not approve:
                    return run
                await self._execute_intent(run, active_intent)
                if run.status in {"DONE", "FAILED"}:
                    return run
                return await self._drive(run)

            # 2. Recover any in-flight durable action intent after a crash.
            intent = self.store.get_active_intent(run_id)
            if intent is not None:
                if intent.lifecycle == "PREPARED":
                    pause_reason: str | None = None
                    if not self._allow_policy_bypass:
                        pause_reason = self.hitl.evaluate(
                            intent.action,
                            run.spent_usd,
                            reserved_cost_usd=intent.reserved_cost_usd,
                        )
                    if intent.requires_approval or pause_reason is not None:
                        reason = pause_reason or "Recovered PREPARED action requires approval."
                        intent.requires_approval = True
                        run.status = "HITL_WAIT"
                        run.pending_approval = PendingApproval(
                            run_id=run.run_id,
                            step_index=intent.step_index,
                            action=intent.action,
                            reason=reason,
                            kind="approval",
                        )
                        ev = StepEvent(
                            step_index=intent.step_index,
                            state="HITL_WAIT",
                            event_kind="approval_request",
                            action_type=intent.action.action_type,
                            target=intent.action.target,
                            arguments=intent.action.arguments,
                            idempotency_key=intent.idempotency_key,
                            output=f"Paused for HITL approval: {reason}",
                        )
                        self.store.commit_step(run, ev, intent)
                        return run
                    await self._execute_intent(run, intent)
                    if run.status in {"DONE", "FAILED"}:
                        return run
                    return await self._drive(run)
                if intent.lifecycle == "APPROVED":
                    # Crash after approval decision, before execution started -> safe to execute.
                    await self._execute_intent(run, intent)
                    if run.status in {"DONE", "FAILED"}:
                        return run
                    return await self._drive(run)
                if intent.lifecycle == "EXECUTED":
                    # Crash after execution, before VERIFY -> verify without re-running the tool!
                    await self._verify_and_finalize(run, intent, intent.output, intent.error)
                    if run.status in {"DONE", "FAILED"}:
                        return run
                    return await self._drive(run)
                if intent.lifecycle in {"EXECUTING", "UNKNOWN"}:
                    # Side effect outcome is uncertain -> require explicit reconciliation,
                    # NEVER generic approval / blind retry.
                    intent.lifecycle = "UNKNOWN"
                    reason = (
                        f"In-flight action {intent.action.action_type}:{intent.action.target} "
                        f"(key={intent.idempotency_key}) interrupted during EXECUTING; "
                        "outcome UNKNOWN — operator reconciliation required."
                    )
                    run.status = "HITL_WAIT"
                    run.pending_approval = PendingApproval(
                        run_id=run.run_id,
                        step_index=intent.step_index,
                        action=intent.action,
                        reason=reason,
                        kind="reconciliation",
                    )
                    ev = StepEvent(
                        step_index=intent.step_index,
                        state="HITL_WAIT",
                        event_kind="approval_request",
                        action_type=intent.action.action_type,
                        target=intent.action.target,
                        idempotency_key=intent.idempotency_key,
                        output=reason,
                    )
                    self.store.commit_step(run, ev, intent)
                    return run

            run.status = "PLAN"
            self.store.save_run(run)
            return await self._drive(run)

    async def reconcile_run(
        self,
        run_id: str,
        *,
        resolution: ReconciliationResolution,
        observed_output: str = "",
        reviewer_note: str = "",
    ) -> AgentRun:
        """Explicitly reconcile an UNKNOWN action intent without blind re-execution."""
        async with self._lock_for(run_id):
            existing = self.store.get_run(run_id)
            if existing is None:
                raise KeyError(f"Unknown run_id: {run_id!r}")
            active_intent = self.store.get_active_intent(run_id)
            actual_cost = 0.0
            if resolution == "confirmed_executed" and active_intent is not None:
                act = active_intent.action
                actual_cost = self.cost_policy.actual_usd(
                    act, act.prompt_tokens, act.completion_tokens
                )
            reconciled = self.store.reconcile_unknown_intent(
                run_id,
                resolution=resolution,
                observed_output=observed_output,
                reviewer_note=reviewer_note,
                actual_cost_usd=actual_cost,
            )
            if reconciled is None:
                raise RuntimeError(f"Reconciliation for run {run_id!r} was already processed.")
            run, intent, _dec_ev = reconciled
            if resolution == "abort":
                return run
            if resolution == "confirmed_executed":
                await self._verify_and_finalize(run, intent, observed_output, None)
            else:
                await self._execute_intent(run, intent)
            if run.status in {"DONE", "FAILED"}:
                return run
            return await self._drive(run)

    async def replay_from_step(
        self,
        source_run_id: str,
        from_step: int,
        *,
        mode: str = "recorded",
    ) -> AgentRun:
        """Replay a run in 'recorded' mode (zero side effects) or 'fork' mode (HITL-gated)."""
        if mode == "recorded":
            return self.store.create_recorded_replay(source_run_id, from_step)
        if mode != "fork":
            raise ValueError(f"Invalid replay mode {mode!r}; expected 'recorded' or 'fork'.")
        forked = self.store.fork_run(source_run_id, from_step)
        async with self._lock_for(forked.run_id):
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

            # Authoritative server-side budget reservation (never trusts LLM estimated_cost_usd=0).
            reserved = self.cost_policy.reserve_usd(action)
            if run.spent_usd + reserved > run.budget_usd:
                projected = run.spent_usd + reserved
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

            intent = ActionIntent(
                run_id=run.run_id,
                step_index=run.current_step,
                action=action,
                idempotency_key=_idempotency_key(run, action),
                lifecycle="PREPARED",
                reserved_cost_usd=reserved,
            )

            # Policy evaluation & HITL pause (bypass disabled by default).
            pause_reason: str | None = None
            if not self._allow_policy_bypass:
                pause_reason = self.hitl.evaluate(
                    action, run.spent_usd, reserved_cost_usd=reserved
                )
            intent.requires_approval = pause_reason is not None
            if pause_reason is not None:
                run.status = "HITL_WAIT"
                run.pending_approval = PendingApproval(
                    run_id=run.run_id,
                    step_index=run.current_step,
                    action=action,
                    reason=pause_reason,
                    kind="approval",
                )
                ev = StepEvent(
                    step_index=run.current_step,
                    state="HITL_WAIT",
                    event_kind="approval_request",
                    action_type=action.action_type,
                    target=action.target,
                    arguments=action.arguments,
                    idempotency_key=intent.idempotency_key,
                    output=f"Paused for HITL approval: {pause_reason}",
                )
                self.store.commit_step(run, ev, intent)
                return run

            self.store.save_intent(intent)
            await self._execute_intent(run, intent)

        return run

    def _verify_action(
        self,
        run: AgentRun,
        action: PlannedAction,
        raw_output: str,
        error: str | None,
    ) -> tuple[bool, str]:
        """Deterministic VERIFY gate checking raw outputs and strict citation grounding."""
        if error is not None:
            return False, f"Action failed: {error}"
        if action.action_type == "finish":
            if not action.final_answer.strip():
                return False, "Final answer is empty."
            known = _extract_retrieved_citations(run)
            inline = set(_INLINE_CITE_RE.findall(action.final_answer))
            cited = set(action.citations) | inline
            # Close all 5 citation loopholes:
            # (1) Any citation when 0 sources exist fails.
            # (2) Any inline or declared citation not in `known` fails.
            # (3) Empty citations when retrieved sources exist fails.
            if cited:
                fabricated = sorted(cited - known)
                if fabricated:
                    return False, f"Fabricated citation(s) not in retrieved sources: {fabricated}"
            elif known:
                return False, "Missing citations despite retrieved MCP sources."
            return True, f"Verified completion ({len(cited)} citation(s) grounded)."
        if not raw_output.strip():
            return False, f"Empty raw output from {action.action_type}:{action.target}."
        return True, f"Verified {action.action_type}:{action.target} produced non-empty output."

    async def _execute_intent(self, run: AgentRun, intent: ActionIntent) -> None:
        action = intent.action
        intent.lifecycle = "EXECUTING"
        run.status = "ACT"
        self.store.commit_step(run, intent=intent)

        t0 = time.perf_counter()
        raw_output = ""
        display_output = ""
        error: str | None = None

        try:
            # Resolve secret references transiently right before dispatch (never persisted).
            exec_args = resolve_secret_refs(action.arguments, self.secret_resolver)
            if action.action_type in {"mcp", "tool"}:
                raw_output = await asyncio.to_thread(
                    self.mcp.call_local, action.target, exec_args
                )
                display_output = raw_output
            elif action.action_type == "a2a":
                if self.delegate is None:
                    raise RuntimeError("A2A delegate is not configured.")
                task = await self.delegate.submit_task(
                    A2ATaskRequest(
                        skill=action.target,
                        prompt=str(exec_args.get("prompt", run.prompt)),
                        metadata={"idempotency_key": intent.idempotency_key},
                    )
                )
                if task.state != "completed":
                    raise RuntimeError(task.error or f"A2A task ended in {task.state}")
                raw_output = task.artifact
                display_output = f"[{task.task_id}:{task.state}] {raw_output}"
            elif action.action_type == "sandbox":
                code = str(exec_args.get("code", ""))
                sbx = await asyncio.to_thread(
                    self.sandbox.run_python,
                    code,
                    prefer_docker=True,
                    allow_unsafe_subprocess=self.allow_unsafe_subprocess,
                )
                raw_output = sbx.stdout.strip()
                display_output = f"[{sbx.backend} exit={sbx.exit_code}] {raw_output}"
                if sbx.exit_code != 0 or sbx.timed_out or sbx.truncated:
                    error = sbx.stderr.strip() or f"Sandbox exit {sbx.exit_code}"
            elif action.action_type == "finish":
                raw_output = action.final_answer
                display_output = action.final_answer
            else:
                raise ValueError(f"Unsupported action_type: {action.action_type!r}")
        except Exception as exc:
            error = str(exc)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        p_tok = action.prompt_tokens
        c_tok = action.completion_tokens
        total_tok = p_tok + c_tok
        actual_cost = self.cost_policy.actual_usd(action, p_tok, c_tok)
        run.spent_usd = round(run.spent_usd + actual_cost, 6)
        run.total_tokens += total_tok

        exec_event = StepEvent(
            step_index=intent.step_index,
            state="FAILED" if error is not None else "ACT",
            event_kind="error" if error is not None else (
                "completion" if action.action_type == "finish" else "tool_exec"
            ),
            action_type=action.action_type,
            target=action.target,
            arguments=action.arguments,
            output=display_output,
            error=error,
            idempotency_key=intent.idempotency_key,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            tokens=total_tok,
            cost_usd=actual_cost,
            latency_ms=latency_ms,
        )

        if error is not None:
            intent.lifecycle = "FAILED"
            intent.error = error
            run.status = "FAILED"
            run.error = error
            self.store.commit_step(run, exec_event, intent)
            return

        # Persist EXECUTED intent + event atomically before running VERIFY.
        intent.lifecycle = "EXECUTED"
        intent.output = raw_output
        run.status = "VERIFY"
        self.store.commit_step(run, exec_event, intent)
        await self._verify_and_finalize(run, intent, raw_output, None)

    async def _verify_and_finalize(
        self,
        run: AgentRun,
        intent: ActionIntent,
        raw_output: str,
        error: str | None,
    ) -> None:
        action = intent.action
        ok, reason = self._verify_action(run, action, raw_output, error)
        v_state: RunStatus = (
            "DONE"
            if (ok and action.action_type == "finish")
            else ("VERIFY" if ok else "FAILED")
        )
        verify_ev = StepEvent(
            step_index=intent.step_index,
            state=v_state,
            event_kind="verification",
            action_type=action.action_type,
            target=action.target,
            output=reason,
            error=None if ok else reason,
            idempotency_key=intent.idempotency_key,
        )
        if not ok:
            intent.lifecycle = "FAILED"
            intent.error = reason
            run.status = "FAILED"
            run.error = f"Verification failed: {reason}"
            self.store.commit_step(run, verify_ev, intent)
            return

        intent.lifecycle = "VERIFIED"
        run.current_step = intent.step_index + 1
        if action.action_type == "finish":
            run.final_answer = action.final_answer
            run.citations = list(action.citations)
            run.status = "DONE"
        else:
            run.status = "VERIFY"
        self.store.commit_step(run, verify_ev, intent)
