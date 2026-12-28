"""Pydantic v2 domain models with strict finite-number validation and durable action intents."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

RunStatus = Literal["PLAN", "ACT", "VERIFY", "HITL_WAIT", "DONE", "FAILED"]
ActionType = Literal["tool", "sandbox", "mcp", "a2a", "finish"]
EventKind = Literal[
    "tool_exec",
    "approval_request",
    "approval_decision",
    "verification",
    "completion",
    "error",
]
IntentLifecycle = Literal[
    "PREPARED",
    "APPROVED",
    "EXECUTING",
    "EXECUTED",
    "VERIFIED",
    "FAILED",
    "UNKNOWN",
]
ReplayMode = Literal["recorded", "fork"]
ApprovalKind = Literal["approval", "reconciliation"]
ReconciliationResolution = Literal[
    "confirmed_executed",
    "confirmed_not_executed",
    "abort",
]
A2ATaskState = Literal["submitted", "working", "completed", "failed", "canceled"]


class CostPolicy(BaseModel):
    """Authoritative server-controlled cost pricing (never trusts LLM cost estimates)."""

    model_config = ConfigDict(allow_inf_nan=False)

    per_action_base_usd: dict[str, float] = Field(
        default_factory=lambda: {
            "mcp": 0.0005,
            "tool": 0.0005,
            "a2a": 0.001,
            "sandbox": 0.001,
            "finish": 0.0002,
        }
    )
    input_cost_per_1m: float = Field(default=2.50, ge=0.0)
    output_cost_per_1m: float = Field(default=10.00, ge=0.0)

    def reserve_usd(self, action: PlannedAction) -> float:
        """Compute minimum pre-execution budget reservation for an action."""
        base = float(self.per_action_base_usd.get(action.action_type, 0.001))
        # Also include token pricing if planner already reported usage from the LLM call.
        tok_cost = (
            action.prompt_tokens * self.input_cost_per_1m
            + action.completion_tokens * self.output_cost_per_1m
        ) / 1_000_000.0
        # Reserve the higher of server policy or planner hint so hints can only raise scrutiny.
        return round(max(base + tok_cost, float(action.estimated_cost_usd)), 6)

    def actual_usd(
        self, action: PlannedAction, prompt_tokens: int, completion_tokens: int
    ) -> float:
        """Compute authoritative post-execution USD charge."""
        base = float(self.per_action_base_usd.get(action.action_type, 0.001))
        tok_cost = (
            max(0, prompt_tokens) * self.input_cost_per_1m
            + max(0, completion_tokens) * self.output_cost_per_1m
        ) / 1_000_000.0
        return round(base + tok_cost, 6)


class PlannedAction(BaseModel):
    """Single step decision returned by a planner (proposal only — never authority)."""

    model_config = ConfigDict(allow_inf_nan=False)

    action_type: ActionType
    target: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought: str = ""
    final_answer: str = ""
    citations: list[str] = Field(default_factory=list)
    estimated_cost_usd: float = Field(default=0.0005, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class ActionIntent(BaseModel):
    """Durable pre-execution intent record enabling crash-safe recovery."""

    model_config = ConfigDict(allow_inf_nan=False)

    intent_id: str = Field(default_factory=lambda: f"int-{uuid.uuid4().hex[:10]}")
    run_id: str
    step_index: int = Field(ge=0)
    action: PlannedAction
    idempotency_key: str
    lifecycle: IntentLifecycle = "PREPARED"
    requires_approval: bool = False
    reserved_cost_usd: float = Field(default=0.0, ge=0.0)
    output: str = ""
    error: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


class StepEvent(BaseModel):
    """Immutable checkpointed event recorded for one state transition."""

    model_config = ConfigDict(allow_inf_nan=False)

    step_index: int
    state: RunStatus
    event_kind: EventKind = "tool_exec"
    action_type: ActionType
    target: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: str = ""
    error: str | None = None
    idempotency_key: str = ""
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    timestamp: float = Field(default_factory=time.time)


class PendingApproval(BaseModel):
    """Human-in-the-loop pause record awaiting explicit approve/deny or reconciliation."""

    model_config = ConfigDict(allow_inf_nan=False)

    approval_id: str = Field(default_factory=lambda: f"apr-{uuid.uuid4().hex[:8]}")
    run_id: str
    step_index: int
    action: PlannedAction
    reason: str
    kind: ApprovalKind = "approval"
    status: Literal["pending", "approved", "denied"] = "pending"
    reviewer_note: str = ""


class AgentRun(BaseModel):
    """Durable state snapshot for a single agent run (supports crash resume & replay)."""

    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str = Field(default_factory=lambda: f"run-{uuid.uuid4().hex[:10]}")
    task_id: str
    prompt: str
    status: RunStatus = "PLAN"
    current_step: int = Field(default=0, ge=0)
    max_steps: int = Field(default=8, gt=0)
    budget_usd: float = Field(default=0.25, gt=0.0)
    spent_usd: float = Field(default=0.0, ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    final_answer: str = ""
    citations: list[str] = Field(default_factory=list)
    error: str | None = None
    parent_run_id: str | None = None
    forked_from_step: int | None = None
    pending_approval: PendingApproval | None = None
    events: list[StepEvent] = Field(default_factory=list)


class SandboxResult(BaseModel):
    """Execution output returned by Docker or explicitly opted-in dev subprocess."""

    model_config = ConfigDict(allow_inf_nan=False)

    backend: Literal["docker", "subprocess"]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool = False
    latency_ms: float = Field(ge=0.0)


class AgentSkill(BaseModel):
    """Capability advertised inside an A2A Agent Card."""

    id: str
    name: str
    description: str


class AgentCard(BaseModel):
    """A2A /.well-known/agent.json discovery document."""

    name: str
    description: str
    version: str = "0.4.0"
    url: str = "http://127.0.0.1:8787"
    capabilities: dict[str, bool] = Field(default_factory=lambda: {"streaming": False})
    skills: list[AgentSkill] = Field(default_factory=list)


class A2ATaskRequest(BaseModel):
    """Task delegation request posted to /a2a/tasks."""

    task_id: str | None = Field(default=None, max_length=120)
    skill: str = Field(min_length=1, max_length=120)
    prompt: str = Field(min_length=1, max_length=16_000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class A2ATask(BaseModel):
    """Tracked A2A specialist task record."""

    task_id: str = Field(default_factory=lambda: f"a2a-{uuid.uuid4().hex[:10]}")
    skill: str
    prompt: str
    state: A2ATaskState = "submitted"
    artifact: str = ""
    error: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
