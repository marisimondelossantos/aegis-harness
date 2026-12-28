"""Pydantic v2 domain models for runs, checkpoints, HITL approvals, sandbox, MCP, and A2A."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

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
A2ATaskState = Literal["submitted", "working", "completed", "failed", "canceled"]


class PlannedAction(BaseModel):
    """Single step decision returned by a planner (proposal only — never authority)."""

    action_type: ActionType
    target: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    thought: str = ""
    final_answer: str = ""
    citations: list[str] = Field(default_factory=list)
    estimated_cost_usd: float = Field(default=0.0005, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class StepEvent(BaseModel):
    """Immutable checkpointed event recorded for one state transition."""

    step_index: int
    state: RunStatus
    event_kind: EventKind = "tool_exec"
    action_type: ActionType
    target: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: str = ""
    error: str | None = None
    idempotency_key: str = ""
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    timestamp: float = Field(default_factory=time.time)


class PendingApproval(BaseModel):
    """Human-in-the-loop pause record awaiting explicit approve/deny decision."""

    approval_id: str = Field(default_factory=lambda: f"apr-{uuid.uuid4().hex[:8]}")
    run_id: str
    step_index: int
    action: PlannedAction
    reason: str
    status: Literal["pending", "approved", "denied"] = "pending"
    reviewer_note: str = ""


class AgentRun(BaseModel):
    """Durable state snapshot for a single agent run (supports crash resume & replay forks)."""

    run_id: str = Field(default_factory=lambda: f"run-{uuid.uuid4().hex[:10]}")
    task_id: str
    prompt: str
    status: RunStatus = "PLAN"
    current_step: int = 0
    max_steps: int = Field(default=8, gt=0)
    budget_usd: float = Field(default=0.25, gt=0.0)
    spent_usd: float = 0.0
    total_tokens: int = 0
    final_answer: str = ""
    citations: list[str] = Field(default_factory=list)
    error: str | None = None
    parent_run_id: str | None = None
    forked_from_step: int | None = None
    pending_approval: PendingApproval | None = None
    events: list[StepEvent] = Field(default_factory=list)


class SandboxResult(BaseModel):
    """Execution output returned by Docker or explicitly opted-in dev subprocess."""

    backend: Literal["docker", "subprocess"]
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    truncated: bool = False
    latency_ms: float


class AgentSkill(BaseModel):
    """Capability advertised inside an A2A Agent Card."""

    id: str
    name: str
    description: str


class AgentCard(BaseModel):
    """A2A /.well-known/agent.json discovery document."""

    name: str
    description: str
    version: str = "0.2.0"
    url: str = "http://127.0.0.1:8787"
    capabilities: dict[str, bool] = Field(default_factory=lambda: {"streaming": False})
    skills: list[AgentSkill] = Field(default_factory=list)


class A2ATaskRequest(BaseModel):
    """Task delegation request posted to /a2a/tasks."""

    task_id: str | None = None
    skill: str
    prompt: str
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
