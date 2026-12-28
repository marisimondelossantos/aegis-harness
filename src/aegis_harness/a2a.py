"""A2A discovery card, task lifecycle service, HTTP client, and AgentDelegate abstraction."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from aegis_harness.models import A2ATask, A2ATaskRequest, AgentCard, AgentSkill
from aegis_harness.state import CheckpointStore

SkillFn = Callable[[str, dict[str, Any]], str]


class AgentDelegate(Protocol):
    """Uniform delegation interface for local and remote A2A specialists."""

    async def submit_task(self, request: A2ATaskRequest) -> A2ATask: ...


def _skill_summarize(prompt: str, metadata: dict[str, Any]) -> str:
    del metadata
    condensed = " ".join(prompt.split())[:180]
    return f"[specialist:summarize_evidence] Verified summary: {condensed}"


def _skill_code_audit(prompt: str, metadata: dict[str, Any]) -> str:
    del metadata
    flags: list[str] = []
    lower = prompt.lower()
    if "eval(" in lower or "exec(" in lower:
        flags.append("dynamic-eval")
    if "shell=true" in lower:
        flags.append("shell-injection-risk")
    if "sk-" in lower or "api_key" in lower:
        flags.append("secret-exposure")
    status = f"flags={','.join(flags)}" if flags else "clean"
    return f"[specialist:code_audit] {status}"


def _skill_verify_math(prompt: str, metadata: dict[str, Any]) -> str:
    del metadata
    return f"[specialist:verify_math] Checked claim: {prompt[:120]}"


class A2AService:
    """In-process A2A specialist service backed by CheckpointStore."""

    def __init__(
        self,
        store: CheckpointStore,
        card: AgentCard,
        skills: dict[str, SkillFn] | None = None,
    ) -> None:
        self.store = store
        self.card = card
        self._skills: dict[str, SkillFn] = dict(skills or {})

    def register_skill(self, skill_id: str, description: str, fn: SkillFn) -> None:
        self._skills[skill_id] = fn
        if not any(s.id == skill_id for s in self.card.skills):
            self.card.skills.append(AgentSkill(id=skill_id, name=skill_id, description=description))

    def get_card(self) -> AgentCard:
        return self.card

    def submit_task(self, request: A2ATaskRequest) -> A2ATask:
        # shortcut: synchronous in-process placeholder skills; move to async worker queue for
        # long-running remote tasks & true mid-flight cancellation.
        now = time.time()
        task = A2ATask(
            task_id=request.task_id or f"a2a-{uuid.uuid4().hex[:10]}",
            skill=request.skill,
            prompt=request.prompt,
            state="submitted",
            created_at=now,
            updated_at=now,
        )
        self.store.save_a2a_task(task)

        task.state = "working"
        task.updated_at = time.time()
        self.store.save_a2a_task(task)

        fn = self._skills.get(request.skill)
        if fn is None:
            task.state = "failed"
            task.error = f"Unknown A2A skill: {request.skill!r}"
            task.updated_at = time.time()
            self.store.save_a2a_task(task)
            return task

        try:
            task.artifact = fn(request.prompt, request.metadata)
            task.state = "completed"
        except Exception as exc:
            task.state = "failed"
            task.error = str(exc)
        task.updated_at = time.time()
        self.store.save_a2a_task(task)
        return task

    def get_task(self, task_id: str) -> A2ATask | None:
        return self.store.get_a2a_task(task_id)

    def cancel_task(self, task_id: str) -> A2ATask | None:
        task = self.store.get_a2a_task(task_id)
        if task is None:
            return None
        if task.state in {"submitted", "working"}:
            task.state = "canceled"
            task.updated_at = time.time()
            self.store.save_a2a_task(task)
        return task


def build_default_a2a_service(
    store: CheckpointStore, *, base_url: str = "http://127.0.0.1:8787"
) -> A2AService:
    """Create the default A2A specialist service with 3 built-in placeholder demo skills."""
    card = AgentCard(
        name="aegis-specialist",
        description="A2A specialist agent for evidence synthesis, code audits, and checks.",
        version="0.2.0",
        url=base_url,
        skills=[
            AgentSkill(
                id="summarize_evidence",
                name="Summarize Evidence",
                description="Condense retrieved context chunks (deterministic demo skill).",
            ),
            AgentSkill(
                id="code_audit",
                name="Code Audit",
                description="Flag obvious unsafe patterns (eval, shell=True, secret leaks).",
            ),
            AgentSkill(
                id="verify_math",
                name="Verify Math",
                description="Echo sanity-check placeholder for protocol lifecycle testing.",
            ),
        ],
    )
    return A2AService(
        store,
        card,
        skills={
            "summarize_evidence": _skill_summarize,
            "code_audit": _skill_code_audit,
            "verify_math": _skill_verify_math,
        },
    )


class A2AClient:
    """Async HTTP client talking to any A2A-compatible endpoint (or ASGITransport)."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient()

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    async def get_card(self) -> AgentCard:
        resp = await self._client.get(
            f"{self.base_url}/.well-known/agent.json", headers=self._headers()
        )
        resp.raise_for_status()
        return AgentCard.model_validate(resp.json())

    async def submit_task(self, request: A2ATaskRequest) -> A2ATask:
        resp = await self._client.post(
            f"{self.base_url}/a2a/tasks",
            json=request.model_dump(exclude_none=True),
            headers=self._headers(),
        )
        resp.raise_for_status()
        return A2ATask.model_validate(resp.json())

    async def get_task(self, task_id: str) -> A2ATask:
        resp = await self._client.get(
            f"{self.base_url}/a2a/tasks/{task_id}", headers=self._headers()
        )
        resp.raise_for_status()
        return A2ATask.model_validate(resp.json())

    async def cancel_task(self, task_id: str) -> A2ATask:
        resp = await self._client.post(
            f"{self.base_url}/a2a/tasks/{task_id}/cancel", headers=self._headers()
        )
        resp.raise_for_status()
        return A2ATask.model_validate(resp.json())

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class LocalA2ADelegate:
    """In-process AgentDelegate wrapper around A2AService."""

    def __init__(self, service: A2AService) -> None:
        self.service = service

    async def submit_task(self, request: A2ATaskRequest) -> A2ATask:
        return self.service.submit_task(request)


class RemoteA2ADelegate:
    """HTTP AgentDelegate forwarding tasks to a remote A2A agent via A2AClient."""

    def __init__(self, client: A2AClient) -> None:
        self.client = client

    async def submit_task(self, request: A2ATaskRequest) -> A2ATask:
        return await self.client.submit_task(request)
