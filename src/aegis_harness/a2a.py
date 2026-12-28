"""A2A discovery card, conflict-safe task service, escaped client, and async polling delegate."""

from __future__ import annotations

import asyncio
import time
import urllib.parse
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
    return f"[specialist:summarize_evidence] Demo summary: {condensed}"


def _skill_code_audit(prompt: str, metadata: dict[str, Any]) -> str:
    del metadata
    flags: list[str] = []
    lower = prompt.lower()
    if "eval(" in lower or "exec(" in lower or "eval (" in lower:
        flags.append("dynamic-eval")
    if "shell=true" in lower or "shell = true" in lower:
        flags.append("shell-injection-risk")
    if "sk-" in lower or "api_key" in lower:
        flags.append("secret-exposure")
    status = f"flags={','.join(flags)}" if flags else "clean"
    return f"[specialist:code_audit] {status}"


def _skill_verify_math(prompt: str, metadata: dict[str, Any]) -> str:
    del metadata
    return f"[specialist:verify_math] Placeholder check: {prompt[:120]}"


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
        for skill in self.card.skills:
            if skill.id == skill_id:
                skill.description = description
                return
        self.card.skills.append(AgentSkill(id=skill_id, name=skill_id, description=description))

    def get_card(self) -> AgentCard:
        return self.card

    def submit_task(self, request: A2ATaskRequest) -> A2ATask:
        # Atomic INSERT prevents concurrent duplicate task_id races from overwriting records.
        now = time.time()
        task = A2ATask(
            task_id=request.task_id or f"a2a-{uuid.uuid4().hex[:10]}",
            skill=request.skill,
            prompt=request.prompt,
            state="submitted",
            created_at=now,
            updated_at=now,
        )
        self.store.create_a2a_task(task)

        working = self.store.transition_a2a_task(
            task.task_id, expected_states=("submitted",), new_state="working"
        )
        if working is None:
            current = self.store.get_a2a_task(task.task_id)
            return current if current is not None else task

        fn = self._skills.get(request.skill)
        if fn is None:
            failed = self.store.transition_a2a_task(
                task.task_id,
                expected_states=("working",),
                new_state="failed",
                error=f"Unknown A2A skill: {request.skill!r}",
            )
            current = failed if failed is not None else self.store.get_a2a_task(task.task_id)
            return current if current is not None else working

        try:
            artifact = fn(request.prompt, request.metadata)
            finished = self.store.transition_a2a_task(
                task.task_id,
                expected_states=("working",),
                new_state="completed",
                artifact=artifact,
            )
        except Exception as exc:
            finished = self.store.transition_a2a_task(
                task.task_id,
                expected_states=("working",),
                new_state="failed",
                error=str(exc),
            )
        if finished is not None:
            return finished
        current = self.store.get_a2a_task(task.task_id)
        return current if current is not None else working

    def get_task(self, task_id: str) -> A2ATask | None:
        return self.store.get_a2a_task(task_id)

    def cancel_task(self, task_id: str) -> A2ATask | None:
        canceled = self.store.transition_a2a_task(
            task_id, expected_states=("submitted", "working"), new_state="canceled"
        )
        if canceled is not None:
            return canceled
        task = self.store.get_a2a_task(task_id)
        if task is None:
            return None
        raise ValueError(f"Cannot cancel A2A task in terminal state {task.state!r}.")


def build_default_a2a_service(
    store: CheckpointStore, *, base_url: str = "http://127.0.0.1:8787"
) -> A2AService:
    """Create the default A2A specialist service with 3 built-in placeholder demo skills."""
    card = AgentCard(
        name="aegis-specialist",
        description="A2A specialist agent for evidence synthesis, code audits, and checks.",
        version="0.4.0",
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
    """Async HTTP client talking to any A2A-compatible endpoint with escaped task paths."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_seconds)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def get_card(self) -> AgentCard:
        resp = await self._client.get(
            f"{self.base_url}/.well-known/agent.json",
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return AgentCard.model_validate(resp.json())

    async def submit_task(self, request: A2ATaskRequest) -> A2ATask:
        resp = await self._client.post(
            f"{self.base_url}/a2a/tasks",
            json=request.model_dump(exclude_none=True),
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return A2ATask.model_validate(resp.json())

    async def get_task(self, task_id: str) -> A2ATask:
        safe_id = urllib.parse.quote(task_id, safe="")
        resp = await self._client.get(
            f"{self.base_url}/a2a/tasks/{safe_id}",
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return A2ATask.model_validate(resp.json())

    async def cancel_task(self, task_id: str) -> A2ATask:
        safe_id = urllib.parse.quote(task_id, safe="")
        resp = await self._client.post(
            f"{self.base_url}/a2a/tasks/{safe_id}/cancel",
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return A2ATask.model_validate(resp.json())

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class LocalA2ADelegate:
    """Thread-offloaded in-process AgentDelegate wrapper around A2AService."""

    def __init__(self, service: A2AService) -> None:
        self.service = service

    async def submit_task(self, request: A2ATaskRequest) -> A2ATask:
        return await asyncio.to_thread(self.service.submit_task, request)


class RemoteA2ADelegate:
    """HTTP AgentDelegate polling submitted/working remote tasks until completion or deadline."""

    def __init__(
        self,
        client: A2AClient,
        *,
        poll_interval_s: float = 0.05,
        deadline_seconds: float = 10.0,
    ) -> None:
        self.client = client
        self.poll_interval_s = poll_interval_s
        self.deadline_seconds = deadline_seconds

    async def submit_task(self, request: A2ATaskRequest) -> A2ATask:
        task = await self.client.submit_task(request)
        deadline = time.monotonic() + self.deadline_seconds
        while task.state in {"submitted", "working"}:
            if time.monotonic() >= deadline:
                try:
                    await self.client.cancel_task(task.task_id)
                except Exception:
                    pass
                raise TimeoutError(
                    f"Remote A2A task {task.task_id!r} exceeded {self.deadline_seconds}s deadline."
                )
            await asyncio.sleep(self.poll_interval_s)
            task = await self.client.get_task(task.task_id)
        return task
