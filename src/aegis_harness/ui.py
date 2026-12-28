"""Hardened FastAPI backend with Bearer auth, request size caps, A2A, and Observatory UI."""

from __future__ import annotations

import hmac
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from aegis_harness.a2a import build_default_a2a_service
from aegis_harness.hitl import HITLPolicy
from aegis_harness.mcp_bridge import MCPBridge
from aegis_harness.models import A2ATaskRequest
from aegis_harness.runner import AgentHarness, Planner
from aegis_harness.state import CheckpointStore

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_PROTECTED_PREFIXES = ("/api/", "/a2a/")


class StartRunBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    task_id: str | None = Field(default=None, max_length=120)


class ApprovalBody(BaseModel):
    approve: bool
    note: str = Field(default="", max_length=1000)


class ReplayBody(BaseModel):
    from_step: int = Field(ge=0)


def create_app(
    *,
    db_path: Path | str = ":memory:",
    planner: Planner | None = None,
    hitl_policy: HITLPolicy | None = None,
    api_key: str | None = None,
    max_body_bytes: int = 65_536,
    allow_unsafe_subprocess: bool = False,
    seed_demo: bool = False,
) -> FastAPI:
    """Create FastAPI app hosting A2A routes, Harness API, and offline Observatory UI."""
    resolved_key = api_key if api_key is not None else os.getenv("AEGIS_API_KEY")
    store = CheckpointStore(db_path)
    a2a = build_default_a2a_service(store)
    mcp = MCPBridge(allowlist={"context_search"})
    harness = AgentHarness(
        store,
        planner=planner,
        mcp_bridge=mcp,
        a2a_service=a2a,
        hitl_policy=hitl_policy,
        allow_unsafe_subprocess=allow_unsafe_subprocess,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if seed_demo and not store.list_runs(limit=1):
            await harness.start_run(
                "Verify contextkit token savings and summarize policy",
                task_id="seed-demo",
            )
        yield
        store.close()

    app = FastAPI(title="aegis-harness", version="0.2.0", lifespan=lifespan)
    app.state.store = store
    app.state.harness = harness
    app.state.a2a = a2a

    @app.middleware("http")
    async def security_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        # Enforce max request payload size before body parsing.
        content_len = request.headers.get("content-length")
        if content_len and content_len.isdigit() and int(content_len) > max_body_bytes:
            return JSONResponse(
                status_code=413,
                content={"error": f"Request body exceeds {max_body_bytes} bytes limit."},
            )
        if request.method in {"POST", "PUT", "PATCH"}:
            body = await request.body()
            if len(body) > max_body_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"error": f"Request body exceeds {max_body_bytes} bytes limit."},
                )

        # Enforce constant-time Bearer token auth on API & A2A routes when api_key is configured.
        if resolved_key and request.url.path.startswith(_PROTECTED_PREFIXES):
            auth_header = request.headers.get("authorization", "")
            expected = f"Bearer {resolved_key}"
            if not hmac.compare_digest(auth_header, expected):
                return JSONResponse(
                    status_code=401,
                    content={"error": "Missing or invalid Bearer token."},
                )

        return await call_next(request)

    # ---- A2A Protocol Endpoints ----
    @app.get("/.well-known/agent.json")
    async def agent_card() -> dict[str, Any]:
        return a2a.get_card().model_dump()

    @app.post("/a2a/tasks")
    async def create_a2a_task(body: A2ATaskRequest) -> dict[str, Any]:
        return a2a.submit_task(body).model_dump()

    @app.get("/a2a/tasks/{task_id}")
    async def get_a2a_task(task_id: str) -> dict[str, Any]:
        task = a2a.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="A2A task not found")
        return task.model_dump()

    @app.post("/a2a/tasks/{task_id}/cancel")
    async def cancel_a2a_task(task_id: str) -> dict[str, Any]:
        task = a2a.cancel_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="A2A task not found")
        return task.model_dump()

    # ---- Harness & Observatory API ----
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.2.0",
            "auth_enabled": bool(resolved_key),
            "runs": len(store.list_runs(limit=200)),
            "a2a_tasks": len(store.list_a2a_tasks(limit=200)),
        }

    @app.get("/api/runs")
    async def list_runs() -> list[dict[str, Any]]:
        return [r.model_dump() for r in store.list_runs(limit=50)]

    @app.post("/api/runs")
    async def start_run(body: StartRunBody) -> dict[str, Any]:
        run = await harness.start_run(body.prompt, task_id=body.task_id)
        return run.model_dump()

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return run.model_dump()

    @app.post("/api/runs/{run_id}/approve")
    async def approve_run(run_id: str, body: ApprovalBody) -> dict[str, Any]:
        try:
            run = await harness.resume_run(
                run_id, approve=body.approve, reviewer_note=body.note
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return run.model_dump()

    @app.post("/api/runs/{run_id}/replay")
    async def replay_run(run_id: str, body: ReplayBody) -> dict[str, Any]:
        try:
            run = await harness.replay_from_step(run_id, body.from_step)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return run.model_dump()

    @app.get("/api/runs/{run_id}/traceval")
    async def export_run_traceval(run_id: str) -> dict[str, Any]:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return CheckpointStore.to_traceval_dict(run)

    @app.get("/api/a2a/tasks")
    async def list_a2a_tasks() -> list[dict[str, Any]]:
        return [t.model_dump() for t in store.list_a2a_tasks(limit=50)]

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _STATIC_INDEX.read_text(encoding="utf-8")

    return app
