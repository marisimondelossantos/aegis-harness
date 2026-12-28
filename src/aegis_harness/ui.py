"""Hardened FastAPI app with pure-ASGI auth-before-body, streaming 413 cap, and headers."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
from collections.abc import AsyncIterator, MutableMapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from aegis_harness.a2a import build_default_a2a_service
from aegis_harness.hitl import HITLPolicy
from aegis_harness.mcp_bridge import MCPBridge
from aegis_harness.models import A2ATaskRequest, CostPolicy, ReconciliationResolution, ReplayMode
from aegis_harness.runner import AgentHarness, Planner
from aegis_harness.state import CheckpointStore

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_PROTECTED_PREFIXES = ("/api/", "/a2a/")
_SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (
        b"content-security-policy",
        b"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'",
    ),
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
]


class StartRunBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    task_id: str | None = Field(default=None, max_length=120)


class ApprovalBody(BaseModel):
    approve: bool
    note: str = Field(default="", max_length=1000)


class ReconcileBody(BaseModel):
    resolution: ReconciliationResolution
    observed_output: str = Field(default="", max_length=16_000)
    note: str = Field(default="", max_length=1000)


class ReplayBody(BaseModel):
    from_step: int = Field(ge=0)
    mode: ReplayMode = "recorded"


def _header_value(headers: list[tuple[bytes, bytes]], name: bytes) -> bytes | None:
    target = name.lower()
    for k, v in headers:
        if k.lower() == target:
            return v
    return None


async def _send_json(
    send: Any, status_code: int, payload: dict[str, Any]
) -> None:
    body = json.dumps(payload).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        *_SECURITY_HEADERS,
    ]
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class _SecurityASGIMiddleware:
    """Pure ASGI middleware: auth BEFORE body read, streaming size cap, and security headers."""

    def __init__(self, app: Any, *, api_key: str | None, max_body_bytes: int) -> None:
        self.app = app
        self.api_key = api_key
        self.max_body_bytes = max_body_bytes

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Any,
        send: Any,
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])

        # 1. Authenticate protected routes BEFORE reading any request body bytes.
        if self.api_key and path.startswith(_PROTECTED_PREFIXES):
            raw_auth = _header_value(headers, b"authorization") or b""
            expected = f"Bearer {self.api_key}".encode()
            if not hmac.compare_digest(raw_auth, expected):
                await _send_json(send, 401, {"error": "Missing or invalid Bearer token."})
                return

        # 2. Enforce declared Content-Length up front.
        raw_len = _header_value(headers, b"content-length")
        if raw_len is not None:
            try:
                if int(raw_len.decode("ascii")) > self.max_body_bytes:
                    await _send_json(
                        send,
                        413,
                        {"error": f"Request body exceeds {self.max_body_bytes} bytes limit."},
                    )
                    return
            except ValueError:
                await _send_json(send, 400, {"error": "Invalid Content-Length header."})
                return

        # 3. Stream-limit chunked / undeclared request bodies while receiving.
        method = str(scope.get("method", "GET")).upper()
        if method in {"POST", "PUT", "PATCH"}:
            chunks: list[dict[str, Any]] = []
            total = 0
            while True:
                msg = await receive()
                if msg.get("type") != "http.request":
                    chunks.append(msg)
                    break
                data = bytes(msg.get("body") or b"")
                total += len(data)
                if total > self.max_body_bytes:
                    await _send_json(
                        send,
                        413,
                        {"error": f"Request body exceeds {self.max_body_bytes} bytes limit."},
                    )
                    return
                chunks.append(msg)
                if not msg.get("more_body", False):
                    break

            idx = 0

            async def _replay_receive() -> dict[str, Any]:
                nonlocal idx
                if idx < len(chunks):
                    item = chunks[idx]
                    idx += 1
                    return item
                return {"type": "http.disconnect"}

            receive_fn = _replay_receive
        else:
            receive_fn = receive

        async def _send_with_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                existing = list(message.get("headers") or [])
                existing.extend(_SECURITY_HEADERS)
                message = {**message, "headers": existing}
            await send(message)

        await self.app(scope, receive_fn, _send_with_headers)


def create_app(
    *,
    db_path: Path | str = ":memory:",
    planner: Planner | None = None,
    hitl_policy: HITLPolicy | None = None,
    cost_policy: CostPolicy | None = None,
    api_key: str | None = None,
    max_body_bytes: int = 65_536,
    allow_unsafe_subprocess: bool = False,
    seed_demo: bool = False,
) -> FastAPI:
    """Create FastAPI app hosting A2A routes, Harness API, and offline Observatory UI."""
    raw_key = api_key if api_key is not None else os.getenv("AEGIS_API_KEY")
    resolved_key = raw_key.strip() if raw_key and raw_key.strip() else None

    store = CheckpointStore(db_path)
    a2a = build_default_a2a_service(store)
    mcp = MCPBridge(allowlist={"context_search"})
    harness = AgentHarness(
        store,
        planner=planner,
        mcp_bridge=mcp,
        a2a_service=a2a,
        hitl_policy=hitl_policy,
        cost_policy=cost_policy,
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

    app = FastAPI(title="aegis-harness", version="0.4.0", lifespan=lifespan)
    app.add_middleware(
        _SecurityASGIMiddleware,
        api_key=resolved_key,
        max_body_bytes=max_body_bytes,
    )
    app.state.store = store
    app.state.harness = harness
    app.state.a2a = a2a

    # ---- A2A Protocol Endpoints ----
    @app.get("/.well-known/agent.json")
    async def agent_card() -> dict[str, Any]:
        return a2a.get_card().model_dump()

    @app.post("/a2a/tasks")
    async def create_a2a_task(body: A2ATaskRequest) -> dict[str, Any]:
        try:
            task = await asyncio.to_thread(a2a.submit_task, body)
            return task.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/a2a/tasks/{task_id}")
    async def get_a2a_task(task_id: str) -> dict[str, Any]:
        task = a2a.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="A2A task not found")
        return task.model_dump()

    @app.post("/a2a/tasks/{task_id}/cancel")
    async def cancel_a2a_task(task_id: str) -> dict[str, Any]:
        try:
            task = a2a.cancel_task(task_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(status_code=404, detail="A2A task not found")
        return task.model_dump()

    # ---- Harness & Observatory API ----
    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok"}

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
        existing = store.get_run(run_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if existing.status != "HITL_WAIT" or existing.pending_approval is None:
            raise HTTPException(
                status_code=409,
                detail=f"Run {run_id!r} is not awaiting approval (status={existing.status}).",
            )
        try:
            run = await harness.resume_run(
                run_id, approve=body.approve, reviewer_note=body.note
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return run.model_dump()

    @app.post("/api/runs/{run_id}/reconcile")
    async def reconcile_run(run_id: str, body: ReconcileBody) -> dict[str, Any]:
        try:
            run = await harness.reconcile_run(
                run_id,
                resolution=body.resolution,
                observed_output=body.observed_output,
                reviewer_note=body.note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return run.model_dump()

    @app.post("/api/runs/{run_id}/replay")
    async def replay_run(run_id: str, body: ReplayBody) -> dict[str, Any]:
        try:
            run = await harness.replay_from_step(run_id, body.from_step, mode=body.mode)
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
