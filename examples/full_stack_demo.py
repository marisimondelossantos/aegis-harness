"""Live 4-repo plumbing integration: contextkit (MCP) + infergate (HTTP) + aegis + traceval."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn
from contextkit.embedder import HashEmbedder
from contextkit.store import ContextStore
from infergate.app import create_app as create_infergate_app
from infergate.embedder import HashEmbedder as GateHashEmbedder
from infergate.models import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    GatewayConfig,
    ProviderTarget,
    UsageStats,
)
from traceval.export import export_sft_jsonl
from traceval.runner import load_traces_jsonl, run_eval_suite
from traceval.schema import EvalCase

from aegis_harness.a2a import build_default_a2a_service
from aegis_harness.mcp_bridge import MCPBridge
from aegis_harness.models import AgentRun, PlannedAction
from aegis_harness.runner import AgentHarness, OpenAICompatPlanner
from aegis_harness.state import CheckpointStore


class _PlannerUpstream:
    """Deterministic UpstreamProvider serving PlannedAction JSON through infergate."""

    async def complete(
        self, target: ProviderTarget, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        del request
        action = {
            "action_type": "finish",
            "target": "",
            "arguments": {},
            "thought": "Synthesized via infergate gateway with contextkit citations.",
            "final_answer": (
                "RRF (k=60) fuses BM25 and vector retrieval under a strict token budget "
                "[ctx-rrf.md]."
            ),
            "citations": ["ctx-rrf.md"],
        }
        return ChatCompletionResponse(
            model=target.model,
            choices=[ChatChoice(message=ChatMessage(role="assistant", content=json.dumps(action)))],
            usage=UsageStats(prompt_tokens=64, completion_tokens=42, total_tokens=106),
        )

    async def aclose(self) -> None:
        return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FullStackPlanner:
    """Step 0 invokes registered contextkit MCP tool; Step 1 A2A; Step 2 infergate."""

    def __init__(self, *, infergate_url: str) -> None:
        self._remote = OpenAICompatPlanner(base_url=infergate_url, model="auto")

    async def next_action(self, run: AgentRun) -> PlannedAction:
        if run.current_step == 0:
            return PlannedAction(
                action_type="mcp",
                target="contextkit_assemble",
                arguments={"query": run.prompt, "max_tokens": 220},
                thought="Retrieve grounded context through AgentHarness + MCPBridge.",
            )
        if run.current_step == 1:
            return PlannedAction(
                action_type="a2a",
                target="summarize_evidence",
                arguments={"prompt": f"Summarize context for: {run.prompt}"},
                thought="Delegate evidence summary to A2A specialist.",
            )
        return await self._remote.next_action(run)


async def run_full_stack() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="aegis-fullstack-") as tmp:
        tmp_path = Path(tmp)
        ctx_db = tmp_path / "context.db"
        trace_file = tmp_path / "infergate_traces.jsonl"
        exported_jsonl = tmp_path / "aegis_traces.jsonl"
        sft_jsonl = tmp_path / "sft.jsonl"

        # 1. Seed real contextkit SQLite FTS5 + sqlite-vec store.
        emb = HashEmbedder()
        with ContextStore(ctx_db, dim=emb.dim) as cstore:
            cstore.upsert_document(
                "ctx-rrf.md",
                "# RRF Fusion\nReciprocal Rank Fusion merges BM25 and vector ranks with k=60.",
                emb,
            )
            cstore.add_memory("Always cite source filenames.", kind="semantic", priority=0.9)

        # 2. Boot real infergate FastAPI server on an ephemeral localhost port.
        port = _free_port()
        gate_app = create_infergate_app(
            GatewayConfig(cache_enabled=True, enable_pii_redaction=True),
            provider=_PlannerUpstream(),
            embedder=GateHashEmbedder(),
            cache_db=":memory:",
            trace_path=trace_file,
        )
        server = uvicorn.Server(
            uvicorn.Config(gate_app, host="127.0.0.1", port=port, log_level="error")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started, "infergate server failed to start"

        try:
            # 3. Call live contextkit MCP stdio inside AgentHarness via allowlisted MCPBridge.
            bridge = MCPBridge(allowlist={"contextkit_assemble"})
            assembled_tokens = 0

            def _mcp_wrapper(args: dict[str, Any]) -> str:
                nonlocal assembled_tokens
                raw = asyncio.run(
                    MCPBridge(
                        allowlist={"assemble_context"},
                        allowed_commands={sys.executable},
                    ).call_stdio_tool(
                        sys.executable,
                        [
                            "-m",
                            "contextkit.cli",
                            "--db",
                            str(ctx_db),
                            "--embedder",
                            "hash",
                            "serve-mcp",
                        ],
                        "assemble_context",
                        {"query": str(args["query"]), "max_tokens": int(args["max_tokens"])},
                    )
                )
                assembled_tokens = int(json.loads(raw)["used_tokens"])
                return raw

            bridge.register_tool("contextkit_assemble", _mcp_wrapper)
            planner = _FullStackPlanner(infergate_url=f"http://127.0.0.1:{port}/v1")

            with CheckpointStore(":memory:") as store:
                a2a = build_default_a2a_service(store)
                harness = AgentHarness(store, planner=planner, mcp_bridge=bridge, a2a_service=a2a)
                run = await harness.start_run(
                    "How does RRF fuse BM25 and vector ranks?",
                    task_id="fullstack-01",
                )
                assert run.status == "DONE", f"Expected DONE, got {run.status}: {run.error}"
                store.export_traceval_jsonl([run.run_id], exported_jsonl)
                a2a_count = len(store.list_a2a_tasks())

            gate_metrics = gate_app.state.telemetry.summary()
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)

        # 4. Grade exported trajectory with real traceval & export ChatML SFT.
        traces = load_traces_jsonl(exported_jsonl)
        cases = [
            EvalCase(
                task_id="fullstack-01",
                prompt="How does RRF fuse BM25 and vector ranks?",
                expected_tools=["mcp:contextkit_assemble", "a2a:summarize_evidence"],
                required_citations=["ctx-rrf.md"],
                expected_substrings=["k=60"],
            )
        ]
        report = run_eval_suite(cases, traces, suite_name="fullstack")
        sft_stats = export_sft_jsonl(traces, report, sft_jsonl, min_score=0.9)

        assert report.pass_rate == 1.0, f"traceval failed: {report.model_dump()}"
        assert sft_stats["exported"] == 1
        assert gate_metrics["completed_requests"] >= 1
        assert assembled_tokens > 0

        return {
            "contextkit_mcp_tokens": assembled_tokens,
            "infergate_completed_requests": gate_metrics["completed_requests"],
            "aegis_status": run.status,
            "aegis_a2a_tasks": a2a_count,
            "traceval_pass_rate": report.pass_rate,
            "traceval_avg_score": report.avg_score,
            "sft_exported": sft_stats["exported"],
        }


def main() -> int:
    summary = asyncio.run(run_full_stack())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
