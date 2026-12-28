"""Command-line interface for aegis-harness with strict non-loopback auth guard."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import uvicorn

from aegis_harness.a2a import build_default_a2a_service
from aegis_harness.runner import AgentHarness
from aegis_harness.sandbox import SandboxExecutor
from aegis_harness.state import CheckpointStore
from aegis_harness.ui import create_app

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


async def _run_demo_async() -> dict[str, Any]:
    sbx = SandboxExecutor()
    docker_ok = sbx.docker_available()
    warning = (
        None
        if docker_ok
        else "Docker unavailable; demo ran with allow_unsafe_subprocess=True (dev-only)."
    )
    with CheckpointStore(":memory:") as store:
        a2a = build_default_a2a_service(store)
        harness = AgentHarness(
            store,
            a2a_service=a2a,
            sandbox=sbx,
            allow_unsafe_subprocess=not docker_ok,
        )

        paused = await harness.start_run(
            "Verify contextkit token savings and enforce sandbox policy",
            task_id="demo-01",
        )
        paused_status = paused.status
        paused_reason = paused.pending_approval.reason if paused.pending_approval else ""

        completed = await harness.resume_run(
            paused.run_id, approve=True, reviewer_note="approved in demo"
        )
        # 1. Recorded playback (zero side effects).
        recorded = await harness.replay_from_step(
            completed.run_id, from_step=0, mode="recorded"
        )
        # 2. Fork & re-run (honors HITLPolicy and pauses again at sandbox!).
        replayed_paused = await harness.replay_from_step(
            completed.run_id, from_step=1, mode="fork"
        )
        replayed_done = await harness.resume_run(
            replayed_paused.run_id, approve=True, reviewer_note="approved replay"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tv_path = Path(tmp) / "aegis_traces.jsonl"
            exported = store.export_traceval_jsonl(
                [completed.run_id, replayed_done.run_id], tv_path
            )
            first_tv = json.loads(tv_path.read_text(encoding="utf-8").splitlines()[0])

        return {
            "primary_run_id": completed.run_id,
            "paused_status": paused_status,
            "paused_reason": paused_reason,
            "final_status": completed.status,
            "events_recorded": len(completed.events),
            "traceval_tool_steps": len(first_tv["steps"]),
            "spent_usd": completed.spent_usd,
            "citations": completed.citations,
            "recorded_replay_id": recorded.run_id,
            "recorded_replay_spent_usd": recorded.spent_usd,
            "fork_replay_id": replayed_done.run_id,
            "fork_parent_id": replayed_done.parent_run_id,
            "fork_paused_status": replayed_paused.status,
            "fork_final_status": replayed_done.status,
            "a2a_tasks_recorded": len(store.list_a2a_tasks()),
            "traceval_exported": exported,
            "sandbox_backend": next(
                (
                    e.output.split("]")[0].lstrip("[")
                    for e in completed.events
                    if e.event_kind == "tool_exec" and e.action_type == "sandbox"
                ),
                "none",
            ),
            "sandbox_warning": warning,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aegis",
        description="Durable sandboxed MCP+A2A agent harness with HITL gates & Observatory UI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end MCP -> A2A -> HITL -> sandbox -> replay.")
    p_demo.add_argument("--json", action="store_true")

    p_ui = sub.add_parser("ui", help="Launch offline Trace & Replay Observatory UI.")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8787)
    p_ui.add_argument("--db", type=Path, default=Path(".aegis/harness.db"))
    p_ui.add_argument(
        "--allow-unsafe-subprocess",
        action="store_true",
        help="Dev-only: allow subprocess fallback when Docker daemon is unavailable.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        summary = asyncio.run(_run_demo_async())
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print("### aegis-harness v0.4.0 Demo Summary\n")
            for k, v in summary.items():
                print(f"- **{k}:** `{v}`")
        return 0

    if args.command == "ui":
        api_key = (os.getenv("AEGIS_API_KEY") or "").strip()
        if args.host not in _LOOPBACK_HOSTS and not api_key:
            print(
                f"ERROR: Refusing to bind non-loopback host {args.host!r} without "
                "non-empty AEGIS_API_KEY.",
                file=sys.stderr,
            )
            return 2
        app = create_app(
            db_path=args.db,
            seed_demo=True,
            allow_unsafe_subprocess=args.allow_unsafe_subprocess,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
