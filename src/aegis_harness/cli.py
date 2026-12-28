"""Command-line interface for aegis-harness."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import uvicorn

from aegis_harness.a2a import build_default_a2a_service
from aegis_harness.runner import AgentHarness
from aegis_harness.state import CheckpointStore
from aegis_harness.ui import create_app


async def _run_demo_async() -> dict[str, Any]:
    with CheckpointStore(":memory:") as store:
        a2a = build_default_a2a_service(store)
        harness = AgentHarness(store, a2a_service=a2a)

        paused = await harness.start_run(
            "Verify contextkit token savings and enforce sandbox policy",
            task_id="demo-01",
            auto_approve=False,
        )
        paused_status = paused.status
        paused_reason = paused.pending_approval.reason if paused.pending_approval else ""

        completed = await harness.resume_run(
            paused.run_id, approve=True, reviewer_note="approved in demo"
        )
        replayed = await harness.replay_from_step(
            completed.run_id, from_step=1, auto_approve=True
        )
        with tempfile.TemporaryDirectory() as tmp:
            tv_path = Path(tmp) / "aegis_traces.jsonl"
            exported = store.export_traceval_jsonl([completed.run_id, replayed.run_id], tv_path)

        return {
            "primary_run_id": completed.run_id,
            "paused_status": paused_status,
            "paused_reason": paused_reason,
            "final_status": completed.status,
            "steps_executed": len(completed.events),
            "spent_usd": completed.spent_usd,
            "citations": completed.citations,
            "replay_run_id": replayed.run_id,
            "replay_parent_id": replayed.parent_run_id,
            "replay_forked_from_step": replayed.forked_from_step,
            "replay_status": replayed.status,
            "a2a_tasks_recorded": len(store.list_a2a_tasks()),
            "traceval_exported": exported,
            "sandbox_backend": next(
                (e.output.split("]")[0].lstrip("[") for e in completed.events
                 if e.action_type == "sandbox" and e.state == "ACT"),
                "none",
            ),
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        summary = asyncio.run(_run_demo_async())
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print("### aegis-harness Demo Summary\n")
            for k, v in summary.items():
                print(f"- **{k}:** `{v}`")
        return 0

    if args.command == "ui":
        app = create_app(db_path=args.db, seed_demo=True)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
