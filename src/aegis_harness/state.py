"""SQLite durable checkpoint store supporting crash resume, replay forks, and traceval export."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from types import TracebackType
from typing import Any

from aegis_harness.models import A2ATask, AgentRun, PendingApproval, StepEvent


class CheckpointStore:
    """Persistent WAL-mode SQLite store for agent runs, step events, and A2A tasks."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                prompt TEXT NOT NULL,
                status TEXT NOT NULL,
                current_step INTEGER NOT NULL,
                max_steps INTEGER NOT NULL,
                budget_usd REAL NOT NULL,
                spent_usd REAL NOT NULL,
                total_tokens INTEGER NOT NULL,
                final_answer TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                error TEXT,
                parent_run_id TEXT,
                forked_from_step INTEGER,
                pending_approval_json TEXT,
                updated_at REAL NOT NULL DEFAULT (unixepoch('now'))
            );
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step_index INTEGER NOT NULL,
                state TEXT NOT NULL,
                action_type TEXT NOT NULL,
                target TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                output TEXT NOT NULL,
                error TEXT,
                tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                latency_ms REAL NOT NULL,
                timestamp REAL NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );
            CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, step_index);
            CREATE TABLE IF NOT EXISTS a2a_tasks (
                task_id TEXT PRIMARY KEY,
                skill TEXT NOT NULL,
                prompt TEXT NOT NULL,
                state TEXT NOT NULL,
                artifact TEXT NOT NULL,
                error TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> CheckpointStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def save_run(self, run: AgentRun) -> None:
        """Upsert run state snapshot without mutating historical event rows."""
        approval_json = (
            json.dumps(run.pending_approval.model_dump(), ensure_ascii=False)
            if run.pending_approval is not None
            else None
        )
        self._conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, task_id, prompt, status, current_step, max_steps, budget_usd,
                spent_usd, total_tokens, final_answer, citations_json, error,
                parent_run_id, forked_from_step, pending_approval_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run.run_id,
                run.task_id,
                run.prompt,
                run.status,
                run.current_step,
                run.max_steps,
                run.budget_usd,
                run.spent_usd,
                run.total_tokens,
                run.final_answer,
                json.dumps(run.citations, ensure_ascii=False),
                run.error,
                run.parent_run_id,
                run.forked_from_step,
                approval_json,
            ),
        )
        self._conn.commit()

    def append_event(self, run_id: str, event: StepEvent) -> None:
        """Append one immutable step transition event."""
        self._conn.execute(
            """
            INSERT INTO events (
                run_id, step_index, state, action_type, target, arguments_json,
                output, error, tokens, cost_usd, latency_ms, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                event.step_index,
                event.state,
                event.action_type,
                event.target,
                json.dumps(event.arguments, ensure_ascii=False),
                event.output,
                event.error,
                event.tokens,
                event.cost_usd,
                event.latency_ms,
                event.timestamp,
            ),
        )
        self._conn.commit()

    def _row_to_event(self, row: sqlite3.Row) -> StepEvent:
        return StepEvent(
            step_index=int(row["step_index"]),
            state=row["state"],
            action_type=row["action_type"],
            target=str(row["target"]),
            arguments=json.loads(str(row["arguments_json"])),
            output=str(row["output"]),
            error=None if row["error"] is None else str(row["error"]),
            tokens=int(row["tokens"]),
            cost_usd=float(row["cost_usd"]),
            latency_ms=float(row["latency_ms"]),
            timestamp=float(row["timestamp"]),
        )

    def _row_to_run(self, row: sqlite3.Row, *, include_events: bool = True) -> AgentRun:
        approval_raw = row["pending_approval_json"]
        approval = (
            PendingApproval.model_validate_json(str(approval_raw))
            if approval_raw is not None
            else None
        )
        events: list[StepEvent] = []
        if include_events:
            ev_rows = self._conn.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY id ASC",
                (str(row["run_id"]),),
            ).fetchall()
            events = [self._row_to_event(r) for r in ev_rows]
        return AgentRun(
            run_id=str(row["run_id"]),
            task_id=str(row["task_id"]),
            prompt=str(row["prompt"]),
            status=row["status"],
            current_step=int(row["current_step"]),
            max_steps=int(row["max_steps"]),
            budget_usd=float(row["budget_usd"]),
            spent_usd=float(row["spent_usd"]),
            total_tokens=int(row["total_tokens"]),
            final_answer=str(row["final_answer"]),
            citations=json.loads(str(row["citations_json"])),
            error=None if row["error"] is None else str(row["error"]),
            parent_run_id=None if row["parent_run_id"] is None else str(row["parent_run_id"]),
            forked_from_step=(
                None if row["forked_from_step"] is None else int(row["forked_from_step"])
            ),
            pending_approval=approval,
            events=events,
        )

    def get_run(self, run_id: str) -> AgentRun | None:
        """Load a run snapshot with its full ordered event timeline."""
        row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return None if row is None else self._row_to_run(row, include_events=True)

    def list_runs(self, *, limit: int = 50) -> list[AgentRun]:
        """List recent runs ordered newest first."""
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_run(r, include_events=True) for r in rows]

    def fork_run(self, source_run_id: str, from_step: int) -> AgentRun:
        """Clone events < from_step into a new run ready for deterministic time-travel replay."""
        if from_step < 0:
            raise ValueError("from_step must be >= 0.")
        source = self.get_run(source_run_id)
        if source is None:
            raise KeyError(f"Unknown run_id: {source_run_id!r}")

        kept_events = [e for e in source.events if e.step_index < from_step]
        spent = round(sum(e.cost_usd for e in kept_events), 6)
        tokens = sum(e.tokens for e in kept_events)
        forked = AgentRun(
            run_id=f"run-{uuid.uuid4().hex[:10]}",
            task_id=source.task_id,
            prompt=source.prompt,
            status="PLAN",
            current_step=from_step,
            max_steps=source.max_steps,
            budget_usd=source.budget_usd,
            spent_usd=spent,
            total_tokens=tokens,
            parent_run_id=source.run_id,
            forked_from_step=from_step,
            events=kept_events,
        )
        self.save_run(forked)
        for ev in kept_events:
            self.append_event(forked.run_id, ev)
        return forked

    def save_a2a_task(self, task: A2ATask) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO a2a_tasks
                (task_id, skill, prompt, state, artifact, error, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task.task_id,
                task.skill,
                task.prompt,
                task.state,
                task.artifact,
                task.error,
                task.created_at,
                task.updated_at,
            ),
        )
        self._conn.commit()

    def get_a2a_task(self, task_id: str) -> A2ATask | None:
        row = self._conn.execute(
            "SELECT * FROM a2a_tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        if row is None:
            return None
        return A2ATask(
            task_id=str(row["task_id"]),
            skill=str(row["skill"]),
            prompt=str(row["prompt"]),
            state=row["state"],
            artifact=str(row["artifact"]),
            error=None if row["error"] is None else str(row["error"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def list_a2a_tasks(self, *, limit: int = 50) -> list[A2ATask]:
        rows = self._conn.execute(
            "SELECT * FROM a2a_tasks ORDER BY rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            A2ATask(
                task_id=str(r["task_id"]),
                skill=str(r["skill"]),
                prompt=str(r["prompt"]),
                state=r["state"],
                artifact=str(r["artifact"]),
                error=None if r["error"] is None else str(r["error"]),
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    @staticmethod
    def to_traceval_dict(run: AgentRun) -> dict[str, Any]:
        """Convert an AgentRun into a traceval-compatible AgentTrajectory JSON object."""
        steps: list[dict[str, Any]] = []
        total_latency = 0.0
        for ev in run.events:
            total_latency += ev.latency_ms
            if ev.action_type == "finish":
                continue
            steps.append(
                {
                    "step_index": ev.step_index,
                    "thought": f"{ev.state}:{ev.action_type}:{ev.target}",
                    "tool_calls": [
                        {
                            "name": (
                                f"{ev.action_type}:{ev.target}" if ev.target else ev.action_type
                            ),
                            "arguments": ev.arguments,
                            "output": ev.output,
                            "error": ev.error,
                            "latency_ms": ev.latency_ms,
                        }
                    ],
                    "prompt_tokens": ev.tokens,
                    "completion_tokens": 0,
                    "latency_ms": ev.latency_ms,
                }
            )
        return {
            "trace_id": run.run_id,
            "task_id": run.task_id,
            "prompt": run.prompt,
            "steps": steps,
            "final_answer": run.final_answer,
            "citations": run.citations,
            "abstained": run.status == "FAILED",
            "total_tokens": run.total_tokens,
            "total_cost_usd": round(run.spent_usd, 6),
            "total_latency_ms": round(total_latency, 2),
            "metadata": {
                "status": run.status,
                "parent_run_id": run.parent_run_id,
                "forked_from_step": run.forked_from_step,
            },
        }

    def export_traceval_jsonl(self, run_ids: list[str], output_path: Path | str) -> int:
        """Write selected runs as traceval-compatible JSONL."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with out.open("w", encoding="utf-8") as handle:
            for run_id in run_ids:
                run = self.get_run(run_id)
                if run is None:
                    continue
                handle.write(json.dumps(self.to_traceval_dict(run), ensure_ascii=False) + "\n")
                written += 1
        return written
