"""Atomic SQLite checkpoint store with foreign keys, replay bounds, and accurate traceval."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from types import TracebackType
from typing import Any

from aegis_harness.models import A2ATask, AgentRun, PendingApproval, StepEvent


class CheckpointStore:
    """Persistent WAL-mode SQLite store with atomic state+event transactions."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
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
                event_kind TEXT NOT NULL DEFAULT 'tool_exec',
                action_type TEXT NOT NULL,
                target TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                output TEXT NOT NULL,
                error TEXT,
                idempotency_key TEXT NOT NULL DEFAULT '',
                tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                latency_ms REAL NOT NULL,
                timestamp REAL NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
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
        # Ensure older v0.1.0 DB files get the new columns cleanly if reopened.
        # shortcut: minimal column check; add Alembic/migration versioning for multi-node schema.
        cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(events)").fetchall()}
        if "event_kind" not in cols:
            self._conn.execute(
                "ALTER TABLE events ADD COLUMN event_kind TEXT NOT NULL DEFAULT 'tool_exec'"
            )
        if "idempotency_key" not in cols:
            self._conn.execute(
                "ALTER TABLE events ADD COLUMN idempotency_key TEXT NOT NULL DEFAULT ''"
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

    def _upsert_run_sql(self, run: AgentRun) -> None:
        approval_json = (
            json.dumps(run.pending_approval.model_dump(), ensure_ascii=False)
            if run.pending_approval is not None
            else None
        )
        # Use ON CONFLICT DO UPDATE (never INSERT OR REPLACE) so FK ON DELETE CASCADE
        # never wipes historical events for this run_id.
        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, task_id, prompt, status, current_step, max_steps, budget_usd,
                spent_usd, total_tokens, final_answer, citations_json, error,
                parent_run_id, forked_from_step, pending_approval_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                task_id=excluded.task_id,
                prompt=excluded.prompt,
                status=excluded.status,
                current_step=excluded.current_step,
                max_steps=excluded.max_steps,
                budget_usd=excluded.budget_usd,
                spent_usd=excluded.spent_usd,
                total_tokens=excluded.total_tokens,
                final_answer=excluded.final_answer,
                citations_json=excluded.citations_json,
                error=excluded.error,
                parent_run_id=excluded.parent_run_id,
                forked_from_step=excluded.forked_from_step,
                pending_approval_json=excluded.pending_approval_json,
                updated_at=unixepoch('now')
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

    def _insert_event_sql(self, run_id: str, event: StepEvent) -> None:
        self._conn.execute(
            """
            INSERT INTO events (
                run_id, step_index, state, event_kind, action_type, target,
                arguments_json, output, error, idempotency_key, tokens,
                cost_usd, latency_ms, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                event.step_index,
                event.state,
                event.event_kind,
                event.action_type,
                event.target,
                json.dumps(event.arguments, ensure_ascii=False),
                event.output,
                event.error,
                event.idempotency_key,
                event.tokens,
                event.cost_usd,
                event.latency_ms,
                event.timestamp,
            ),
        )

    def commit_step(self, run: AgentRun, event: StepEvent | None = None) -> None:
        """Atomically persist run snapshot and optional event inside one SQLite transaction."""
        with self._conn:
            self._upsert_run_sql(run)
            if event is not None:
                self._insert_event_sql(run.run_id, event)
        if event is not None:
            run.events.append(event)

    def save_run(self, run: AgentRun) -> None:
        """Persist run state snapshot atomically."""
        with self._conn:
            self._upsert_run_sql(run)

    def append_event(self, run_id: str, event: StepEvent) -> None:
        """Append one immutable step transition event."""
        with self._conn:
            self._insert_event_sql(run_id, event)

    def _row_to_event(self, row: sqlite3.Row) -> StepEvent:
        return StepEvent(
            step_index=int(row["step_index"]),
            state=row["state"],
            event_kind=row["event_kind"],
            action_type=row["action_type"],
            target=str(row["target"]),
            arguments=json.loads(str(row["arguments_json"])),
            output=str(row["output"]),
            error=None if row["error"] is None else str(row["error"]),
            idempotency_key=str(row["idempotency_key"]),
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
        """Clone events < from_step atomically into a new run; validates 0 <= from_step <= max."""
        source = self.get_run(source_run_id)
        if source is None:
            raise KeyError(f"Unknown run_id: {source_run_id!r}")
        max_step = max((e.step_index for e in source.events), default=-1) + 1
        if from_step < 0 or from_step > max_step:
            raise ValueError(
                f"from_step={from_step} out of bounds for run {source_run_id!r} "
                f"(valid range: 0..{max_step})."
            )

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
        with self._conn:
            self._upsert_run_sql(forked)
            for ev in kept_events:
                self._insert_event_sql(forked.run_id, ev)
        return forked

    def save_a2a_task(self, task: A2ATask) -> None:
        with self._conn:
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
        """Export only actual tool_exec events into traceval AgentTrajectory format."""
        steps: list[dict[str, Any]] = []
        total_latency = 0.0
        for ev in run.events:
            total_latency += ev.latency_ms
            if ev.event_kind != "tool_exec" or ev.action_type == "finish":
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
