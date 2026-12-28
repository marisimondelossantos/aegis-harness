"""Thread-safe atomic SQLite store with action intents, secret redaction, and replay modes."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any

from aegis_harness.models import (
    A2ATask,
    A2ATaskState,
    ActionIntent,
    AgentRun,
    EventKind,
    PendingApproval,
    PlannedAction,
    ReconciliationResolution,
    StepEvent,
)
from aegis_harness.redaction import redact_obj, redact_secrets

_SCHEMA_VERSION = 4


class CheckpointStore:
    """Thread-safe WAL-mode SQLite store with atomic step+intent transactions."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._conn = sqlite3.connect(
            str(db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA journal_mode = WAL;")
            with self._tx():
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_meta (
                        version INTEGER NOT NULL
                    )
                    """
                )
                self._conn.execute(
                    """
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
                    )
                    """
                )
                self._conn.execute(
                    """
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
                        prompt_tokens INTEGER NOT NULL DEFAULT 0,
                        completion_tokens INTEGER NOT NULL DEFAULT 0,
                        tokens INTEGER NOT NULL,
                        cost_usd REAL NOT NULL,
                        latency_ms REAL NOT NULL,
                        timestamp REAL NOT NULL,
                        FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                    )
                    """
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, step_index)"
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS action_intents (
                        intent_id TEXT PRIMARY KEY,
                        run_id TEXT NOT NULL,
                        step_index INTEGER NOT NULL,
                        action_json TEXT NOT NULL,
                        idempotency_key TEXT NOT NULL,
                        lifecycle TEXT NOT NULL,
                        requires_approval INTEGER NOT NULL DEFAULT 0,
                        reserved_cost_usd REAL NOT NULL,
                        output TEXT NOT NULL,
                        error TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                    )
                    """
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_intents_run "
                    "ON action_intents(run_id, step_index)"
                )
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS a2a_tasks (
                        task_id TEXT PRIMARY KEY,
                        skill TEXT NOT NULL,
                        prompt TEXT NOT NULL,
                        state TEXT NOT NULL,
                        artifact TEXT NOT NULL,
                        error TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
                # Safe additive column upgrades for older v0.1.0-v0.3.0 DB files.
                cols = {
                    str(r["name"])
                    for r in self._conn.execute("PRAGMA table_info(events)").fetchall()
                }
                for col_name, col_def in (
                    ("event_kind", "TEXT NOT NULL DEFAULT 'tool_exec'"),
                    ("idempotency_key", "TEXT NOT NULL DEFAULT ''"),
                    ("prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
                    ("completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
                ):
                    if col_name not in cols:
                        self._conn.execute(f"ALTER TABLE events ADD COLUMN {col_name} {col_def}")
                intent_cols = {
                    str(r["name"])
                    for r in self._conn.execute("PRAGMA table_info(action_intents)").fetchall()
                }
                if "requires_approval" not in intent_cols:
                    self._conn.execute(
                        "ALTER TABLE action_intents "
                        "ADD COLUMN requires_approval INTEGER NOT NULL DEFAULT 0"
                    )
                meta = self._conn.execute("SELECT version FROM schema_meta LIMIT 1").fetchone()
                if meta is None:
                    self._conn.execute(
                        "INSERT INTO schema_meta (version) VALUES (?)", (_SCHEMA_VERSION,)
                    )
                elif int(meta["version"]) < _SCHEMA_VERSION:
                    self._conn.execute("UPDATE schema_meta SET version = ?", (_SCHEMA_VERSION,))

    @contextmanager
    def _tx(self) -> Iterator[None]:
        """Re-entrant SQLite transaction using BEGIN IMMEDIATE for cross-process safety."""
        with self._lock:
            is_outer = self._tx_depth == 0
            if is_outer:
                self._conn.execute("BEGIN IMMEDIATE")
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                self._tx_depth -= 1
                if is_outer:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                self._tx_depth -= 1
                if is_outer:
                    self._conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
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
        approval_json: str | None = None
        if run.pending_approval is not None:
            safe_apr = redact_obj(run.pending_approval.model_dump())
            approval_json = json.dumps(safe_apr, ensure_ascii=False)
        # ON CONFLICT DO UPDATE (never INSERT OR REPLACE) avoids ON DELETE CASCADE wiping events.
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
                redact_secrets(run.prompt),
                run.status,
                run.current_step,
                run.max_steps,
                run.budget_usd,
                run.spent_usd,
                run.total_tokens,
                redact_secrets(run.final_answer),
                json.dumps(redact_obj(run.citations), ensure_ascii=False),
                None if run.error is None else redact_secrets(run.error),
                run.parent_run_id,
                run.forked_from_step,
                approval_json,
            ),
        )

    def _insert_event_sql(self, run_id: str, event: StepEvent) -> None:
        safe_args = redact_obj(event.arguments)
        safe_out = redact_secrets(event.output)
        safe_err = None if event.error is None else redact_secrets(event.error)
        self._conn.execute(
            """
            INSERT INTO events (
                run_id, step_index, state, event_kind, action_type, target,
                arguments_json, output, error, idempotency_key, prompt_tokens,
                completion_tokens, tokens, cost_usd, latency_ms, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                event.step_index,
                event.state,
                event.event_kind,
                event.action_type,
                event.target,
                json.dumps(safe_args, ensure_ascii=False),
                safe_out,
                safe_err,
                event.idempotency_key,
                event.prompt_tokens,
                event.completion_tokens,
                event.tokens,
                event.cost_usd,
                event.latency_ms,
                event.timestamp,
            ),
        )

    def _upsert_intent_sql(self, intent: ActionIntent) -> None:
        safe_action = redact_obj(intent.action.model_dump())
        self._conn.execute(
            """
            INSERT INTO action_intents (
                intent_id, run_id, step_index, action_json, idempotency_key,
                lifecycle, requires_approval, reserved_cost_usd, output, error,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(intent_id) DO UPDATE SET
                lifecycle=excluded.lifecycle,
                requires_approval=excluded.requires_approval,
                output=excluded.output,
                error=excluded.error,
                updated_at=excluded.updated_at
            """,
            (
                intent.intent_id,
                intent.run_id,
                intent.step_index,
                json.dumps(safe_action, ensure_ascii=False),
                intent.idempotency_key,
                intent.lifecycle,
                1 if intent.requires_approval else 0,
                intent.reserved_cost_usd,
                redact_secrets(intent.output),
                None if intent.error is None else redact_secrets(intent.error),
                intent.created_at,
                time.time(),
            ),
        )

    def commit_step(
        self,
        run: AgentRun,
        event: StepEvent | None = None,
        intent: ActionIntent | None = None,
    ) -> None:
        """Atomically persist run snapshot, optional event, and optional action intent."""
        with self._tx():
            self._upsert_run_sql(run)
            if event is not None:
                self._insert_event_sql(run.run_id, event)
            if intent is not None:
                self._upsert_intent_sql(intent)
        if event is not None:
            safe_ev = event.model_copy(
                update={
                    "arguments": redact_obj(event.arguments),
                    "output": redact_secrets(event.output),
                    "error": None if event.error is None else redact_secrets(event.error),
                }
            )
            run.events.append(safe_ev)

    def save_run(self, run: AgentRun) -> None:
        with self._tx():
            self._upsert_run_sql(run)

    def append_event(self, run_id: str, event: StepEvent) -> None:
        with self._tx():
            self._insert_event_sql(run_id, event)

    def save_intent(self, intent: ActionIntent) -> None:
        with self._tx():
            self._upsert_intent_sql(intent)

    def _row_to_intent(self, row: sqlite3.Row) -> ActionIntent:
        return ActionIntent(
            intent_id=str(row["intent_id"]),
            run_id=str(row["run_id"]),
            step_index=int(row["step_index"]),
            action=PlannedAction.model_validate_json(str(row["action_json"])),
            idempotency_key=str(row["idempotency_key"]),
            lifecycle=row["lifecycle"],
            requires_approval=bool(int(row["requires_approval"])),
            reserved_cost_usd=float(row["reserved_cost_usd"]),
            output=str(row["output"]),
            error=None if row["error"] is None else str(row["error"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def get_active_intent(self, run_id: str) -> ActionIntent | None:
        """Return latest non-terminal intent (PREPARED/APPROVED/EXECUTING/EXECUTED/UNKNOWN)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM action_intents
                WHERE run_id = ?
                  AND lifecycle IN ('PREPARED', 'APPROVED', 'EXECUTING', 'EXECUTED', 'UNKNOWN')
                ORDER BY updated_at DESC, rowid DESC
                LIMIT 1
                """,
                (run_id,),
            ).fetchone()
        return None if row is None else self._row_to_intent(row)

    def resolve_hitl_approval(
        self,
        run_id: str,
        *,
        approve: bool,
        reviewer_note: str,
        reserved_cost_usd_fn: Callable[[PlannedAction], float],
        idempotency_key_fn: Callable[[AgentRun, PlannedAction], str],
    ) -> tuple[AgentRun, PendingApproval, ActionIntent, StepEvent] | None:
        """Atomically CAS-claim HITL approval, update intent, and log decision in one tx."""
        with self._tx():
            row = self._conn.execute(
                "SELECT * FROM runs WHERE run_id = ? AND status = 'HITL_WAIT' "
                "AND pending_approval_json IS NOT NULL",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            run = self._row_to_run(row, include_events=True)
            approval = run.pending_approval
            if approval is None or approval.status != "pending":
                return None
            active_intent = self.get_active_intent(run_id)
            if approval.kind == "reconciliation" or (
                active_intent is not None and active_intent.lifecycle == "UNKNOWN"
            ):
                raise ValueError(
                    f"Run {run_id!r} has UNKNOWN execution outcome and requires explicit "
                    "reconciliation (generic approve is refused)."
                )

            approval.reviewer_note = reviewer_note
            action = approval.action
            if active_intent is None:
                active_intent = ActionIntent(
                    run_id=run.run_id,
                    step_index=run.current_step,
                    action=action,
                    idempotency_key=idempotency_key_fn(run, action),
                    lifecycle="PREPARED",
                    requires_approval=True,
                    reserved_cost_usd=reserved_cost_usd_fn(action),
                )

            if approve:
                approval.status = "approved"
                run.status = "ACT"
                run.pending_approval = None
                pending_json: str | None = None
                active_intent.lifecycle = "APPROVED"
                ev = StepEvent(
                    step_index=run.current_step,
                    state="ACT",
                    event_kind="approval_decision",
                    action_type=action.action_type,
                    target=action.target,
                    arguments=action.arguments,
                    idempotency_key=active_intent.idempotency_key,
                    output=f"Approved by operator: {reviewer_note or 'confirmed'}",
                )
            else:
                approval.status = "denied"
                run.status = "FAILED"
                run.error = f"Denied by operator: {reviewer_note or approval.reason}"
                run.pending_approval = approval
                pending_json = json.dumps(redact_obj(approval.model_dump()), ensure_ascii=False)
                active_intent.lifecycle = "FAILED"
                active_intent.error = run.error
                ev = StepEvent(
                    step_index=run.current_step,
                    state="FAILED",
                    event_kind="approval_decision",
                    action_type=action.action_type,
                    target=action.target,
                    arguments=action.arguments,
                    idempotency_key=active_intent.idempotency_key,
                    error=run.error,
                )

            cur = self._conn.execute(
                """
                UPDATE runs
                SET status = ?, pending_approval_json = ?, error = ?,
                    updated_at = unixepoch('now')
                WHERE run_id = ? AND status = 'HITL_WAIT' AND pending_approval_json IS NOT NULL
                """,
                (
                    run.status,
                    pending_json,
                    None if run.error is None else redact_secrets(run.error),
                    run_id,
                ),
            )
            if cur.rowcount != 1:
                return None
            self._upsert_intent_sql(active_intent)
            self._insert_event_sql(run_id, ev)

        safe_ev = ev.model_copy(
            update={
                "arguments": redact_obj(ev.arguments),
                "output": redact_secrets(ev.output),
                "error": None if ev.error is None else redact_secrets(ev.error),
            }
        )
        run.events.append(safe_ev)
        return run, approval, active_intent, safe_ev

    def reconcile_unknown_intent(
        self,
        run_id: str,
        *,
        resolution: ReconciliationResolution,
        observed_output: str = "",
        reviewer_note: str = "",
        actual_cost_usd: float = 0.0,
    ) -> tuple[AgentRun, ActionIntent, StepEvent] | None:
        """Atomically reconcile an UNKNOWN intent without silently repeating side effects."""
        with self._tx():
            row = self._conn.execute(
                "SELECT * FROM runs WHERE run_id = ? AND status = 'HITL_WAIT' "
                "AND pending_approval_json IS NOT NULL",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            run = self._row_to_run(row, include_events=True)
            approval = run.pending_approval
            active_intent = self.get_active_intent(run_id)
            if (
                approval is None
                or approval.status != "pending"
                or approval.kind != "reconciliation"
                or active_intent is None
                or active_intent.lifecycle != "UNKNOWN"
            ):
                raise ValueError(f"Run {run_id!r} is not awaiting UNKNOWN reconciliation.")

            action = active_intent.action
            note = reviewer_note or "reconciled by operator"
            exec_ev: StepEvent | None = None
            new_spent = run.spent_usd
            if resolution == "confirmed_executed":
                active_intent.lifecycle = "EXECUTED"
                active_intent.output = observed_output
                active_intent.error = None
                run.status = "VERIFY"
                run.pending_approval = None
                new_spent = round(run.spent_usd + max(0.0, actual_cost_usd), 6)
                run.spent_usd = new_spent
                dec_ev = StepEvent(
                    step_index=active_intent.step_index,
                    state="VERIFY",
                    event_kind="approval_decision",
                    action_type=action.action_type,
                    target=action.target,
                    idempotency_key=active_intent.idempotency_key,
                    output=f"Reconciled confirmed_executed: {note}",
                )
                exec_kind: EventKind = (
                    "completion" if action.action_type == "finish" else "tool_exec"
                )
                exec_ev = StepEvent(
                    step_index=active_intent.step_index,
                    state="ACT",
                    event_kind=exec_kind,
                    action_type=action.action_type,
                    target=action.target,
                    arguments=action.arguments,
                    output=observed_output,
                    idempotency_key=active_intent.idempotency_key,
                    cost_usd=max(0.0, actual_cost_usd),
                )
            elif resolution == "confirmed_not_executed":
                active_intent.lifecycle = "APPROVED"
                active_intent.error = None
                run.status = "ACT"
                run.pending_approval = None
                dec_ev = StepEvent(
                    step_index=active_intent.step_index,
                    state="ACT",
                    event_kind="approval_decision",
                    action_type=action.action_type,
                    target=action.target,
                    idempotency_key=active_intent.idempotency_key,
                    output=(
                        f"Reconciled confirmed_not_executed (retry same key="
                        f"{active_intent.idempotency_key}): {note}"
                    ),
                )
            else:
                reason = f"Aborted after UNKNOWN outcome: {note}"
                active_intent.lifecycle = "FAILED"
                active_intent.error = reason
                run.status = "FAILED"
                run.error = reason
                run.pending_approval = None
                dec_ev = StepEvent(
                    step_index=active_intent.step_index,
                    state="FAILED",
                    event_kind="approval_decision",
                    action_type=action.action_type,
                    target=action.target,
                    idempotency_key=active_intent.idempotency_key,
                    error=reason,
                )

            cur = self._conn.execute(
                """
                UPDATE runs
                SET status = ?, pending_approval_json = NULL, error = ?, spent_usd = ?,
                    updated_at = unixepoch('now')
                WHERE run_id = ? AND status = 'HITL_WAIT' AND pending_approval_json IS NOT NULL
                """,
                (
                    run.status,
                    None if run.error is None else redact_secrets(run.error),
                    new_spent,
                    run_id,
                ),
            )
            if cur.rowcount != 1:
                return None
            self._upsert_intent_sql(active_intent)
            self._insert_event_sql(run_id, dec_ev)
            if exec_ev is not None:
                self._insert_event_sql(run_id, exec_ev)

        def _redact_ev(e: StepEvent) -> StepEvent:
            return e.model_copy(
                update={
                    "arguments": redact_obj(e.arguments),
                    "output": redact_secrets(e.output),
                    "error": None if e.error is None else redact_secrets(e.error),
                }
            )

        safe_dec = _redact_ev(dec_ev)
        run.events.append(safe_dec)
        if exec_ev is not None:
            run.events.append(_redact_ev(exec_ev))
        return run, active_intent, safe_dec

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
            prompt_tokens=int(row["prompt_tokens"]),
            completion_tokens=int(row["completion_tokens"]),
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
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return None if row is None else self._row_to_run(row, include_events=True)

    def list_runs(self, *, limit: int = 50) -> list[AgentRun]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_run(r, include_events=True) for r in rows]

    def fork_run(self, source_run_id: str, from_step: int) -> AgentRun:
        """Clone events < from_step; bounds strictly to completed steps (0..current_step)."""
        with self._lock:
            source = self.get_run(source_run_id)
            if source is None:
                raise KeyError(f"Unknown run_id: {source_run_id!r}")
            max_step = source.current_step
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
            with self._tx():
                self._upsert_run_sql(forked)
                for ev in kept_events:
                    self._insert_event_sql(forked.run_id, ev)
            return forked

    def create_recorded_replay(self, source_run_id: str, from_step: int) -> AgentRun:
        """Create a read-only playback run reusing recorded events (zero side effects)."""
        with self._lock:
            source = self.get_run(source_run_id)
            if source is None:
                raise KeyError(f"Unknown run_id: {source_run_id!r}")
            if from_step < 0 or from_step > source.current_step:
                raise ValueError(
                    f"from_step={from_step} out of bounds (valid: 0..{source.current_step})."
                )
            kept = [e for e in source.events if e.step_index >= from_step]
            playback = AgentRun(
                run_id=f"run-{uuid.uuid4().hex[:10]}",
                task_id=source.task_id,
                prompt=source.prompt,
                status=source.status if source.status in {"DONE", "FAILED"} else "DONE",
                current_step=source.current_step,
                max_steps=source.max_steps,
                budget_usd=source.budget_usd,
                spent_usd=0.0,
                total_tokens=sum(e.tokens for e in kept),
                final_answer=source.final_answer,
                citations=list(source.citations),
                error=source.error,
                parent_run_id=source.run_id,
                forked_from_step=from_step,
                events=kept,
            )
            with self._tx():
                self._upsert_run_sql(playback)
                for ev in kept:
                    self._insert_event_sql(playback.run_id, ev)
            return playback

    def create_a2a_task(self, task: A2ATask) -> None:
        """Atomically insert a new A2A task; raise ValueError on duplicate task_id."""
        try:
            with self._tx():
                self._conn.execute(
                    """
                    INSERT INTO a2a_tasks
                        (task_id, skill, prompt, state, artifact, error, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task.task_id,
                        task.skill,
                        redact_secrets(task.prompt),
                        task.state,
                        redact_secrets(task.artifact),
                        None if task.error is None else redact_secrets(task.error),
                        task.created_at,
                        task.updated_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"A2A task_id already exists: {task.task_id!r}") from exc

    def transition_a2a_task(
        self,
        task_id: str,
        *,
        expected_states: tuple[A2ATaskState, ...],
        new_state: A2ATaskState,
        artifact: str | None = None,
        error: str | None = None,
    ) -> A2ATask | None:
        """Conditionally transition an A2A task state inside BEGIN IMMEDIATE."""
        placeholders = ",".join("?" for _ in expected_states)
        sets = ["state = ?", "updated_at = ?"]
        params: list[Any] = [new_state, time.time()]
        if artifact is not None:
            sets.append("artifact = ?")
            params.append(redact_secrets(artifact))
        if error is not None:
            sets.append("error = ?")
            params.append(redact_secrets(error))
        params.append(task_id)
        params.extend(expected_states)
        with self._tx():
            cur = self._conn.execute(
                f"UPDATE a2a_tasks SET {', '.join(sets)} "
                f"WHERE task_id = ? AND state IN ({placeholders})",
                tuple(params),
            )
            if cur.rowcount != 1:
                return None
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

    def save_a2a_task(self, task: A2ATask) -> None:
        with self._tx():
            self._conn.execute(
                """
                INSERT INTO a2a_tasks
                    (task_id, skill, prompt, state, artifact, error, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    skill=excluded.skill,
                    prompt=excluded.prompt,
                    state=excluded.state,
                    artifact=excluded.artifact,
                    error=excluded.error,
                    updated_at=excluded.updated_at
                """,
                (
                    task.task_id,
                    task.skill,
                    redact_secrets(task.prompt),
                    task.state,
                    redact_secrets(task.artifact),
                    None if task.error is None else redact_secrets(task.error),
                    task.created_at,
                    task.updated_at,
                ),
            )

    def get_a2a_task(self, task_id: str) -> A2ATask | None:
        with self._lock:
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
        with self._lock:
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
        """Export real tool executions (including failed calls) with split tokens & redaction."""
        steps: list[dict[str, Any]] = []
        total_latency = 0.0
        for ev in run.events:
            total_latency += ev.latency_ms
            is_real_tool = (
                ev.event_kind == "tool_exec"
                or (
                    ev.event_kind == "error"
                    and bool(ev.idempotency_key)
                    and ev.action_type != "finish"
                )
            )
            if not is_real_tool or ev.action_type == "finish":
                continue
            p_tok = ev.prompt_tokens
            c_tok = ev.completion_tokens
            if p_tok == 0 and c_tok == 0 and ev.tokens > 0:
                p_tok = ev.tokens
            steps.append(
                {
                    "step_index": ev.step_index,
                    "thought": f"{ev.state}:{ev.action_type}:{ev.target}",
                    "tool_calls": [
                        {
                            "name": (
                                f"{ev.action_type}:{ev.target}" if ev.target else ev.action_type
                            ),
                            "arguments": redact_obj(ev.arguments),
                            "output": redact_secrets(ev.output),
                            "error": None if ev.error is None else redact_secrets(ev.error),
                            "latency_ms": ev.latency_ms,
                        }
                    ],
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "latency_ms": ev.latency_ms,
                }
            )
        return {
            "trace_id": run.run_id,
            "task_id": run.task_id,
            "prompt": redact_secrets(run.prompt),
            "steps": steps,
            "final_answer": redact_secrets(run.final_answer),
            "citations": redact_obj(list(run.citations)),
            "abstained": False,
            "total_tokens": run.total_tokens,
            "total_cost_usd": round(run.spent_usd, 6),
            "total_latency_ms": round(total_latency, 2),
            "metadata": {
                "status": run.status,
                "error": None if run.error is None else redact_secrets(run.error),
                "parent_run_id": run.parent_run_id,
                "forked_from_step": run.forked_from_step,
            },
        }

    def export_traceval_jsonl(self, run_ids: list[str], output_path: Path | str) -> int:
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
