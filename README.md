# aegis-harness

[![CI](https://github.com/marisimondelossantos/aegis-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/marisimondelossantos/aegis-harness/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Durable, policy-gated agent runtime uniting **action-intent crash recovery**, **thread-safe atomic SQLite checkpoints**, **fail-closed hardened Docker sandboxing**, **server-controlled `CostPolicy` budgets**, **strict `VERIFY` grounding**, **fail-closed MCP + async-polling A2A**, and an **offline Trace & Replay Observatory UI**.

![Aegis Trace & Replay Observatory v0.4.0](docs/observatory.png)

## What Changed in `v0.4.0` (Execution Integrity Release)

Addresses every P0 and verified P1 gap from the `v0.3.0` external technical review with regression tests (`28 passed, 1 skipped` locally on Windows; `29/29` targeted in Linux CI with Docker):

- **Explicit `UNKNOWN` reconciliation (`models.py`, `state.py`, `runner.py`, `ui.py`, `static/index.html`):** Split `PendingApproval.kind` into `"approval"` vs `"reconciliation"`. Generic `approve=True` (`resume_run` and `POST /api/runs/{id}/approve`) now **refuses** `UNKNOWN` intents (`ValueError` / HTTP `409`). Added `reconcile_run()` and `POST /api/runs/{id}/reconcile` with three atomic outcomes:
  - `confirmed_executed` → persists observed output + `tool_exec` event and runs `VERIFY` with **zero re-executions**.
  - `confirmed_not_executed` → transitions back to `APPROVED` preserving the **exact same `idempotency_key`** and retries once.
  - `abort` → marks `FAILED` without executing.
- **Cross-process SQLite CAS & single-transaction approvals (`state.py`, `runner.py`):** Switched `CheckpointStore` to `isolation_level=None` with re-entrant `BEGIN IMMEDIATE` transactions (`_tx()`). `resolve_hitl_approval()` performs a single conditional `UPDATE runs ... WHERE run_id=? AND status='HITL_WAIT' AND pending_approval_json IS NOT NULL` (`rowcount == 1`) together with intent promotion (`APPROVED`/`FAILED`) and `approval_decision` logging. Added `schema_meta` v4 (`action_intents.requires_approval`) and a **`PREPARED` crash-recovery branch**.
- **Race-safe A2A lifecycle (`state.py`, `a2a.py`, `ui.py`, `runner.py`):** Replaced check-then-upsert with plain `INSERT` (`IntegrityError` → HTTP `409`) and conditional `UPDATE ... WHERE task_id=? AND state IN (...)` so completing workers never clobber `canceled`. Offloaded `POST /a2a/tasks` with `asyncio.to_thread` and propagated `idempotency_key` in `A2ATaskRequest.metadata`.
- **Secret references & complete citation redaction (`redaction.py`, `state.py`, `runner.py`):** Added `resolve_secret_refs()` so `{"$secret_ref": "name"}` placeholders persist safely in SQLite across `HITL_WAIT`/restarts and resolve only transiently before dispatch. Redacted `citations_json` in SQLite and `to_traceval_dict()`.
- **MCP command allowlist & bounded block reads (`mcp_bridge.py`):** `call_stdio_tool()` now fails closed unless `command` matches `allowed_commands` (or explicit `allow_any_command=True`). Added argument nesting depth validation (`_MAX_ARG_DEPTH = 8`) and incremental block/byte bounding (`_MAX_MCP_BLOCKS = 64`, 16 KB UTF-8 cap) while reading `result.content`.
- **CI maintenance (`.github/workflows/ci.yml`):** Updated `actions/checkout` to `v7.0.1` and `astral-sh/setup-uv` to `v10.4.2` (Node 24 compatible).

## Previous Hardening (`v0.3.0`)

`v0.3.0` resolved 23 swarm-reproduced bugs from `v0.2.0`: per-`run_id` `asyncio.Lock`, `ActionIntent` persistence (`PREPARED → APPROVED → EXECUTING → EXECUTED → VERIFIED/FAILED/UNKNOWN`), authoritative server `CostPolicy` (`ConfigDict(allow_inf_nan=False)`), normalized `HITLPolicy` targets, pure-ASGI auth-before-body middleware (non-ASCII `bytes` `hmac.compare_digest`, streaming 64 KB `413` cap, CSP/`X-Frame-Options: DENY`/`nosniff`/`no-referrer`/`no-store`), `redaction.py`, thread-safe SQLite (`RLock`, `busy_timeout=5000`), `recorded` vs `fork` replay modes, shared 16 KB sandbox output cap with async stdin writer and explicit `docker rm -f` cleanup, strict `VERIFY` citation grounding, and Linux + Windows CI matrix.

## How the 4-Repo Stack Composes

```text
               ┌──────────────────────────────────────────────────┐
               │  aegis-harness v0.4.0 (Flagship Runtime)         │
               │  INTENT -> HITL -> EXEC -> VERIFY -> DONE/FAIL   │
               │  Atomic SQLite · Hardened Sandbox · UI (:8787)   │
               └───┬────────────────────┬─────────────────────┬───┘
     MCP (stdio)   │                    │ OpenAI-Compat HTTP  │ tool_exec JSONL
                   ▼                    ▼                     ▼
     ┌──────────────────────┐ ┌─────────────────────┐ ┌──────────────────────┐
     │ contextkit           │ │ infergate           │ │ traceval             │
     │ Hybrid Memory & Pack │ │ Router, Cache, PII  │ │ Trajectory Evals     │
     │ Native MCP Server    │ │ Failover & OTel     │ │ Red-Team & SFT/DPO   │
     └──────────────────────┘ └─────────────────────┘ └──────────────────────┘
```

## Quickstart

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check src tests examples
uv run mypy src
uv run pytest -v
uv run aegis demo
```

```bash
# Local loopback UI
uv run aegis ui --host 127.0.0.1 --port 8787

# Non-loopback binding requires non-empty AEGIS_API_KEY
export AEGIS_API_KEY="replace-with-strong-secret"
uv run aegis ui --host 0.0.0.0 --port 8787
```

## Verified Plumbing Integration (`examples/full_stack_demo.py`)

*Note: Uses deterministic local mock LLM responses through `infergate` to verify live wire-level integration across all four real packages (now routing `contextkit` MCP through `AgentHarness` + `MCPBridge`) — a plumbing test, not a live LLM benchmark.*

```bash
uv run \
  --with "git+https://github.com/marisimondelossantos/contextkit" \
  --with "git+https://github.com/marisimondelossantos/infergate" \
  --with "git+https://github.com/marisimondelossantos/traceval" \
  python examples/full_stack_demo.py
```

Verified output (Windows / Python `3.12.16`):

```json
{
  "contextkit_mcp_tokens": 44,
  "infergate_completed_requests": 1,
  "aegis_status": "DONE",
  "aegis_a2a_tasks": 1,
  "traceval_pass_rate": 1.0,
  "traceval_avg_score": 1.0,
  "sft_exported": 1
}
```

## Verified `aegis demo` Output (`v0.4.0`)

Measured locally on Windows / Python `3.12.16` (Docker daemon stopped, dev-only subprocess opt-in):

- `primary_run_id`: `run-ac3dd68377` → `HITL_WAIT` → approved → `DONE` (`10` events, `3` `tool_exec` steps, server-priced `$0.0027`, citations `['ctx-rrf-fusion', 'ctx-sandbox-policy']`)
- `recorded_replay_id`: `run-73ed718103` (`spent_usd=0.0`, zero side effects)
- `fork_replay_id`: `run-e1101ba466` (forked from step `1` → `HITL_WAIT` → approved → `DONE`)
- `sandbox_warning`: `Docker unavailable; demo ran with allow_unsafe_subprocess=True (dev-only).`

## Remaining Non-Goals / Limitations

This is a hardened single-node prototype, not a multi-tenant cloud platform:
- Multi-user RBAC / per-run ownership, API rate limiting, TLS termination (use a reverse proxy), model-specific `CostPolicy` pricing registries, delegated A2A cost attribution, semantic/evidence-level citation verification, background async A2A worker queues, pinned container image digests / gVisor / Firecracker, and LLM-backed specialist skills (built-in A2A skills remain deterministic demo placeholders).
- `allow_unsafe_subprocess=True` isolates env/cwd/timeout/output only — never enable it for untrusted code.

## License

MIT — see [LICENSE](LICENSE).
