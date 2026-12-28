# aegis-harness

[![CI](https://github.com/marisimondelossantos/aegis-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/marisimondelossantos/aegis-harness/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Durable, policy-gated agent runtime uniting **action-intent crash recovery**, **thread-safe atomic SQLite checkpoints**, **fail-closed hardened Docker sandboxing**, **server-controlled `CostPolicy` budgets**, **strict `VERIFY` grounding**, **fail-closed MCP + async-polling A2A**, and an **offline Trace & Replay Observatory UI**.

![Aegis Trace & Replay Observatory v0.3.0](docs/observatory.png)

## What Changed in `v0.3.0` (Execution Integrity & Swarm Hard-Test Fixes)

After an independent swarm hard-test pass reproduced 23 bugs in `v0.2.0`, **`v0.3.0`** fixes every P0 and verified P1 issue with regression tests:

- **Concurrent approval safety (`runner.py`, `state.py`, `ui.py`):** Added per-`run_id` `asyncio.Lock` + atomic DB CAS (`claim_hitl_approval`), returning HTTP `409` on duplicate/racing `/approve` calls (guaranteed single execution).
- **Durable `ActionIntent` crash recovery (`models.py`, `state.py`, `runner.py`):** Persists `PREPARED → APPROVED → EXECUTING → EXECUTED → VERIFIED/FAILED/UNKNOWN` intents atomically:
  - Crash after `APPROVED` → `resume_run()` executes the approved intent (no orphan `HITL_WAIT`).
  - Crash during `EXECUTING` → marks `UNKNOWN` and pauses in `HITL_WAIT` for human reconciliation (never blindly repeats side effects).
  - Crash after `EXECUTED` → completes `VERIFY` without re-running the tool.
- **Authoritative `CostPolicy` & finite-number checks (`models.py`, `hitl.py`):** Server-side token/action pricing blocks LLM `estimated_cost_usd=0.0` spoofing; `ConfigDict(allow_inf_nan=False)` rejects `+Infinity`/`NaN` across all models; `HITLPolicy` normalizes targets (catches `WRITE_FILE`, `'write_file '`, `'./write_file'`, `'mcp:write_file'`).
- **Pure-ASGI security middleware (`ui.py`, `cli.py`):** Checks Bearer auth (`bytes` `hmac.compare_digest`, fixing non-ASCII HTTP `500` → `401`) **before** reading body bytes, enforces streaming 64 KB cap on chunked bodies (`413`), sets security headers (`CSP`, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`, `no-store`), minimizes `/health`, and rejects whitespace-only `AEGIS_API_KEY` on non-loopback binds.
- **Secret redaction & thread-safe SQLite (`redaction.py`, `state.py`):** Scrubs `sk-`, `Bearer`, `ghp_`, `AKIA`, `AIza` before SQLite persistence and `traceval` export; wraps all DB access in `threading.RLock` + `busy_timeout=5000`; adds `schema_meta` version tracking (`v3`), split `prompt_tokens`/`completion_tokens`, strict `fork_run` bounds (`0..current_step`), and explicit **`recorded`** vs **`fork`** replay modes.
- **Hardened sandbox (`sandbox.py`):** Async stdin writer (fixes >pipe-buffer deadlock), **one shared 16 KB output cap** across `stdout + stderr`, explicit `--name` + `docker rm -f` cleanup in `finally:`, `--memory-swap`, `--ipc=none`, `--ulimit nofile=64:64`, finite timeout validation, and 30s TTL Docker availability cache.
- **Fail-closed MCP & async A2A (`mcp_bridge.py`, `a2a.py`):** `MCPBridge()` defaults to empty allowlist, checks MCP v2 `is_error` / v1 `isError` cleanly outside `anyio` task group, enforces 15s timeout & 16 KB cap. A2A rejects duplicate `task_id` / terminal cancel (`409`), URL-escapes `task_id`, polls `submitted`/`working` remote tasks with deadline cancellation, and offloads sync local calls via `asyncio.to_thread`.
- **Stricter `VERIFY` (`runner.py`):** Checks raw outputs (empty sandbox/A2A fails), extracts inline `[cite-id]` markers, rejects citations with zero retrieved sources, rejects missing citations when MCP sources exist, and extracts trusted citations only from `mcp` outputs.
- **Cross-platform CI (`.github/workflows/ci.yml`):** `verify` matrix runs on both **`ubuntu-latest`** (with live hardened Docker test) and **`windows-latest`**, plus **`integration`** (4-repo plumbing test).

## How the 4-Repo Stack Composes

```text
               ┌──────────────────────────────────────────────────┐
               │  aegis-harness v0.3.0 (Flagship Runtime)         │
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

## Verified `aegis demo` Output (`v0.3.0`)

Measured locally on Windows / Python `3.12.16` (Docker daemon stopped, dev-only subprocess opt-in):

- `primary_run_id`: `run-94a16d6ff6` → `HITL_WAIT` → approved → `DONE` (`10` events, `3` `tool_exec` steps, server-priced `$0.0027`, citations `['ctx-rrf-fusion', 'ctx-sandbox-policy']`)
- `recorded_replay_id`: `run-54bb96d08a` (`spent_usd=0.0`, zero side effects)
- `fork_replay_id`: `run-dd928fe729` (forked from step `1` → `HITL_WAIT` → approved → `DONE`)
- `sandbox_warning`: `Docker unavailable; demo ran with allow_unsafe_subprocess=True (dev-only).`

## Remaining Non-Goals / Limitations

This is a hardened single-node prototype, not a multi-tenant cloud platform:
- Multi-user RBAC / per-run ownership, API rate limiting, TLS termination (use a reverse proxy), background async A2A worker queues, pinned container image digests / gVisor / Firecracker, and LLM-backed specialist skills (built-in A2A skills remain deterministic demo placeholders).
- `allow_unsafe_subprocess=True` isolates env/cwd/timeout/output only — never enable it for untrusted code.

## License

MIT — see [LICENSE](LICENSE).
