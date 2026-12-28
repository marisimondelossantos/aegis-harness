# aegis-harness

[![CI](https://github.com/marisimondelossantos/aegis-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/marisimondelossantos/aegis-harness/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Durable, sandboxed multi-agent runtime uniting **SQLite checkpoint/replay**, **native MCP + A2A protocols**, **human-in-the-loop (HITL) policy gates**, and an **offline Trace & Replay Observatory UI**.

![Aegis Trace & Replay Observatory](docs/observatory.png)

## How the 4-Repo AI Systems Stack Composes

```text
               ┌──────────────────────────────────────────────────┐
               │  aegis-harness (this repo — Flagship Runtime)    │
               │  PLAN -> ACT -> VERIFY -> HITL_WAIT -> DONE/FAIL │
               │  SQLite Checkpoint/Replay · Sandbox · UI (:8787) │
               └───┬────────────────────┬─────────────────────┬───┘
     MCP (stdio)   │                    │ OpenAI-Compat HTTP  │ JSONL Export
                   ▼                    ▼                     ▼
     ┌──────────────────────┐ ┌─────────────────────┐ ┌──────────────────────┐
     │ contextkit           │ │ infergate           │ │ traceval             │
     │ Hybrid Memory & Pack │ │ Router, Cache, PII  │ │ Trajectory Evals     │
     │ Native MCP Server    │ │ Failover & OTel     │ │ Red-Team & SFT/DPO   │
     └──────────────────────┘ └─────────────────────┘ └──────────────────────┘
```

Horizontal peer delegation uses **A2A** (`GET /.well-known/agent.json`, `POST /a2a/tasks`, `GET /a2a/tasks/{id}`, `POST /a2a/tasks/{id}/cancel`).

## Core Capabilities

- **Durable State Machine (`state.py`, `runner.py`):** Explicit `PLAN → ACT → VERIFY → HITL_WAIT → DONE/FAILED` transitions checkpointed to WAL-mode SQLite. Supports explicit crash recovery (`resume_run(..., retry_failed=True)`) without re-running completed steps, plus **time-travel replay forks** (`replay_from_step(run_id, from_step)`) cloning history into a new child `run_id`.
- **Sandboxed Code Execution (`sandbox.py`):** Runs untrusted Python snippets inside hardened Docker (`--network none --read-only --memory 128m --cpus 0.5 --pids-limit 64`) when Docker is available, or an isolated temp-dir subprocess (`python -I`, stripped env with no host secrets, strict timeout kill, 16 KB output cap) otherwise.
- **Dual Protocols (`mcp_bridge.py`, `a2a.py`):** Allowlisted MCP bridge backed by the official **MCP SDK v2** (`ClientSession` + `stdio_client`) plus spec-aligned A2A Agent Card discovery and task lifecycle endpoints (`summarize_evidence`, `code_audit`, `verify_math`).
- **HITL Policy Gate (`hitl.py`):** Pauses execution before risky action types (`sandbox`), sensitive tools (`write_file`, `delete_file`, `http_post`), or spend thresholds, resuming on explicit approve/deny.
- **Offline Trace & Replay Observatory (`ui.py`, `static/index.html`):** Zero-CDN dark-mode web UI served directly by FastAPI — launch runs, inspect step traces, approve/deny HITL pauses, fork/replay from any step, inspect the A2A Agent Card, and preview `traceval` trajectory JSON.

## Quickstart

Requires Python `3.12+` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run aegis demo
```

### Launch the Trace & Replay Observatory UI

```bash
uv run aegis ui --host 127.0.0.1 --port 8787
# Open http://127.0.0.1:8787
```

### Connecting to Sibling Repos

- **`infergate`:** Pass `OpenAICompatPlanner(base_url="http://127.0.0.1:8080/v1", model="auto")` to `AgentHarness`.
- **`contextkit`:** Call `await bridge.call_stdio_tool("uv", ["--directory", "../contextkit", "run", "contextkit", "serve-mcp"], "assemble_context", {"query": "..."})`.
- **`traceval`:** Call `store.export_traceval_jsonl(run_ids, "out/traces.jsonl")` or hit `GET /api/runs/{run_id}/traceval`.

## Verified 4-Repo Full-Stack Integration

`examples/full_stack_demo.py` runs continuously in GitHub Actions CI (`integration` job), wiring all four real packages together in one live flow: **`contextkit`** (stdio MCP server) → **`infergate`** (ephemeral FastAPI OpenAI-compatible proxy with OTel spans) → **`aegis-harness`** (`OpenAICompatPlanner` + A2A delegation + durable checkpoints) → **`traceval`** (trajectory grading + ChatML SFT export).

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
  "infergate_cost_saved_pct": 0.0,
  "aegis_status": "DONE",
  "aegis_a2a_tasks": 1,
  "traceval_pass_rate": 1.0,
  "traceval_avg_score": 1.0,
  "sft_exported": 1
}
```

## Verified Demo Output (`uv run aegis demo`)

Measured locally on Windows / Python `3.12.16` (Docker daemon stopped, so sandbox ran on isolated subprocess fallback):

- **primary_run_id:** `run-fda6bd39bf`
- **paused_status:** `HITL_WAIT` (`Action type 'sandbox' requires operator approval.`)
- **final_status:** `DONE` (`5` recorded events including the `HITL_WAIT` pause, `$0.0018` spent)
- **citations:** `['ctx-rrf-fusion', 'ctx-sandbox-policy']`
- **replay_run_id:** `run-8ce18a9329` (forked from `run-fda6bd39bf` at step `1` → `DONE`)
- **a2a_tasks_recorded:** `2`
- **traceval_exported:** `2`
- **sandbox_backend:** `subprocess exit=0`

## Trade-offs & Limitations

- **Subprocess fallback vs. Docker:** The subprocess fallback isolates cwd, env vars, output size, and timeout — it does *not* provide kernel or network isolation. Always run Docker in production or with untrusted LLM-generated code.
- **Single-node SQLite:** Keeps local dev, crash-resume, and CI zero-config; swap `CheckpointStore` to Postgres for multi-worker horizontally scaled deployments.
- **A2A transport:** Built-in specialist skills run in-process over FastAPI while `A2AClient` speaks HTTP/JSON so external remote A2A servers plug in cleanly.

## License

MIT — see [LICENSE](LICENSE).
