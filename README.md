# aegis-harness

[![CI](https://github.com/marisimondelossantos/aegis-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/marisimondelossantos/aegis-harness/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Durable, policy-gated agent runtime uniting **atomic SQLite checkpoint/replay**, **fail-closed hardened Docker sandboxing**, **real deterministic `VERIFY` checks**, **allowlisted MCP + local/remote A2A delegation**, and an **offline Trace & Replay Observatory UI**.

![Aegis Trace & Replay Observatory v0.2.0](docs/observatory.png)

## What Changed in `v0.2.0` (Security & Correctness Hardening)

Following a strict technical review of `v0.1.0`, every P0 and P1 security/reliability issue was fixed with regression tests:

- **Fail-closed hardened sandbox (`sandbox.py`):** Refuses unsafe subprocess fallback by default (`SandboxUnavailableError`) unless `allow_unsafe_subprocess=True` is passed explicitly for dev/tests. Docker runs with `--user 65534:65534 --cap-drop=ALL --security-opt=no-new-privileges:true --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=16m`. Output is capped at 16 KB **while streaming** (kills process tree immediately on overflow or timeout).
- **Control API auth & limits (`ui.py`, `cli.py`):** Optional constant-time Bearer token auth (`AEGIS_API_KEY`) on `/api/*` and `/a2a/*`, request body limit (`413`), and CLI refusal to bind non-loopback hosts without `AEGIS_API_KEY`.
- **No silent HITL bypass (`runner.py`, `static/index.html`):** Removed `Auto-approve` from the UI and API; replay **always** honors `HITLPolicy`. Replaced all inline `onclick` handlers with DOM `addEventListener` + `textContent`.
- **Approved-action failure bug fixed (`runner.py`):** `resume_run()` now stops immediately if an approved action ends `FAILED` instead of overwriting status back to `PLAN`. Failed actions no longer increment `current_step`.
- **Atomic checkpoints + accurate `traceval` export (`state.py`):** Enabled `PRAGMA foreign_keys = ON`, switched upserts to `ON CONFLICT(run_id) DO UPDATE` (preventing `ON DELETE CASCADE` event loss), wrapped run+event writes in one transaction (`commit_step`), bounded `fork_run(from_step)`, and added explicit `event_kind` so `traceval` exports **only** `tool_exec` events (never `HITL_WAIT` or `verification`).
- **Pre-execution budgets & real `VERIFY` stage (`runner.py`):** Rejects actions **before** execution if `spent + estimated > budget`, records real provider `usage` tokens from `OpenAICompatPlanner`, and runs deterministic output + grounded-citation checks in `VERIFY`.
- **First-class remote A2A delegation (`a2a.py`):** Added `AgentDelegate` protocol with `LocalA2ADelegate` and `RemoteA2ADelegate` wired directly into `AgentHarness`.

## How the 4-Repo Stack Composes

```text
               ┌──────────────────────────────────────────────────┐
               │  aegis-harness v0.2.0 (Flagship Runtime)         │
               │  PLAN -> POLICY/HITL -> ACT -> VERIFY -> DONE    │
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

### Launch the Observatory UI

```bash
# Local loopback (recommended with Docker running)
uv run aegis ui --host 127.0.0.1 --port 8787

# Non-loopback binding requires AEGIS_API_KEY
export AEGIS_API_KEY="replace-with-strong-secret"
uv run aegis ui --host 0.0.0.0 --port 8787
```

## Verified Plumbing Integration (`examples/full_stack_demo.py`)

*Note: This test uses deterministic local mock planner responses through `infergate` to verify live wire-level integration across all four real packages — it is a plumbing integration test, not a benchmark of autonomous LLM reasoning.*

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

## Verified `aegis demo` Output (`v0.2.0`)

Measured locally on Windows / Python `3.12.16` (Docker daemon stopped, so demo explicitly opted into dev-only subprocess mode):

- `primary_run_id`: `run-ec28293c53` → `HITL_WAIT` → approved → `DONE` (`10` events recorded, **`3` `tool_exec` steps** exported to `traceval`, `$0.0018`, citations `['ctx-rrf-fusion', 'ctx-sandbox-policy']`)
- `replay_run_id`: `run-eb1b00e22c` (forked from step `1` → **`HITL_WAIT`** again → approved → `DONE`)
- `a2a_tasks_recorded`: `2` · `traceval_exported`: `2` · `sandbox_backend`: `subprocess exit=0`
- `sandbox_warning`: `Docker unavailable; demo ran with allow_unsafe_subprocess=True (dev-only).`

## Honest Scope & Remaining Limitations (Prototype -> Production)

This repository is a hardened single-node prototype — not yet a multi-tenant production platform:

- **Not yet implemented:** Multi-user RBAC / per-run ownership, API rate limiting, background async A2A worker queues with mid-flight cancellation, idempotency reconciliation for unknown external API outcomes, pinned container image digests / gVisor / Firecracker, and LLM-powered specialist skills (built-in A2A skills remain deterministic demo placeholders).
- **Subprocess opt-in caveat:** `allow_unsafe_subprocess=True` isolates cwd, env vars, timeout, and streamed output size — it does **not** provide OS, filesystem, or network isolation. Keep it `False` for any untrusted code.

## License

MIT — see [LICENSE](LICENSE).
