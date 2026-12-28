from __future__ import annotations

import httpx
import pytest

from aegis_harness.ui import create_app


@pytest.mark.anyio
async def test_harness_api_hitl_approve_deny_replay_and_ui() -> None:
    app = create_app(db_path=":memory:", allow_unsafe_subprocess=True)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://aegis.local") as client:
        # Offline hardened Observatory HTML has NO auto-approve button or inline onclick.
        home = await client.get("/")
        assert home.status_code == 200
        assert "Aegis Trace &amp; Replay Observatory" in home.text
        assert "Auto-approve" not in home.text
        assert "onclick=" not in home.text

        # Start run -> pauses in HITL_WAIT before sandbox execution.
        r1 = (await client.post("/api/runs", json={"prompt": "Check savings"})).json()
        assert r1["status"] == "HITL_WAIT"
        assert r1["pending_approval"]["action"]["action_type"] == "sandbox"

        # Approve branch -> completes DONE with citations.
        r1_done = (
            await client.post(
                f"/api/runs/{r1['run_id']}/approve",
                json={"approve": True, "note": "looks safe"},
            )
        ).json()
        assert r1_done["status"] == "DONE"
        assert "ctx-sandbox-policy" in r1_done["citations"]

        # Fork replay from step 1 MUST pause in HITL_WAIT again (never auto-approve!).
        child = (
            await client.post(
                f"/api/runs/{r1['run_id']}/replay",
                json={"from_step": 1, "mode": "fork"},
            )
        ).json()
        assert child["parent_run_id"] == r1["run_id"]
        assert child["status"] == "HITL_WAIT"

        # Recorded playback produces DONE with zero re-execution cost.
        rec = (
            await client.post(
                f"/api/runs/{r1['run_id']}/replay",
                json={"from_step": 0, "mode": "recorded"},
            )
        ).json()
        assert rec["parent_run_id"] == r1["run_id"]
        assert rec["spent_usd"] == 0.0
        assert rec["status"] == "DONE"

        # Out-of-bounds from_step returns HTTP 400.
        bad_replay = await client.post(
            f"/api/runs/{r1['run_id']}/replay",
            json={"from_step": 99, "mode": "fork"},
        )
        assert bad_replay.status_code == 400

        # traceval export excludes approval_request / approval_decision / verification events.
        tv = (await client.get(f"/api/runs/{r1['run_id']}/traceval")).json()
        assert tv["trace_id"] == r1["run_id"]
        assert len(tv["steps"]) == 3
        names = [s["tool_calls"][0]["name"] for s in tv["steps"]]
        assert names == ["mcp:context_search", "a2a:summarize_evidence", "sandbox:python"]

        # Deny branch -> terminates cleanly as FAILED.
        r2 = (await client.post("/api/runs", json={"prompt": "Deny test"})).json()
        assert r2["status"] == "HITL_WAIT"
        r2_denied = (
            await client.post(
                f"/api/runs/{r2['run_id']}/approve",
                json={"approve": False, "note": "unsafe"},
            )
        ).json()
        assert r2_denied["status"] == "FAILED"
        assert "Denied by operator" in r2_denied["error"]
