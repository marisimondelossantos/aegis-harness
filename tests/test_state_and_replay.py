from __future__ import annotations

import json
from pathlib import Path

import pytest

from aegis_harness.a2a import build_default_a2a_service
from aegis_harness.runner import AgentHarness, MockPlanner
from aegis_harness.state import CheckpointStore


@pytest.mark.anyio
async def test_crash_resume_replay_and_traceval_export(tmp_path: Path) -> None:
    db = tmp_path / "harness.db"
    with CheckpointStore(db) as store:
        a2a = build_default_a2a_service(store)
        crashing_planner = MockPlanner(crash_after_step=2)
        harness = AgentHarness(
            store,
            planner=crashing_planner,
            a2a_service=a2a,
            allow_unsafe_subprocess=True,
            allow_policy_bypass=True,
        )

        crashed = await harness.start_run("Test crash recovery", task_id="t-crash")
        assert crashed.status == "FAILED"
        assert crashed.current_step == 2
        assert any(e.event_kind == "verification" for e in crashed.events)

        # Resume from checkpoint: steps 0 & 1 are NOT re-executed.
        resumed = await harness.resume_run(crashed.run_id, retry_failed=True)
        assert resumed.status == "DONE"
        assert resumed.current_step == 4
        tool_steps = [e.step_index for e in resumed.events if e.event_kind == "tool_exec"]
        assert tool_steps == [0, 1, 2]

        # Time-travel fork replay from step 1 into a brand-new run_id.
        forked = await harness.replay_from_step(resumed.run_id, from_step=1, mode="fork")
        assert forked.run_id != resumed.run_id
        assert forked.parent_run_id == resumed.run_id
        assert forked.forked_from_step == 1
        assert forked.status == "DONE"

        # Export traceval-compatible JSONL containing ONLY tool_exec events.
        out = tmp_path / "traces.jsonl"
        count = store.export_traceval_jsonl([resumed.run_id, forked.run_id], out)
        assert count == 2
        rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
        assert {"trace_id", "task_id", "prompt", "steps", "final_answer", "citations"} <= set(
            rows[0]
        )
        assert len(rows[0]["steps"]) == 3
