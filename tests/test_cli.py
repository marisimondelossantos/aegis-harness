from __future__ import annotations

import json

import pytest

from aegis_harness.cli import main


def test_cli_demo_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["paused_status"] == "HITL_WAIT"
    assert out["final_status"] == "DONE"
    assert out["recorded_replay_spent_usd"] == 0.0
    assert out["fork_paused_status"] == "HITL_WAIT"
    assert out["fork_final_status"] == "DONE"
    assert out["fork_parent_id"] == out["primary_run_id"]
    assert out["traceval_tool_steps"] == 3
    assert out["a2a_tasks_recorded"] >= 2
    assert out["traceval_exported"] == 2
