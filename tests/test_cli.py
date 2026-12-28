from __future__ import annotations

import json

import pytest

from aegis_harness.cli import main


def test_cli_demo_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["paused_status"] == "HITL_WAIT"
    assert out["final_status"] == "DONE"
    assert out["replay_paused_status"] == "HITL_WAIT"
    assert out["replay_final_status"] == "DONE"
    assert out["replay_parent_id"] == out["primary_run_id"]
    assert out["traceval_tool_steps"] == 3
    assert out["a2a_tasks_recorded"] >= 2
    assert out["traceval_exported"] == 2
