"""Human-in-the-loop (HITL) approval policy gate with normalized target matching."""

from __future__ import annotations

import math

from aegis_harness.models import PlannedAction


def _normalize_target(target: str) -> str:
    cleaned = target.strip().lower()
    if ":" in cleaned:
        cleaned = cleaned.split(":")[-1]
    while cleaned.startswith("./") or cleaned.startswith(".\\"):
        cleaned = cleaned[2:]
    return cleaned.strip()


class HITLPolicy:
    """Pauses execution before irreversible actions, sensitive tools, or cost overruns."""

    def __init__(
        self,
        *,
        require_approval_actions: set[str] | None = None,
        require_approval_tools: set[str] | None = None,
        cost_threshold_usd: float = 0.05,
    ) -> None:
        if not math.isfinite(cost_threshold_usd) or cost_threshold_usd < 0.0:
            raise ValueError("cost_threshold_usd must be a finite non-negative number.")
        self.require_approval_actions: set[str] = (
            {a.strip().lower() for a in require_approval_actions}
            if require_approval_actions is not None
            else {"sandbox"}
        )
        self.require_approval_tools: set[str] = (
            {_normalize_target(t) for t in require_approval_tools}
            if require_approval_tools is not None
            else {"write_file", "delete_file", "http_post"}
        )
        self.cost_threshold_usd = cost_threshold_usd

    def evaluate(
        self,
        action: PlannedAction,
        current_spent_usd: float,
        *,
        reserved_cost_usd: float | None = None,
    ) -> str | None:
        """Return a pause reason if human approval is required, else None."""
        action_type = action.action_type.strip().lower()
        norm_target = _normalize_target(action.target)
        if action_type in self.require_approval_actions:
            return f"Action type {action.action_type!r} requires operator approval."
        if norm_target and norm_target in self.require_approval_tools:
            return f"Sensitive tool {action.target!r} requires operator approval."
        cost = action.estimated_cost_usd if reserved_cost_usd is None else reserved_cost_usd
        if not math.isfinite(cost) or not math.isfinite(current_spent_usd):
            return "Non-finite cost estimate requires operator approval."
        if current_spent_usd + cost > self.cost_threshold_usd:
            projected = current_spent_usd + cost
            return (
                f"Projected spend ${projected:.4f} exceeds approval threshold "
                f"${self.cost_threshold_usd:.4f}."
            )
        return None
