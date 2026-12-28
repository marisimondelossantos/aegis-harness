"""Human-in-the-loop (HITL) approval policy gate for risky or costly agent actions."""

from __future__ import annotations

from aegis_harness.models import PlannedAction


class HITLPolicy:
    """Pauses execution before irreversible actions, sensitive tools, or cost overruns."""

    def __init__(
        self,
        *,
        require_approval_actions: set[str] | None = None,
        require_approval_tools: set[str] | None = None,
        cost_threshold_usd: float = 0.05,
    ) -> None:
        self.require_approval_actions: set[str] = (
            set(require_approval_actions)
            if require_approval_actions is not None
            else {"sandbox"}
        )
        self.require_approval_tools: set[str] = (
            set(require_approval_tools)
            if require_approval_tools is not None
            else {"write_file", "delete_file", "http_post"}
        )
        self.cost_threshold_usd = cost_threshold_usd

    def evaluate(self, action: PlannedAction, current_spent_usd: float) -> str | None:
        """Return a pause reason if human approval is required, else None."""
        if action.action_type in self.require_approval_actions:
            return f"Action type {action.action_type!r} requires operator approval."
        if action.target in self.require_approval_tools:
            return f"Sensitive tool {action.target!r} requires operator approval."
        if current_spent_usd + action.estimated_cost_usd > self.cost_threshold_usd:
            projected = current_spent_usd + action.estimated_cost_usd
            return (
                f"Projected spend ${projected:.4f} exceeds approval threshold "
                f"${self.cost_threshold_usd:.4f}."
            )
        return None
