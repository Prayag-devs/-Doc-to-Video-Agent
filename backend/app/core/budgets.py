"""Run and step execution budgets."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field


class BudgetExceededError(RuntimeError):
    """Raised when a run exceeds configured attempt, step, duration, retake, or cost limits."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class Budgets(BaseModel):
    """Budget configuration for a single doc-to-video run."""

    max_attempts_per_step: int = Field(default=3, ge=1)
    max_steps_per_run: int = Field(default=150, ge=1)
    max_run_seconds: int = Field(default=1200, ge=1)
    max_cost_usd: float = Field(default=2.0, ge=0.0)
    max_retakes: int = Field(default=2, ge=0)
    max_replans: int = Field(default=10, ge=0)


@dataclass
class BudgetTracker:
    """Mutable budget tracker enforcing run limits during exploration and replay."""

    budgets: Budgets
    started_at: float = field(default_factory=time.monotonic)
    steps_executed: int = 0
    cost_usd: float = 0.0
    retakes: int = 0
    replans: int = 0
    step_attempts: dict[str, int] = field(default_factory=dict)

    def check_time(self) -> None:
        """Raise BudgetExceededError if wall-clock duration exceeds max_run_seconds."""
        elapsed = time.monotonic() - self.started_at
        if elapsed > self.budgets.max_run_seconds:
            raise BudgetExceededError(
                f"Run duration budget exceeded ({elapsed:.1f}s > {self.budgets.max_run_seconds}s)."
            )

    def record_step(self) -> None:
        """Increment total steps executed and enforce max_steps_per_run."""
        self.check_time()
        self.steps_executed += 1
        if self.steps_executed > self.budgets.max_steps_per_run:
            raise BudgetExceededError(
                f"Step count budget exceeded ({self.steps_executed} > {self.budgets.max_steps_per_run})."
            )

    def record_attempt(self, step_id: str) -> int:
        """Increment attempt count for `step_id` and enforce max_attempts_per_step."""
        self.check_time()
        attempts = self.step_attempts.get(step_id, 0) + 1
        self.step_attempts[step_id] = attempts
        if attempts > self.budgets.max_attempts_per_step:
            raise BudgetExceededError(
                f"Attempt budget exceeded for step {step_id!r} ({attempts} > {self.budgets.max_attempts_per_step})."
            )
        return attempts

    def record_cost(self, delta_usd: float) -> None:
        """Accumulate model/API cost and enforce max_cost_usd."""
        self.cost_usd += max(0.0, delta_usd)
        if self.cost_usd > self.budgets.max_cost_usd:
            raise BudgetExceededError(
                f"Cost budget exceeded (${self.cost_usd:.4f} > ${self.budgets.max_cost_usd:.4f})."
            )

    def record_retake(self) -> int:
        """Increment replay retake count and enforce max_retakes."""
        self.check_time()
        self.retakes += 1
        if self.retakes > self.budgets.max_retakes:
            raise BudgetExceededError(
                f"Retake budget exceeded ({self.retakes} > {self.budgets.max_retakes})."
            )
        return self.retakes

    def record_replan(self) -> int:
        """Increment adaptive re-plan count and enforce max_replans."""
        self.check_time()
        self.replans += 1
        if self.replans > self.budgets.max_replans:
            raise BudgetExceededError(
                f"Re-plan budget exceeded ({self.replans} > {self.budgets.max_replans})."
            )
        return self.replans
