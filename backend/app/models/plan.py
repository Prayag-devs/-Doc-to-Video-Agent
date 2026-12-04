"""Plan, step, and ambiguity models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PlanActionHint = Literal[
    "goto",
    "click",
    "fill",
    "press",
    "select",
    "scroll",
    "wait_for",
    "assert",
]


class AmbiguityFlag(BaseModel):
    """Flags an ambiguous, under-specified, or risky instruction detected during planning."""

    step_id: str | None = None
    severity: Literal["warning", "blocking"] = "warning"
    message: str
    suggestion: str | None = None


class PlanStep(BaseModel):
    """Single logical step produced by the planner and editable before execution."""

    id: str
    order: int = Field(ge=1)
    title: str
    intent: str
    target_description: str
    action_hint: PlanActionHint = "click"
    input_value: str | None = None
    expected_outcome: str
    critical: bool = True
    confirmed: bool = False
    chapter_title: str | None = None
    narration_text: str | None = None


class Plan(BaseModel):
    """Validated execution plan generated from an instruction document."""

    id: str
    target_url: str
    doc_title: str = "Untitled Guide"
    requires_auth: bool = False
    steps: list[PlanStep] = Field(default_factory=list)
    ambiguities: list[AmbiguityFlag] = Field(default_factory=list)
    notes: str | None = None
    model_used: str = "stub"


class PlanUpdateRequest(BaseModel):
    """Payload for updating/confirming a generated plan prior to run start."""

    steps: list[PlanStep]
    requires_auth: bool | None = None
    notes: str | None = None
    narrate: bool | None = None
    tts_model: str | None = None
    tts_voice: str | None = None
    tts_style: str | None = None
