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

InputMode = Literal["human_type", "fill_at_once"]
WorkflowScope = Literal["single_flow", "whole_app"]
AmbiguityKind = Literal["missing_data", "irreversible", "ambiguous_target", "general"]


class PlanBranch(BaseModel):
    """Conditional execution branch evaluated against live UI and performance telemetry."""

    condition: str
    description: str = ""
    next_step_id: str | None = None
    skip_step_ids: list[str] = Field(default_factory=list)
    override_action: PlanActionHint | None = None
    override_target: str | None = None
    override_input: str | None = None


class AmbiguityFlag(BaseModel):
    """Flags an ambiguous, under-specified, or risky instruction detected during planning."""

    step_id: str | None = None
    severity: Literal["warning", "blocking"] = "warning"
    kind: AmbiguityKind = "general"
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
    chapter_id: str | None = None
    chapter_index: int | None = None
    narration_text: str | None = None
    input_mode: InputMode = "human_type"
    condition_expression: str | None = None
    branches: list[PlanBranch] = Field(default_factory=list)


class Plan(BaseModel):
    """Validated execution plan generated from an instruction document."""

    id: str
    target_url: str
    doc_title: str = "Untitled Guide"
    requires_auth: bool = False
    workflow_scope: WorkflowScope = "single_flow"
    discovered_routes: list[str] = Field(default_factory=list)
    test_data_applied: bool = False
    missing_data_step_ids: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)
    ambiguities: list[AmbiguityFlag] = Field(default_factory=list)
    notes: str | None = None
    model_used: str = "stub"


class PlanPromptRequest(BaseModel):
    """Prompt payload to ask the agent to refine a plan or supply test data."""

    prompt: str = ""
    use_agent_test_data: bool = False


class PlanUpdateRequest(BaseModel):
    """Payload for updating/confirming a generated plan prior to run start."""

    steps: list[PlanStep]
    requires_auth: bool | None = None
    notes: str | None = None
    narrate: bool | None = None
    tts_model: str | None = None
    tts_voice: str | None = None
    tts_style: str | None = None


class PlanResolveRequest(BaseModel):
    """Payload to ask AI to resolve blocking errors or warnings in the current plan."""

    step_id: str | None = None
    issue_message: str | None = None
    prompt: str = ""
    include_warnings: bool = True


class PlanScanRequest(BaseModel):
    """Payload to scan the current (or edited) plan for errors and warnings."""

    steps: list[PlanStep] | None = None
    notes: str | None = None


class PlanScanResponse(BaseModel):
    """Result of scanning a plan for blocking errors, missing data, and warnings."""

    plan: Plan
    blocking_count: int = 0
    warning_count: int = 0
    missing_data_count: int = 0
    has_issues: bool = False
    message: str = ""
