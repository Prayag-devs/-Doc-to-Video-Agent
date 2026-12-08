"""Deterministic storyboard, structured locator, and exploration trace models."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.models.plan import InputMode
from app.services.telemetry import PerformanceTier

StoryboardActionType = Literal[
    "goto",
    "click",
    "fill",
    "press",
    "select",
    "scroll",
    "wait_for",
    "assert",
    "pause",
    "chapter",
]

LocatorStrategy = Literal[
    "get_by_role",
    "get_by_label",
    "get_by_placeholder",
    "get_by_text",
    "get_by_test_id",
    "get_by_alt_text",
    "get_by_title",
    "locator",
]


class StructuredLocator(BaseModel):
    """Serializable, eval-free representation of a normalized Playwright locator."""

    strategy: LocatorStrategy
    value: str
    name: str | None = None
    exact: bool | None = None
    nth: int | None = None
    within: StructuredLocator | None = None
    frame_locator: StructuredLocator | None = None


StructuredLocator.model_rebuild()


class StoryboardStep(BaseModel):
    """Deterministic action instruction replayed without model calls."""

    id: str
    plan_step_id: str | None = None
    order: int = Field(ge=1)
    action: StoryboardActionType
    description: str = ""
    chapter_title: str | None = None
    chapter_id: str | None = None
    chapter_description: str | None = None
    narration_text: str | None = None
    locator: StructuredLocator | None = None
    value: str | None = None
    input_mode: InputMode = "human_type"
    url: str | None = None
    timeout_ms: int = Field(default=10_000, ge=100)
    wait_after_ms: int = Field(default=300, ge=0)
    expected_text: str | None = None
    expected_url_contains: str | None = None
    critical: bool = True
    confirmed: bool = False


class Storyboard(BaseModel):
    """Compiled deterministic browser script ready for clean screencast replay."""

    version: str = "1.0"
    run_id: str
    target_url: str
    requires_auth: bool = False
    viewport_width: int = Field(default=1920, ge=320)
    viewport_height: int = Field(default=1080, ge=240)
    steps: list[StoryboardStep] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TraceStep(BaseModel):
    """Single observed-decided-acted-verified record from unrecorded exploration."""

    plan_step_id: str
    order: int = Field(ge=1)
    title: str
    action: StoryboardActionType
    url_before: str
    url_after: str
    chosen_ref: str | None = None
    locator: StructuredLocator | None = None
    input_value: str | None = None
    input_mode: InputMode = "human_type"
    chapter_id: str | None = None
    expected_text: str | None = None
    expected_url_contains: str | None = None
    confidence: float | None = None
    used_fallback: bool = False
    verified: bool = False
    verification_score: float | None = None
    measured_settle_ms: int | None = None
    network_latency_ms: int | None = None
    condition_matched: str | None = None
    performance_tier: PerformanceTier | None = None
    screenshot_path: str | None = None
    error: str | None = None
    critical: bool = True
    confirmed: bool = False


class ExplorationTrace(BaseModel):
    """Complete trace produced by Explorer before compilation into a Storyboard."""

    run_id: str
    target_url: str
    requires_auth: bool = False
    steps: list[TraceStep] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
