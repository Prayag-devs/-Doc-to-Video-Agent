"""Run lifecycle, API schemas, step log entries, artifacts, and SSE event models."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.plan import InputMode, Plan
from app.models.storyboard import Storyboard


class RunStatus(StrEnum):
    """Lifecycle states of a doc-to-video run."""

    PENDING = "pending"
    PLANNING = "planning"
    PLANNED = "planned"
    EXPLORING = "exploring"
    COMPILING = "compiling"
    RECORDING = "recording"
    REPAIRING = "repairing"
    PAUSED = "paused"
    WAITING_HANDOFF = "waiting_handoff"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(StrEnum):
    """Execution states of an individual step."""

    PENDING = "pending"
    STARTED = "started"
    DECIDED = "decided"
    ACTED = "acted"
    VERIFIED = "verified"
    FAILED = "failed"
    REPAIRED = "repaired"
    SKIPPED = "skipped"


EventType = Literal[
    "run.status",
    "plan.ready",
    "plan.adapted",
    "app.discovered",
    "perf.metric",
    "chapter.completed",
    "step.started",
    "step.decision",
    "step.action",
    "step.verified",
    "step.failed",
    "handoff.required",
    "run.completed",
    "run.failed",
]


class RunOptions(BaseModel):
    """Configurable per-run execution options."""

    fps: int = Field(default=30, ge=1, le=60)
    convert_mp4: bool = False
    use_stub: bool = False
    headless: bool = True
    decision_provider: Literal["jev", "openai", "stub"] | None = None
    auto_start: bool = False
    narrate: bool = False
    narration_script: dict[str, str] = Field(default_factory=dict)
    tts_model: str | None = None
    tts_voice: str | None = None
    tts_style: str | None = None
    record_whole_app: bool = False
    default_input_mode: InputMode = "human_type"
    adaptive_replan: bool = True
    segment_by_chapter: bool | None = None
    max_steps_per_run: int | None = Field(default=None, ge=1, le=1000)
    max_run_seconds: int | None = Field(default=None, ge=10, le=14400)
    max_cost_usd: float | None = Field(default=None, ge=0.0, le=100.0)
    max_discovery_routes: int = Field(default=12, ge=1, le=50)
    agent_prompt: str | None = None
    test_environment: bool = True


class RunCreateRequest(BaseModel):
    """JSON body alternative to multipart `POST /runs`."""

    target_url: str
    doc_text: str | None = None
    doc_filename: str = "instructions.md"
    credentials: dict[str, str] = Field(default_factory=dict)
    options: RunOptions = Field(default_factory=RunOptions)


class StepLogEntry(BaseModel):
    """Structured step execution record for UI timeline and final step report."""

    step_id: str
    order: int = Field(ge=1)
    title: str
    phase: Literal["explore", "replay", "repair"] = "explore"
    status: StepStatus
    action: str | None = None
    confidence: float | None = None
    used_fallback: bool = False
    screenshot_url: str | None = None
    error: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


ArtifactKind = Literal[
    "video_webm",
    "video_mp4",
    "audio_mp3",
    "audio_wav",
    "timestamps",
    "screenshot",
    "storyboard",
    "report",
    "trace",
]


class ArtifactInfo(BaseModel):
    """Metadata and download path for a generated run artifact."""

    name: str
    kind: ArtifactKind
    path: str
    url: str
    size_bytes: int = 0


class HandoffInfo(BaseModel):
    """Human intervention prompt when the supervisor pauses a run."""

    reason: str
    step_id: str | None = None
    step_title: str | None = None
    action_hint: str | None = None
    expected_input: str | None = None
    secret_key: str | None = None
    current_url: str | None = None
    screenshot_url: str | None = None
    instructions: str = "Resolve the blocker (e.g., CAPTCHA/2FA or confirm action) and resume."


class HandoffResumeRequest(BaseModel):
    """Optional payload when resuming a paused run."""

    confirm_step_ids: list[str] = Field(default_factory=list)
    updated_credentials: dict[str, str] = Field(default_factory=dict)
    updated_input_value: str | None = None
    note: str | None = None
    resolve_with_ai: bool = False


class RunModelInfo(BaseModel):
    """Model metadata associated with a run."""

    planner_model: str
    complex_planner_model: str
    decision_provider: str
    decision_model: str
    fallback_model: str
    tts_model: str | None = None
    tts_voice: str | None = None


class RunDetail(BaseModel):
    """Full run state returned by `GET /runs/{id}`."""

    id: str
    status: RunStatus
    target_url: str
    doc_filename: str
    options: RunOptions
    plan: Plan | None = None
    storyboard: Storyboard | None = None
    steps: list[StepLogEntry] = Field(default_factory=list)
    artifacts: list[ArtifactInfo] = Field(default_factory=list)
    handoff: HandoffInfo | None = None
    model_info: RunModelInfo | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SSEEventMessage(BaseModel):
    """Typed SSE event payload pushed to clients."""

    event: EventType
    run_id: str
    step_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
