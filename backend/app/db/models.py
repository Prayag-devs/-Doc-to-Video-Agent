"""SQLAlchemy 2.0 ORM models supporting PostgreSQL and SQLite."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for doc2video database tables."""


def _utcnow() -> datetime:
    return datetime.now(UTC)


class RunRecord(Base):
    """Persisted metadata, plan, storyboard, and status for a doc2video run (never stores raw secrets)."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="pending")
    target_url: Mapped[str] = mapped_column(Text)
    doc_filename: Mapped[str] = mapped_column(String(255), default="instructions.md")
    doc_text: Mapped[str] = mapped_column(Text, default="")
    options_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    plan_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    storyboard_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    handoff_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    step_logs: Mapped[list[StepLogRecord]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="StepLogRecord.id"
    )
    artifacts: Mapped[list[ArtifactRecord]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="ArtifactRecord.id"
    )


class StepLogRecord(Base):
    """Persisted step execution timeline entries."""

    __tablename__ = "step_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("runs.id", ondelete="CASCADE"), index=True
    )
    step_id: Mapped[str] = mapped_column(String(64))
    order: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(512))
    phase: Mapped[str] = mapped_column(String(32), default="explore")
    status: Mapped[str] = mapped_column(String(32))
    action: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    used_fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    screenshot_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    run: Mapped[RunRecord] = relationship(back_populates="step_logs")


class ArtifactRecord(Base):
    """Persisted artifact metadata rows."""

    __tablename__ = "artifacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("runs.id", ondelete="CASCADE"), index=True
    )
    name: Mapped[str] = mapped_column(String(255))
    kind: Mapped[str] = mapped_column(String(64))
    rel_path: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    run: Mapped[RunRecord] = relationship(back_populates="artifacts")


class VideoEditRecord(Base):
    """Persisted job state, probed media info, transcript segments, and outputs for Edit Video Mode."""

    __tablename__ = "video_edits"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), index=True, default="uploaded")
    source_filename: Mapped[str] = mapped_column(String(255))
    media_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    options_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    original_segments_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    segments_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    timeline_issues_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    activity_log_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    proposals_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    ai_audio_selection_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    comparison_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    progress_pct: Mapped[int] = mapped_column(Integer, default=0)
    current_operation: Mapped[str | None] = mapped_column(String(255), nullable=True)
    polish_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )
