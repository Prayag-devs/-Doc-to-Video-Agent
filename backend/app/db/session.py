"""Async SQLAlchemy engine and session factory."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.db.models import Base


def normalize_async_database_url(url: str) -> str:
    """Ensure SQLite/PostgreSQL URLs use an async SQLAlchemy driver."""
    if url.startswith("sqlite:///"):
        return url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    return url


def make_engine_and_sessionmaker(
    database_url: str,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create an async SQLAlchemy engine and session factory, ensuring SQLite parent dir exists."""
    async_url = normalize_async_database_url(database_url)
    if async_url.startswith("sqlite+aiosqlite:///"):
        db_file = async_url.removeprefix("sqlite+aiosqlite:///")
        if db_file and db_file != ":memory:":
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(async_url, future=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    return engine, session_factory


_VIDEO_EDIT_COMPAT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("original_segments_json", "JSON NOT NULL DEFAULT '[]'"),
    ("timeline_issues_json", "JSON NOT NULL DEFAULT '[]'"),
    ("activity_log_json", "JSON NOT NULL DEFAULT '[]'"),
    ("proposals_json", "JSON NOT NULL DEFAULT '[]'"),
    ("ai_audio_selection_json", "JSON"),
    ("comparison_json", "JSON"),
    ("progress_pct", "INTEGER NOT NULL DEFAULT 0"),
    ("current_operation", "VARCHAR(255)"),
)


async def init_db(engine: AsyncEngine) -> None:
    """Create schema tables and backfill additive columns on existing SQLite dev DBs."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        if engine.dialect.name == "sqlite":
            rows = (await conn.execute(text("PRAGMA table_info(video_edits)"))).fetchall()
            existing = {str(r[1]) for r in rows}
            for col_name, col_ddl in _VIDEO_EDIT_COMPAT_COLUMNS:
                if col_name not in existing:
                    await conn.execute(text(f"ALTER TABLE video_edits ADD COLUMN {col_name} {col_ddl}"))
