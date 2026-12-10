"""FastAPI application factory and lifespan setup."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.events import router as events_router
from app.api.runs import router as runs_router
from app.api.uploads import router as uploads_router
from app.api.video_edits import router as video_edits_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.db.session import init_db, make_engine_and_sessionmaker
from app.services.runner import AsyncioRunExecutor
from app.services.storage import LocalArtifactStorage
from app.services.video_editor import VideoEditExecutor


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = settings or get_settings()
    configure_logging()

    engine, session_factory = make_engine_and_sessionmaker(cfg.database_url)
    storage = LocalArtifactStorage(cfg.artifact_dir)
    executor = AsyncioRunExecutor(
        settings=cfg,
        session_factory=session_factory,
        storage=storage,
        dynamic_env=(settings is None),
    )
    video_editor = VideoEditExecutor(
        settings=cfg,
        session_factory=session_factory,
        storage=storage,
        dynamic_env=(settings is None),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        app.state.dynamic_env = settings is None
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.storage = storage
        app.state.executor = executor
        app.state.video_editor = video_editor
        await init_db(engine)
        await video_editor.recover_stale_jobs()
        try:
            yield
        finally:
            await video_editor.shutdown()
            await executor.shutdown()
            await engine.dispose()

    application = FastAPI(
        title="Doc-to-Video Agent API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.settings = cfg
    application.state.dynamic_env = settings is None
    application.state.engine = engine
    application.state.session_factory = session_factory
    application.state.storage = storage
    application.state.executor = executor
    application.state.video_editor = video_editor

    application.include_router(uploads_router)
    application.include_router(runs_router)
    application.include_router(events_router)
    application.include_router(video_edits_router)

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
