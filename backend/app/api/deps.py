"""FastAPI dependency helpers."""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings, get_settings
from app.services.runner import RunExecutor
from app.services.storage import ArtifactStorage
from app.services.video_editor import VideoEditExecutor


def get_executor(request: Request) -> RunExecutor:
    """Resolve RunExecutor from FastAPI app.state."""
    executor: RunExecutor = request.app.state.executor
    return executor


def get_video_editor(request: Request) -> VideoEditExecutor:
    """Resolve VideoEditExecutor from FastAPI app.state."""
    video_editor: VideoEditExecutor = request.app.state.video_editor
    return video_editor


def get_storage(request: Request) -> ArtifactStorage:
    """Resolve ArtifactStorage from FastAPI app.state."""
    storage: ArtifactStorage = request.app.state.storage
    return storage


def get_app_settings(request: Request) -> Settings:
    """Resolve Settings (reloading `.env` dynamically when running from default env config)."""
    if getattr(request.app.state, "dynamic_env", False):
        fresh = get_settings()
        request.app.state.settings = fresh
        return fresh
    settings: Settings = request.app.state.settings
    return settings
