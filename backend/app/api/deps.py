"""FastAPI dependency helpers."""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings
from app.services.runner import RunExecutor
from app.services.storage import ArtifactStorage


def get_executor(request: Request) -> RunExecutor:
    """Resolve RunExecutor from FastAPI app.state."""
    executor: RunExecutor = request.app.state.executor
    return executor


def get_storage(request: Request) -> ArtifactStorage:
    """Resolve ArtifactStorage from FastAPI app.state."""
    storage: ArtifactStorage = request.app.state.storage
    return storage


def get_app_settings(request: Request) -> Settings:
    """Resolve Settings from FastAPI app.state."""
    settings: Settings = request.app.state.settings
    return settings
