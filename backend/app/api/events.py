"""Server-Sent Events (SSE) endpoint streaming run lifecycle updates."""

from __future__ import annotations

from collections.abc import AsyncIterable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent

from app.api.deps import get_executor
from app.services.runner import RunExecutor, RunNotFoundError

router = APIRouter(tags=["events"])


@router.get("/runs/{run_id}/events", response_class=EventSourceResponse)
async def stream_run_events(
    run_id: str,
    executor: Annotated[RunExecutor, Depends(get_executor)],
) -> AsyncIterable[ServerSentEvent]:
    """Stream run.status, plan.ready, step.*, handoff.required, run.completed, and run.failed events."""
    try:
        # Validate existence eagerly before initiating SSE headers
        await executor.get_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    async for idx, msg in _aiter_enumerated(executor.subscribe(run_id)):
        yield ServerSentEvent(
            data=msg.model_dump(mode="json"),
            event=msg.event,
            id=f"{run_id}-{idx}",
        )


async def _aiter_enumerated(agen: AsyncIterable[Any]) -> AsyncIterable[tuple[int, Any]]:
    idx = 0
    async for item in agen:
        yield idx, item
        idx += 1
