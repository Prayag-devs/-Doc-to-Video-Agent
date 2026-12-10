"""Run lifecycle API routes: create, plan review/edit, start, cancel, resume, detail, and artifacts."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from app.api.deps import get_app_settings, get_executor, get_storage
from app.core.allowlist import PolicyViolationError
from app.core.config import Settings
from app.models.plan import (
    Plan,
    PlanPromptRequest,
    PlanResolveRequest,
    PlanScanRequest,
    PlanScanResponse,
    PlanUpdateRequest,
)
from app.models.run import HandoffResumeRequest, RunCreateRequest, RunDetail, RunOptions
from app.services.doc_parser import UnsupportedDocumentError
from app.services.narration import list_gemini_voices, synthesize_voice_preview
from app.services.runner import RunExecutor, RunNotFoundError, RunStateError
from app.services.storage import ArtifactNotFoundError, ArtifactStorage

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", response_model=RunDetail, status_code=201)
async def create_run(
    request: Request,
    executor: Annotated[RunExecutor, Depends(get_executor)],
) -> RunDetail:
    """Create a run from either JSON (`RunCreateRequest`) or `multipart/form-data` with file upload."""
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        body = RunCreateRequest.model_validate(await request.json())
        has_prompt = bool(body.options.agent_prompt and body.options.agent_prompt.strip())
        if (not body.doc_text or not body.doc_text.strip()) and not body.options.record_whole_app and not has_prompt:
            raise HTTPException(status_code=400, detail="doc_text is required when sending JSON.")
        doc_bytes = (
            body.doc_text.encode("utf-8")
            if body.doc_text and body.doc_text.strip()
            else (
                body.options.agent_prompt.encode("utf-8")
                if body.options.agent_prompt and body.options.agent_prompt.strip()
                else b"# Whole App Walkthrough\n"
            )
        )
        doc_filename = body.doc_filename
        target_url = body.target_url
        credentials = body.credentials
        options = body.options
    else:
        form = await request.form()
        target_url_raw = form.get("target_url")
        if not isinstance(target_url_raw, str) or not target_url_raw.strip():
            raise HTTPException(status_code=400, detail="target_url form field is required.")
        target_url = target_url_raw.strip()

        credentials = _parse_json_dict(form.get("credentials"), field_name="credentials")
        options_raw = _parse_json_dict(form.get("options"), field_name="options")
        options = RunOptions.model_validate(options_raw)

        upload = form.get("doc") or form.get("file")
        doc_text_field = form.get("doc_text")
        prompt_field = form.get("agent_prompt")
        if isinstance(prompt_field, str) and prompt_field.strip() and not options.agent_prompt:
            options = options.model_copy(update={"agent_prompt": prompt_field.strip()})
        has_prompt = bool(options.agent_prompt and options.agent_prompt.strip())

        if upload is not None and not isinstance(upload, str):
            doc_bytes = await upload.read()
            doc_filename = upload.filename or "instructions.md"
        elif isinstance(doc_text_field, str) and doc_text_field.strip():
            doc_bytes = doc_text_field.encode("utf-8")
            fn_raw = form.get("doc_filename")
            doc_filename = fn_raw if isinstance(fn_raw, str) and fn_raw.strip() else "instructions.md"
        elif options.record_whole_app:
            doc_bytes = b"# Whole App Walkthrough\n"
            doc_filename = "whole_app.md"
        elif has_prompt and options.agent_prompt is not None:
            doc_bytes = options.agent_prompt.encode("utf-8")
            doc_filename = "prompt.md"
        else:
            raise HTTPException(status_code=400, detail="Provide either uploaded `doc` file, `doc_text`, or `agent_prompt`.")

    try:
        return await executor.create_run(
            target_url=target_url,
            doc_bytes=doc_bytes,
            doc_filename=doc_filename,
            credentials=credentials,
            options=options,
        )
    except (PolicyViolationError, UnsupportedDocumentError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("", response_model=list[RunDetail])
async def list_runs(executor: Annotated[RunExecutor, Depends(get_executor)]) -> list[RunDetail]:
    """List recent doc-to-video runs."""
    return await executor.list_runs()


@router.get("/voices")
async def get_tts_voices(
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> dict[str, Any]:
    """Return available Gemini 3.8 TTS voices (or curated offline defaults)."""
    return {
        "default_model": settings.gemini_tts_model,
        "default_voice": settings.gemini_tts_voice,
        "default_style": settings.gemini_tts_style,
        "voices": list_gemini_voices(settings),
    }


@router.get("/voices/preview")
async def preview_tts_voice(
    settings: Annotated[Settings, Depends(get_app_settings)],
    voice: str = "Kore",
    model: str | None = None,
    style: str | None = None,
) -> FileResponse:
    """Return a short playable WAV preview for the selected TTS voice."""
    try:
        wav_path = await asyncio.to_thread(
            synthesize_voice_preview,
            settings,
            voice=voice,
            model=model,
            style=style,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Voice preview failed: {exc}") from exc
    return FileResponse(path=wav_path, media_type="audio/wav", filename=wav_path.name)


@router.get("/{run_id}", response_model=RunDetail)
async def get_run(run_id: str, executor: Annotated[RunExecutor, Depends(get_executor)]) -> RunDetail:
    """Get run status, plan, step logs, handoff banner, and artifact links."""
    try:
        return await executor.get_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{run_id}/plan", response_model=Plan)
async def get_plan(run_id: str, executor: Annotated[RunExecutor, Depends(get_executor)]) -> Plan:
    """Retrieve the generated execution plan."""
    try:
        return await executor.get_plan(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.put("/{run_id}/plan", response_model=Plan)
async def update_plan(
    run_id: str,
    body: PlanUpdateRequest,
    executor: Annotated[RunExecutor, Depends(get_executor)],
) -> Plan:
    """Update plan steps or irreversible confirmations prior to starting."""
    try:
        return await executor.update_plan(run_id, body)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{run_id}/prompt", response_model=Plan)
async def prompt_plan(
    run_id: str,
    body: PlanPromptRequest,
    executor: Annotated[RunExecutor, Depends(get_executor)],
) -> Plan:
    """Refine a generated plan from a user prompt or auto-populate test data."""
    try:
        return await executor.prompt_plan(run_id, body)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{run_id}/resolve", response_model=Plan)
async def resolve_plan(
    run_id: str,
    executor: Annotated[RunExecutor, Depends(get_executor)],
    body: PlanResolveRequest | None = None,
) -> Plan:
    """Ask AI to resolve blocking errors or warnings in the plan."""
    try:
        return await executor.resolve_plan(run_id, body or PlanResolveRequest())
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{run_id}/scan", response_model=PlanScanResponse)
async def scan_plan(
    run_id: str,
    executor: Annotated[RunExecutor, Depends(get_executor)],
    body: PlanScanRequest | None = None,
) -> PlanScanResponse:
    """Re-scan the current plan for blocking errors, missing inputs, and warnings."""
    try:
        return await executor.scan_plan(run_id, body)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{run_id}/start", response_model=RunDetail)
async def start_run(run_id: str, executor: Annotated[RunExecutor, Depends(get_executor)]) -> RunDetail:
    """Start exploring, compiling, and recording the run in the background."""
    try:
        return await executor.start_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{run_id}/pause", response_model=RunDetail)
async def pause_run(run_id: str, executor: Annotated[RunExecutor, Depends(get_executor)]) -> RunDetail:
    """Pause an actively running execution until resumed or cancelled."""
    try:
        return await executor.pause_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{run_id}/cancel", response_model=RunDetail)
async def cancel_run(run_id: str, executor: Annotated[RunExecutor, Depends(get_executor)]) -> RunDetail:
    """Cancel an active or waiting run."""
    try:
        return await executor.cancel_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{run_id}/retry", response_model=RunDetail)
async def retry_run(run_id: str, executor: Annotated[RunExecutor, Depends(get_executor)]) -> RunDetail:
    """Retry a failed or cancelled run without spawning duplicate background processes."""
    try:
        return await executor.retry_run(run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{run_id}/resume", response_model=RunDetail)
async def resume_run(
    run_id: str,
    executor: Annotated[RunExecutor, Depends(get_executor)],
    body: HandoffResumeRequest | None = None,
) -> RunDetail:
    """Resume a run paused for CAPTCHA/2FA or irreversible-step confirmation."""
    try:
        return await executor.resume_run(run_id, body or HandoffResumeRequest())
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{run_id}/artifacts/{artifact_path:path}")
async def get_artifact(
    run_id: str,
    artifact_path: str,
    storage: Annotated[ArtifactStorage, Depends(get_storage)],
) -> FileResponse:
    """Serve generated videos, masked screenshots, storyboards, and reports."""
    try:
        resolved = storage.resolve_path(run_id, artifact_path)
    except ArtifactNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    media_type, _ = mimetypes.guess_type(str(resolved))
    suffix = resolved.suffix.lower()
    if suffix == ".webm":
        media_type = "video/webm"
    elif suffix == ".mp4":
        media_type = "video/mp4"
    elif suffix == ".mp3":
        media_type = "audio/mpeg"
    elif suffix == ".wav":
        media_type = "audio/wav"
    elif suffix == ".srt":
        media_type = "text/plain; charset=utf-8"
    elif suffix == ".json":
        media_type = "application/json"
    return FileResponse(path=resolved, media_type=media_type or "application/octet-stream", filename=resolved.name)


def _parse_json_dict(raw: Any, *, field_name: str) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if not isinstance(raw, str):
        raise HTTPException(status_code=400, detail=f"{field_name} must be a JSON string.")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON in {field_name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail=f"{field_name} must be a JSON object.")
    return parsed
