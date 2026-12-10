"""Edit Video API routes: upload, transcribe, sync, SSE progress, AI prompt proposals, music, and mux."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.api.deps import get_app_settings, get_storage, get_video_editor
from app.core.config import Settings
from app.models.video_edit import (
    BackgroundMusicTrackSchema,
    CreateAudioFromTimestampsRequest,
    VideoEditAiPromptRequest,
    VideoEditAnomalyResolveRequest,
    VideoEditDetail,
    VideoEditFillGapsRequest,
    VideoEditOptions,
    VideoEditPolishRequest,
    VideoEditProposalResolveRequest,
    VideoEditRenderRequest,
    VideoEditSegmentsUpdateRequest,
    VideoEditSelectAudioRequest,
)
from app.services.storage import ArtifactNotFoundError, ArtifactStorage
from app.services.video_editor import (
    VideoEditExecutor,
    VideoEditNotFoundError,
    VideoEditValidationError,
)

router = APIRouter(prefix="/video-edits", tags=["video-edits"])


@router.get("/music", response_model=list[BackgroundMusicTrackSchema])
async def list_copyright_safe_music(
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> list[BackgroundMusicTrackSchema]:
    """Return available copyright-safe CC0 background music tracks with licensing metadata."""
    return editor.get_music_catalog()


@router.get("/music/{track_id}/preview")
async def preview_music_track(
    track_id: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> FileResponse:
    """Stream playable preview for a local NCM audio track or generated fallback."""
    try:
        track_path = await editor.get_or_render_music_wav(track_id)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    media_type, _ = mimetypes.guess_type(track_path.name)
    return FileResponse(path=track_path, media_type=media_type or "audio/mpeg", filename=track_path.name)


@router.post("/audio-from-script", response_model=VideoEditDetail, status_code=201)
async def create_audio_from_timestamps(
    req: CreateAudioFromTimestampsRequest,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> VideoEditDetail:
    """Create synchronized narration audio (MP3/WAV/SRT/JSON) from timestamped text."""
    try:
        return await editor.create_audio_from_timestamps(req)
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("", response_model=VideoEditDetail, status_code=201)
async def upload_video_for_edit(
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    video: Annotated[UploadFile, File(...)],
    options: Annotated[str | None, Form()] = None,
    auto_polish: Annotated[bool, Form()] = True,
    script_text: Annotated[str | None, Form()] = None,
) -> VideoEditDetail:
    """Upload a video, extract audio, analyze silence/gaps, transcribe segments (or load script), and polish with AI."""
    max_bytes = settings.max_video_upload_mb * 1024 * 1024
    chunks: list[bytes] = []
    total_size = 0
    while True:
        chunk = await video.read(1024 * 1024)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Video file exceeds the maximum upload limit of {settings.max_video_upload_mb} MB. "
                    f"Please upload a video smaller than {settings.max_video_upload_mb} MB."
                ),
            )
        chunks.append(chunk)
    video_bytes = b"".join(chunks)

    parsed_opts: dict[str, Any] = {}
    if options and options.strip():
        try:
            loaded = json.loads(options)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON in options: {exc}") from exc
        if not isinstance(loaded, dict):
            raise HTTPException(status_code=400, detail="options field must be a JSON object.")
        parsed_opts = loaded

    try:
        opts = VideoEditOptions.model_validate(parsed_opts)
        return await editor.create_edit(
            video_bytes=video_bytes,
            filename=video.filename or "video.mp4",
            options=opts,
            auto_polish=auto_polish,
            script_text=script_text,
        )
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("", response_model=list[VideoEditDetail])
async def list_video_edits(
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> list[VideoEditDetail]:
    """List recent Edit Video jobs newest-first."""
    return await editor.list_edits()


@router.get("/{edit_id}", response_model=VideoEditDetail)
async def get_video_edit(
    edit_id: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> VideoEditDetail:
    """Get current status, separate original/AI transcripts, issues, activity log, proposals, and artifacts."""
    try:
        return await editor.get_edit(edit_id)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{edit_id}/events")
async def stream_video_edit_events(
    edit_id: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> StreamingResponse:
    """Stream real-time backend activity log & progress events for a Video Edit job."""
    try:
        snapshot = await editor.get_edit(edit_id)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    async def event_generator() -> AsyncIterator[str]:
        queue = editor.subscribe(edit_id)
        try:
            for item in snapshot.activity_log:
                yield f"event: activity\ndata: {item.model_dump_json()}\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if msg is None:
                    yield f"event: done\ndata: {json.dumps({'edit_id': edit_id})}\n\n"
                    break
                yield f"event: activity\ndata: {msg.model_dump_json()}\n\n"
        finally:
            editor.unsubscribe(edit_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.put("/{edit_id}/segments", response_model=VideoEditDetail)
async def save_video_edit_segments(
    edit_id: str,
    req: VideoEditSegmentsUpdateRequest,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> VideoEditDetail:
    """Persist user edits to AI transcript segments and audio/music settings without altering original transcript."""
    try:
        return await editor.update_segments(edit_id, req)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{edit_id}/polish", response_model=VideoEditDetail)
async def polish_video_edit_transcript(
    edit_id: str,
    req: VideoEditPolishRequest,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> VideoEditDetail:
    """Re-polish AI transcript grammar, spelling, and continuity while preserving original transcript."""
    try:
        return await editor.polish_segments(edit_id, req)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{edit_id}/ai-edit", response_model=VideoEditDetail)
async def create_ai_edit_proposal(
    edit_id: str,
    req: VideoEditAiPromptRequest,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> VideoEditDetail:
    """Generate a contextual AI edit preview proposal requiring explicit user approval."""
    try:
        return await editor.propose_ai_edit(edit_id, req)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{edit_id}/proposals/{proposal_id}/resolve", response_model=VideoEditDetail)
async def resolve_ai_edit_proposal(
    edit_id: str,
    proposal_id: str,
    req: VideoEditProposalResolveRequest,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> VideoEditDetail:
    """Approve (applying proposed edits/music) or reject a pending AI edit proposal."""
    try:
        return await editor.resolve_proposal(edit_id, proposal_id, req)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{edit_id}/select-audio", response_model=VideoEditDetail)
async def ai_select_background_audio(
    edit_id: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
    req: VideoEditSelectAudioRequest | None = None,
) -> VideoEditDetail:
    """Have the LLM choose the best matching track from the local NCM directory with license verification."""
    try:
        return await editor.select_background_audio(edit_id, req or VideoEditSelectAudioRequest())
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{edit_id}/fill-gaps", response_model=VideoEditDetail)
async def fill_gaps_with_ai_endpoint(
    edit_id: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
    req: VideoEditFillGapsRequest | None = None,
) -> VideoEditDetail:
    """Detect missing narration gaps, synthesize preview audio, and return editable AI proposals."""
    try:
        return await editor.fill_gaps_with_ai(edit_id, req or VideoEditFillGapsRequest())
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{edit_id}/anomalies/{anomaly_id}/resolve", response_model=VideoEditDetail)
async def resolve_comparison_anomaly(
    edit_id: str,
    anomaly_id: str,
    req: VideoEditAnomalyResolveRequest,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> VideoEditDetail:
    """Apply an approved anomaly fix or dismiss a warning, then re-run comparison validation."""
    try:
        return await editor.resolve_anomaly(edit_id, anomaly_id, req)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{edit_id}/validate", response_model=VideoEditDetail)
async def validate_original_vs_edited(
    edit_id: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
) -> VideoEditDetail:
    """Explicitly re-run Original vs Edited comparison & anomaly detection."""
    try:
        return await editor.rerun_comparison_validation(edit_id)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{edit_id}/render", response_model=VideoEditDetail)
async def render_edited_video(
    edit_id: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
    req: VideoEditRenderRequest | None = None,
) -> VideoEditDetail:
    """Synthesize updated voiceover audio (+ optional music) and remux cleanly onto untouched video frames."""
    try:
        return await editor.start_render(edit_id, req)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{edit_id}/retry", response_model=VideoEditDetail)
async def retry_video_edit(
    edit_id: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
    req: VideoEditRenderRequest | None = None,
) -> VideoEditDetail:
    """Resume an interrupted/failed edit from saved transcript & cached TTS clips without wasting tokens."""
    try:
        return await editor.retry_edit(edit_id, req)
    except VideoEditNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VideoEditValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{edit_id}/artifacts/{rel_path:path}")
async def download_video_edit_artifact(
    edit_id: str,
    rel_path: str,
    editor: Annotated[VideoEditExecutor, Depends(get_video_editor)],
    storage: Annotated[ArtifactStorage, Depends(get_storage)],
) -> FileResponse:
    """Download original video, edited video, MP3 track, transcript JSON, or subtitles SRT."""
    try:
        await editor.get_edit(edit_id)
        path = storage.resolve_video_edit_path(edit_id, rel_path)
    except (VideoEditNotFoundError, ArtifactNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    media_type, _ = mimetypes.guess_type(path.name)
    return FileResponse(path=path, media_type=media_type or "application/octet-stream", filename=path.name)
