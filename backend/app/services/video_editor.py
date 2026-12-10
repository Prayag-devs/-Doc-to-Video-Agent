"""Edit Video Mode orchestration: audio extraction, timestamped STT, AI transcript polish, and lossless mux."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from gemini_audio_pipeline import (
    AudioAnalysisReport,
    AudioTimelineEvent,
    AudioTimelineTracker,
    BackgroundMusicTrack,
    FFmpegMuxError,
    TTSEngine,
    analyze_wav_activity,
    export_timeline_audio,
    extract_audio_for_stt,
    fit_segment_tempos,
    get_music_track,
    probe_media_info,
    render_music_track_wav,
    replace_video_audio_copy,
    scan_local_audio_directory,
    split_audio_chunks,
)
from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.db.models import VideoEditRecord
from app.models.run import RunOptions
from app.models.video_edit import (
    AiAudioSelectionResult,
    AudioTimelineIssue,
    BackgroundMusicTrackSchema,
    CreateAudioFromTimestampsRequest,
    MediaMetadata,
    TimestampedAudioSegmentInput,
    TranscriptSegment,
    VideoEditActivityEntry,
    VideoEditAiPromptRequest,
    VideoEditAnomalyResolveRequest,
    VideoEditComparisonReport,
    VideoEditDetail,
    VideoEditFillGapsRequest,
    VideoEditOptions,
    VideoEditPolishRequest,
    VideoEditProposal,
    VideoEditProposalResolveRequest,
    VideoEditRenderRequest,
    VideoEditSegmentsUpdateRequest,
    VideoEditSelectAudioRequest,
    VideoEditStatus,
    WordTiming,
)
from app.services.narration import create_tts_engine, sanitize_narration_text
from app.services.openai_client import OpenAIResponsesClient
from app.services.storage import ArtifactStorage
from app.services.video_edit_comparison import (
    apply_anomaly_correction,
    build_comparison_and_anomalies,
)
from app.services.video_edit_sync import (
    align_segments_with_audio,
    detect_audio_timeline_issues,
    generate_ai_edit_proposal,
    generate_gap_fill_proposal,
    merge_broken_sentences,
    select_best_local_audio_track,
    tighten_unnecessary_pauses,
)

logger = get_logger("video_editor")

ALLOWED_VIDEO_EXTENSIONS = frozenset({".mp4", ".webm", ".mov", ".mkv", ".m4v"})


class VideoEditNotFoundError(KeyError):
    """Raised when a `video_edits` job ID does not exist."""


class VideoEditValidationError(ValueError):
    """Raised when uploaded video media, size, state, or segments fail validation."""


def _format_tts_error(exc: Exception) -> tuple[str, bool]:
    """Return a readable error message plus whether the failure is a rate-limit / quota error."""
    raw = str(exc).strip() or exc.__class__.__name__
    msg_match = re.search(r"""['"]message['"]\s*:\s*['"]([^'"]+)['"]""", raw)
    clean_msg = msg_match.group(1).strip() if msg_match else raw
    lowered = raw.lower()
    is_rate_limit = any(
        tok in lowered
        for tok in ("429", "too_many_requests", "rate limit", "requests per day", "quota", "resource exhausted")
    )
    return clean_msg, is_rate_limit


def _extract_rate_limit_retry_seconds(exc: Exception) -> tuple[float | None, bool]:
    """Parse dynamic retry delay (seconds) from API message or Retry-After header, plus daily-quota flag."""
    raw = str(exc).strip()
    lowered = raw.lower()
    is_daily = any(
        tok in lowered
        for tok in ("per day", "requests per day", "daily", "insufficient_quota", "exceeded your current quota")
    )

    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers is not None:
        ra = headers.get("retry-after") or headers.get("Retry-After")
        if ra is not None:
            try:
                return max(0.5, float(str(ra).strip())), is_daily
            except ValueError:
                pass

    span = re.search(r"retry\s+(?:in|after)\s+([0-9hms.\s]+)", lowered)
    if span:
        expr = span.group(1)
        total_sec = 0.0
        found = False
        for unit, mult in (("h", 3600.0), ("m(?!s)", 60.0), ("ms", 0.001), ("s", 1.0)):
            for m in re.finditer(rf"(\d+(?:\.\d+)?)\s*{unit}", expr):
                total_sec += float(m.group(1)) * mult
                found = True
        if found:
            return max(0.5, total_sec), is_daily

    _, is_rl = _format_tts_error(exc)
    if is_rl:
        return 20.0, is_daily
    return None, is_daily


def _parse_timecode_ms(token: str) -> int:
    """Parse `HH:MM:SS.mmm`, `MM:SS.mmm`, `MM:SS`, or `12.5s` / `12.5` into milliseconds."""
    clean = token.strip().replace(",", ".")
    if clean.lower().endswith("ms"):
        return max(0, round(float(clean[:-2].strip())))
    if clean.lower().endswith("s"):
        return max(0, round(float(clean[:-1].strip()) * 1000))
    if ":" in clean:
        parts = [float(p) for p in clean.split(":")]
        if len(parts) == 2:
            mins, secs = parts
            return max(0, round((mins * 60.0 + secs) * 1000))
        if len(parts) == 3:
            hrs, mins, secs = parts
            return max(0, round((hrs * 3600.0 + mins * 60.0 + secs) * 1000))
    return max(0, round(float(clean) * 1000))


_TC_ATOM = r"(?:\d{1,2}:\d{2}:\d{2}(?:[.,]\d{1,3})?|\d{1,3}:\d{2}(?:[.,]\d{1,3})?|\d+(?:\.\d+)?(?:ms|s)?)"
_DASH_ALT = "(?:-|\u2013|\u2014|to|-->|->)"
_TRAILING_SEP = "[:\\-\u2013\u2014]?"
_RANGE_LINE_RE = re.compile(
    rf"^\s*[\[\(]?\s*({_TC_ATOM})\s*{_DASH_ALT}\s*({_TC_ATOM})\s*[\]\)]?\s*{_TRAILING_SEP}\s*(.*)$",
    re.IGNORECASE,
)
_START_ONLY_RE = re.compile(
    rf"^\s*[\[\(]?\s*(\d{{1,2}}:\d{{2}}(?::\d{{2}})?(?:[.,]\d{{1,3}})?|\d+(?:\.\d+)?s)\s*[\]\)]?\s*{_TRAILING_SEP}\s+(.+)$",
    re.IGNORECASE,
)


def parse_timestamped_script(script_text: str) -> list[TimestampedAudioSegmentInput]:
    """Parse pasted timestamped narration (`[00:00 - 00:05] Text`, SRT, or `00:00 Text`) into segments."""
    raw_lines = script_text.replace("\r\n", "\n").split("\n")
    pending: list[tuple[int, int | None, str]] = []
    idx = 0
    while idx < len(raw_lines):
        line = raw_lines[idx].strip()
        idx += 1
        if not line:
            continue
        # Skip numeric SRT index line followed by a timestamp range line
        if line.isdigit() and idx < len(raw_lines) and _RANGE_LINE_RE.match(raw_lines[idx].strip()):
            continue
        range_m = _RANGE_LINE_RE.match(line)
        if range_m:
            st_ms = _parse_timecode_ms(range_m.group(1))
            en_ms = _parse_timecode_ms(range_m.group(2))
            body = range_m.group(3).strip()
            if not body:
                # Multi-line block (such as SRT) immediately following timestamp line
                body_lines: list[str] = []
                while idx < len(raw_lines):
                    nxt = raw_lines[idx].strip()
                    if not nxt or _RANGE_LINE_RE.match(nxt) or _START_ONLY_RE.match(nxt):
                        break
                    body_lines.append(nxt)
                    idx += 1
                body = " ".join(body_lines).strip()
            if body:
                pending.append((st_ms, en_ms, body))
            continue
        start_m = _START_ONLY_RE.match(line)
        if start_m:
            st_ms = _parse_timecode_ms(start_m.group(1))
            body = start_m.group(2).strip()
            if body:
                pending.append((st_ms, None, body))
            continue
        if pending:
            prev_st, prev_en, prev_txt = pending[-1]
            pending[-1] = (prev_st, prev_en, f"{prev_txt} {line}".strip())
        else:
            raise VideoEditValidationError(
                f"Could not parse timestamp on line: {line!r}. "
                "Use e.g. '[00:00 - 00:05] Your narration text' or '00:00 Your narration text'."
            )

    if not pending:
        raise VideoEditValidationError("Enter at least one timestamped text segment.")

    resolved: list[TimestampedAudioSegmentInput] = []
    for i, (st_ms, maybe_en_ms, body) in enumerate(pending):
        if maybe_en_ms is None:
            if i + 1 < len(pending) and pending[i + 1][0] > st_ms:
                resolved_en = pending[i + 1][0]
            else:
                words = max(1, len(body.split()))
                resolved_en = st_ms + max(2500, words * 420)
        else:
            resolved_en = maybe_en_ms
        if resolved_en <= st_ms:
            raise VideoEditValidationError(
                f"End timestamp ({resolved_en} ms) must be after start timestamp ({st_ms} ms) for {body[:40]!r}."
            )
        resolved.append(TimestampedAudioSegmentInput(start_ms=st_ms, end_ms=resolved_en, text=body))
    resolved.sort(key=lambda item: item.start_ms)
    return resolved


class Transcriber(ABC):
    """Abstract speech-to-text provider extracting timestamped speech segments."""

    @abstractmethod
    async def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "en",
        duration_ms: int = 0,
    ) -> list[TranscriptSegment]:
        """Transcribe `audio_path` into ordered `TranscriptSegment` items."""


class TranscriptPolisher(ABC):
    """Abstract AI transcript editor improving grammar, spelling, and professional tone."""

    @abstractmethod
    async def polish(
        self,
        segments: Sequence[TranscriptSegment],
        *,
        custom_prompt: str | None = None,
        target_language: str = "en",
        use_raw: bool = False,
    ) -> tuple[list[TranscriptSegment], str]:
        """Return updated `(segments, summary)` preserving timestamps."""


class _PolishSegmentItem(BaseModel):
    id: str
    polished_text: str


class _PolishOutputSchema(BaseModel):
    segments: list[_PolishSegmentItem] = Field(default_factory=list)
    summary: str = "Fixed grammar, spelling, and upgraded narration to a clear professional tone."


def _split_text_into_timed_segments(
    text: str,
    *,
    offset_ms: int,
    total_ms: int,
    start_index: int,
) -> list[TranscriptSegment]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return []
    safe_dur = max(1000, total_ms or len(sentences) * 3000)
    total_words = max(1, sum(max(1, len(s.split())) for s in sentences))
    cursor = offset_ms
    segments: list[TranscriptSegment] = []
    for i, sent in enumerate(sentences):
        idx = start_index + i
        share = max(1, len(sent.split())) / total_words
        seg_ms = (offset_ms + safe_dur - cursor) if i == len(sentences) - 1 else max(800, int(safe_dur * share))
        end_ms = max(cursor + 300, min(offset_ms + safe_dur, cursor + seg_ms))
        segments.append(
            TranscriptSegment(
                id=f"seg-{idx}",
                index=idx,
                start_ms=cursor,
                end_ms=end_ms,
                raw_text=sent,
                edited_text=sent,
            )
        )
        cursor = end_ms
    return segments


class OpenAIAudioTranscriber(Transcriber):
    """Timestamped STT backed by OpenAI Audio Transcriptions (`whisper-1` / `gpt-4o-transcribe`)."""

    def __init__(self, *, api_key: str, model: str = "whisper-1") -> None:
        self._client = AsyncOpenAI(api_key=api_key, timeout=180.0, max_retries=1)
        self._model = model

    async def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "en",
        duration_ms: int = 0,
    ) -> list[TranscriptSegment]:
        chunk_dir = audio_path.parent / "_chunks"
        chunks = await asyncio.to_thread(split_audio_chunks, audio_path, chunk_dir)
        all_segments: list[TranscriptSegment] = []
        seq = 1
        try:
            for offset_ms, chunk_path in chunks:
                chunk_probe = await asyncio.to_thread(probe_media_info, chunk_path)
                chunk_dur = chunk_probe.duration_ms or max(1000, duration_ms - offset_ms)
                with chunk_path.open("rb") as fh:
                    kwargs: dict[str, Any] = {
                        "model": self._model,
                        "file": fh,
                        "response_format": "verbose_json",
                        "timestamp_granularities": ["word", "segment"],
                    }
                    if language:
                        kwargs["language"] = language
                    try:
                        resp = await self._client.audio.transcriptions.create(**kwargs)
                    except BadRequestError:
                        try:
                            kwargs["timestamp_granularities"] = ["segment"]
                            resp = await self._client.audio.transcriptions.create(**kwargs)
                        except BadRequestError:
                            kwargs.pop("timestamp_granularities", None)
                            kwargs["response_format"] = "json"
                            resp = await self._client.audio.transcriptions.create(**kwargs)

                raw_words = getattr(resp, "words", None)
                chunk_words: list[WordTiming] = []
                if isinstance(raw_words, list):
                    for w_item in raw_words:
                        w_txt = str(getattr(w_item, "word", None) or (w_item.get("word") if isinstance(w_item, dict) else "")).strip()
                        if not w_txt:
                            continue
                        w_st = float(getattr(w_item, "start", 0.0) if not isinstance(w_item, dict) else w_item.get("start", 0.0))
                        w_en = float(getattr(w_item, "end", 0.0) if not isinstance(w_item, dict) else w_item.get("end", 0.0))
                        wst_ms = offset_ms + max(0, int(w_st * 1000))
                        wen_ms = max(wst_ms + 40, offset_ms + int(w_en * 1000))
                        chunk_words.append(WordTiming(word=w_txt, start_ms=wst_ms, end_ms=wen_ms))

                raw_segs = getattr(resp, "segments", None)
                if isinstance(raw_segs, list) and raw_segs:
                    for item in raw_segs:
                        txt = str(getattr(item, "text", None) or (item.get("text") if isinstance(item, dict) else "")).strip()
                        if not txt:
                            continue
                        st_sec = float(getattr(item, "start", 0.0) if not isinstance(item, dict) else item.get("start", 0.0))
                        en_sec = float(getattr(item, "end", 0.0) if not isinstance(item, dict) else item.get("end", 0.0))
                        st_ms = offset_ms + max(0, int(st_sec * 1000))
                        en_ms = max(st_ms + 300, offset_ms + int(en_sec * 1000))
                        seg_words = [
                            w for w in chunk_words if w.end_ms >= st_ms - 60 and w.start_ms <= en_ms + 60
                        ]
                        all_segments.append(
                            TranscriptSegment(
                                id=f"seg-{seq}",
                                index=seq,
                                start_ms=st_ms,
                                end_ms=en_ms,
                                raw_text=txt,
                                edited_text=txt,
                                words=seg_words,
                                origin="original_asr",
                                source_segment_ids=[f"seg-{seq}"],
                            )
                        )
                        seq += 1
                else:
                    full_text = str(getattr(resp, "text", "") or "").strip()
                    split_segs = _split_text_into_timed_segments(
                        full_text,
                        offset_ms=offset_ms,
                        total_ms=chunk_dur,
                        start_index=seq,
                    )
                    all_segments.extend(split_segs)
                    seq += len(split_segs)
        finally:
            await self._client.close()
        return all_segments


class StubTranscriber(Transcriber):
    """Deterministic offline transcriber for unit/integration tests and stub mode."""

    async def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "en",
        duration_ms: int = 0,
    ) -> list[TranscriptSegment]:
        del audio_path, language
        safe_total = max(3_000, duration_ms or 6_000)
        mid = safe_total // 2
        return [
            TranscriptSegment(
                id="seg-1",
                index=1,
                start_ms=0,
                end_ms=mid,
                raw_text="Uh hello everyone, today we gonna login into the dashboard and check teh menu.",
                edited_text="Uh hello everyone, today we gonna login into the dashboard and check teh menu.",
            ),
            TranscriptSegment(
                id="seg-2",
                index=2,
                start_ms=mid,
                end_ms=safe_total,
                raw_text="Um click save button to create new record and verify all details cleanly.",
                edited_text="Um click save button to create new record and verify all details cleanly.",
            ),
        ]


class OpenAITranscriptPolisher(TranscriptPolisher):
    """Uses OpenAI Responses structured output to correct grammar, spelling, and tone across segments."""

    def __init__(self, *, client: OpenAIResponsesClient, model: str = "gpt-6.2-sol") -> None:
        self._client = client
        self._model = model

    async def polish(
        self,
        segments: Sequence[TranscriptSegment],
        *,
        custom_prompt: str | None = None,
        target_language: str = "en",
        use_raw: bool = False,
    ) -> tuple[list[TranscriptSegment], str]:
        if not segments:
            return [], "No speech segments to polish."
        instructions = (
            "You are a professional voiceover editor refining video narration transcripts. "
            "Fix all spelling, grammar, punctuation, and verbal fillers ('uh', 'um', false starts) "
            "and rewrite awkward phrasing into clear, natural, professional spoken narration. "
            "Keep exact product names, codes, and numbers accurate, keep every segment `id` unchanged, "
            "and respect each segment's spoken pacing budget (`target_max_words`) so the audio fits comfortably "
            "within the original video timestamps."
        )
        payload = [
            {
                "id": seg.id,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "target_max_words": max(6, int(((max(800, seg.end_ms - seg.start_ms)) / 1000.0) * 2.8)),
                "text": seg.raw_text if use_raw else seg.edited_text,
            }
            for seg in segments
        ]
        user_msg = (
            f"Target Language: {target_language}\n"
            + (f"Custom Style / Instruction: {custom_prompt.strip()}\n" if custom_prompt and custom_prompt.strip() else "")
            + f"\nSegments JSON:\n{json.dumps(payload)}"
        )
        parsed = await self._client.parse_structured(
            model=self._model,
            instructions=instructions,
            input_items=user_msg,
            response_model=_PolishOutputSchema,
            reasoning_effort="low",
        )
        by_id = {item.id: item.polished_text.strip() for item in parsed.segments if item.polished_text.strip()}
        updated = [
            seg.model_copy(
                update={
                    "edited_text": by_id.get(seg.id, seg.raw_text if use_raw else seg.edited_text),
                    "origin": seg.origin if seg.is_ai_generated else "ai_polished",
                }
            )
            for seg in segments
        ]
        return updated, parsed.summary


class StubTranscriptPolisher(TranscriptPolisher):
    """Deterministic offline transcript cleaner for tests and no-API development."""

    _REPLACEMENTS: tuple[tuple[str, str], ...] = (
        (r"\b(?:uh+|um+|er+|ah+)\b[\s,]*", ""),
        (r"\bgonna\b", "going to"),
        (r"\bwanna\b", "want to"),
        (r"\bteh\b", "the"),
        (r"\blogin into\b", "log into"),
        (r"\bsignup for\b", "sign up for"),
        (r"\bclick save button\b", "click the Save button"),
        (r"\bcreate new record\b", "create a new record"),
    )

    async def polish(
        self,
        segments: Sequence[TranscriptSegment],
        *,
        custom_prompt: str | None = None,
        target_language: str = "en",
        use_raw: bool = False,
    ) -> tuple[list[TranscriptSegment], str]:
        del target_language
        updated: list[TranscriptSegment] = []
        for seg in segments:
            text = (seg.raw_text if use_raw else seg.edited_text).strip()
            for pat, repl in self._REPLACEMENTS:
                text = re.sub(pat, repl, text, flags=re.IGNORECASE)
            text = re.sub(r"\s+", " ", text).strip(" ,")
            if text:
                text = text[0].upper() + text[1:]
                if text[-1] not in ".!?":
                    text += "."
            updated.append(
                seg.model_copy(
                    update={
                        "edited_text": text,
                        "origin": seg.origin if seg.is_ai_generated else "ai_polished",
                    }
                )
            )
        summary = "Removed speech fillers, fixed spelling/grammar, and formatted professional punctuation."
        if custom_prompt and custom_prompt.strip():
            summary += f" (Applied note: {custom_prompt.strip()})"
        return updated, summary


class VideoEditExecutor:
    """Async background orchestrator for Edit Video jobs backed by SQLAlchemy and ArtifactStorage."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        storage: ArtifactStorage,
        transcriber_factory: Callable[[VideoEditOptions], Transcriber] | None = None,
        polisher_factory: Callable[[VideoEditOptions], TranscriptPolisher] | None = None,
        tts_engine_factory: Callable[[VideoEditOptions], TTSEngine] | None = None,
        dynamic_env: bool = False,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._storage = storage
        self._transcriber_factory = transcriber_factory
        self._polisher_factory = polisher_factory
        self._tts_engine_factory = tts_engine_factory
        self._dynamic_env = dynamic_env
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._emit_locks: dict[str, asyncio.Lock] = {}
        self._subscribers: dict[str, set[asyncio.Queue[VideoEditActivityEntry | None]]] = {}
        self._tts_call_timestamps: deque[float] = deque()
        self._tts_rpm_lock: asyncio.Lock = asyncio.Lock()
        self._tts_max_rpm: int = 10
        self._tts_rpm_window_sec: float = 61.0

    async def _acquire_tts_rpm_slot(
        self,
        edit_id: str,
        *,
        seg_index: int,
        pos: int,
        total_steps: int,
        progress_pct: int,
        failed_event: asyncio.Event | None = None,
    ) -> None:
        """Throttle live (uncached) Gemini TTS calls to max 10 requests per minute."""
        async with self._tts_rpm_lock:
            while True:
                if failed_event is not None and failed_event.is_set():
                    return
                now = time.monotonic()
                cutoff = now - self._tts_rpm_window_sec
                while self._tts_call_timestamps and self._tts_call_timestamps[0] <= cutoff:
                    self._tts_call_timestamps.popleft()
                if len(self._tts_call_timestamps) < self._tts_max_rpm:
                    self._tts_call_timestamps.append(now)
                    return
                wait_sec = max(0.05, (self._tts_call_timestamps[0] + self._tts_rpm_window_sec) - now)
                await self._emit_activity(
                    edit_id,
                    operation=f"Pacing TTS ({self._tts_max_rpm} calls/min) — waiting {wait_sec:.0f}s",
                    detail=(
                        f"Reached {self._tts_max_rpm} live Gemini TTS calls/min before Segment {seg_index} "
                        f"({pos}/{total_steps}); waiting automatically to avoid rate limits."
                    ),
                    status="in_progress",
                    progress_pct=progress_pct,
                )
                await asyncio.sleep(wait_sec)

    def subscribe(self, edit_id: str) -> asyncio.Queue[VideoEditActivityEntry | None]:
        queue: asyncio.Queue[VideoEditActivityEntry | None] = asyncio.Queue(maxsize=128)
        self._subscribers.setdefault(edit_id, set()).add(queue)
        return queue

    def unsubscribe(self, edit_id: str, queue: asyncio.Queue[VideoEditActivityEntry | None]) -> None:
        bucket = self._subscribers.get(edit_id)
        if bucket:
            bucket.discard(queue)
            if not bucket:
                self._subscribers.pop(edit_id, None)

    def _notify_subscribers(self, edit_id: str, item: VideoEditActivityEntry | None) -> None:
        for queue in list(self._subscribers.get(edit_id, ())):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(item)

    def _local_tracks(self) -> list[BackgroundMusicTrack]:
        self._refresh_settings()
        return list(scan_local_audio_directory(self._settings.local_music_dir))

    def get_music_catalog(self) -> list[BackgroundMusicTrackSchema]:
        tracks = self._local_tracks()
        return [
            BackgroundMusicTrackSchema(
                id=t.id,
                name=t.name,
                genre=t.genre,
                mood=t.mood,
                duration_sec=t.duration_sec,
                bpm=t.bpm,
                license_name=t.license_name,
                commercial_use_allowed=t.commercial_use_allowed,
                attribution_required=t.attribution_required,
                attribution_text=t.attribution_text,
                description=t.description,
                preview_url=f"/video-edits/music/{t.id}/preview",
                source_kind=t.source_kind,
                license_status=t.license_status,
                license_notes=t.license_notes,
                artist=t.artist,
                file_name=t.file_path.name if t.file_path else None,
            )
            for t in tracks
        ]

    async def get_or_render_music_wav(self, track_id: str) -> Path:
        self._refresh_settings()
        track = get_music_track(track_id, music_dir=self._settings.local_music_dir)
        if track is None:
            raise VideoEditNotFoundError(f"Music track {track_id!r} not found.")
        if track.file_path is not None and track.file_path.exists():
            return Path(track.file_path)
        cache_dir = Path(self._settings.artifact_dir) / "_music_cache"
        wav_path = cache_dir / f"{track.id}.wav"
        if not wav_path.exists():
            await asyncio.to_thread(
                render_music_track_wav,
                track.id,
                wav_path,
                music_dir=self._settings.local_music_dir,
            )
        return wav_path

    def _refresh_settings(self) -> None:
        if self._dynamic_env:
            self._settings = get_settings()

    def _build_transcriber(self, options: VideoEditOptions) -> Transcriber:
        if self._transcriber_factory is not None:
            return self._transcriber_factory(options)
        use_stub = options.use_stub or self._settings.use_stub_clients
        api_key = self._settings.resolved_openai_key()
        if use_stub or not api_key:
            if not use_stub and not api_key:
                logger.warning("OPENAI_API_KEY not configured; using StubTranscriber.")
            return StubTranscriber()
        return OpenAIAudioTranscriber(api_key=api_key, model=self._settings.audio_transcribe_model)

    def _build_polisher(self, options: VideoEditOptions) -> TranscriptPolisher:
        if self._polisher_factory is not None:
            return self._polisher_factory(options)
        use_stub = options.use_stub or self._settings.use_stub_clients
        api_key = self._settings.resolved_openai_key()
        if use_stub or not api_key:
            return StubTranscriptPolisher()
        model = self._settings.audio_polish_model or self._settings.planner_model
        return OpenAITranscriptPolisher(
            client=OpenAIResponsesClient(api_key=api_key),
            model=model,
        )

    def _build_tts(self, options: VideoEditOptions) -> TTSEngine:
        if self._tts_engine_factory is not None:
            return self._tts_engine_factory(options)
        run_opts = RunOptions(
            use_stub=options.use_stub,
            narrate=True,
            tts_model=options.tts_model,
            tts_voice=options.tts_voice,
            tts_style=options.tts_style,
        )
        return create_tts_engine(self._settings, run_opts)

    def _is_task_active(self, edit_id: str) -> bool:
        task = self._tasks.get(edit_id)
        return task is not None and not task.done()

    def _track_task(self, coro: Any, *, name: str, edit_id: str) -> None:
        task = asyncio.create_task(coro, name=name)
        self._tasks[edit_id] = task

        def _cleanup(done_task: asyncio.Task[None]) -> None:
            if self._tasks.get(edit_id) is done_task:
                self._tasks.pop(edit_id, None)

        task.add_done_callback(_cleanup)

    async def _cancel_active_task(self, edit_id: str) -> None:
        task = self._tasks.pop(edit_id, None)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _ensure_not_running(self, edit_id: str, detail: VideoEditDetail) -> VideoEditDetail:
        if detail.status in {"transcribing", "polishing", "rendering"}:
            if self._is_task_active(edit_id):
                raise VideoEditValidationError(
                    f"Job is currently {detail.status!r}. Click Retry to cancel and resume from cached checkpoint."
                )
            fallback_status: VideoEditStatus = "ready" if detail.segments else "failed"
            await self._set_status(edit_id, fallback_status, error=None)
            return await self.get_edit(edit_id)
        return detail

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    async def recover_stale_jobs(self) -> int:
        """Mark interrupted in-flight jobs left by a prior server shutdown/crash as failed."""
        stale_statuses = ("transcribing", "polishing", "rendering")
        updated = 0
        now = datetime.now(UTC)
        async with self._session_factory() as session:
            stmt = select(VideoEditRecord).where(VideoEditRecord.status.in_(stale_statuses))
            rows = (await session.execute(stmt)).scalars().all()
            for record in rows:
                record.status = "failed"
                record.error = "Interrupted before completion (previous TTS/server task stopped or timed out). Click Replace Audio & Export Video to retry."
                record.current_operation = "Interrupted"
                record.updated_at = now
                updated += 1
            if updated:
                await session.commit()
        return updated

    async def create_edit(
        self,
        *,
        video_bytes: bytes,
        filename: str,
        options: VideoEditOptions,
        auto_polish: bool = True,
        script_text: str | None = None,
    ) -> VideoEditDetail:
        self._refresh_settings()
        if not video_bytes:
            raise VideoEditValidationError("Uploaded video file is empty.")
        max_bytes = self._settings.max_video_upload_mb * 1024 * 1024
        if len(video_bytes) > max_bytes:
            raise VideoEditValidationError(
                f"Video file exceeds the maximum upload limit of {self._settings.max_video_upload_mb} MB. "
                f"Please upload a video smaller than {self._settings.max_video_upload_mb} MB."
            )

        clean_name = Path(filename or "video.mp4").name
        ext = Path(clean_name).suffix.lower() or ".mp4"
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            allowed_str = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise VideoEditValidationError(f"Unsupported video format {ext!r}. Allowed: {allowed_str}")

        edit_id = f"vedit-{uuid.uuid4().hex[:12]}"
        source_rel = f"source{ext}"
        source_path = self._storage.save_video_edit_bytes(edit_id, source_rel, video_bytes)

        probe = await asyncio.to_thread(probe_media_info, source_path)
        if not probe.vcodec and probe.duration_ms == 0 and not options.use_stub:
            raise VideoEditValidationError("Uploaded file could not be decoded as a valid video stream.")
        media = MediaMetadata(
            duration_ms=probe.duration_ms,
            width=probe.width,
            height=probe.height,
            vcodec=probe.vcodec,
            acodec=probe.acodec,
            has_audio=probe.has_audio,
        )

        effective_opts = options.model_copy(
            update={
                "tts_model": options.tts_model or self._settings.gemini_tts_model,
                "tts_voice": options.tts_voice or self._settings.gemini_tts_voice,
                "tts_style": options.tts_style or self._settings.gemini_tts_style,
            }
        )
        now = datetime.now(UTC)

        if script_text and script_text.strip():
            parsed_items = parse_timestamped_script(script_text)
            script_segments = [
                TranscriptSegment(
                    id=f"seg-{idx}",
                    index=idx,
                    start_ms=item.start_ms,
                    end_ms=item.end_ms,
                    raw_text=item.text.strip(),
                    edited_text=item.text.strip(),
                    origin="manual",
                    source_segment_ids=[f"seg-{idx}"],
                )
                for idx, item in enumerate(parsed_items, start=1)
            ]
            loaded_entry = VideoEditActivityEntry(
                id=f"act-{uuid.uuid4().hex[:8]}",
                operation="Loaded timestamped script (skipped transcription)",
                detail=f"{len(script_segments)} segment(s) loaded directly from script (0 STT tokens spent)",
                status="completed",
                progress_pct=100,
                timestamp=now,
            )
            async with self._session_factory() as session:
                record = VideoEditRecord(
                    id=edit_id,
                    status="ready",
                    source_filename=clean_name,
                    media_json=media.model_dump(mode="json"),
                    options_json=effective_opts.model_dump(mode="json"),
                    original_segments_json=[s.model_dump(mode="json") for s in script_segments],
                    segments_json=[s.model_dump(mode="json") for s in script_segments],
                    timeline_issues_json=[],
                    activity_log_json=[loaded_entry.model_dump(mode="json")],
                    progress_pct=100,
                    current_operation=loaded_entry.operation,
                    created_at=now,
                    updated_at=now,
                )
                session.add(record)
                await session.commit()
            return await self.get_edit(edit_id)

        async with self._session_factory() as session:
            record = VideoEditRecord(
                id=edit_id,
                status="transcribing",
                source_filename=clean_name,
                media_json=media.model_dump(mode="json"),
                options_json=effective_opts.model_dump(mode="json"),
                original_segments_json=[],
                segments_json=[],
                progress_pct=5,
                current_operation="Uploaded source video",
                created_at=now,
                updated_at=now,
            )
            session.add(record)
            await session.commit()

        self._track_task(
            self._run_transcribe_pipeline(edit_id, source_path, media, effective_opts, auto_polish=auto_polish),
            name=f"vedit-stt-{edit_id}",
            edit_id=edit_id,
        )
        return await self.get_edit(edit_id)

    async def list_edits(self) -> list[VideoEditDetail]:
        async with self._session_factory() as session:
            stmt = select(VideoEditRecord).order_by(VideoEditRecord.created_at.desc()).limit(50)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._record_to_detail(r) for r in rows]

    async def get_edit(self, edit_id: str) -> VideoEditDetail:
        async with self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is None:
                raise VideoEditNotFoundError(f"Video edit job {edit_id!r} not found.")
            return self._record_to_detail(record)

    async def update_segments(self, edit_id: str, req: VideoEditSegmentsUpdateRequest) -> VideoEditDetail:
        for seg in req.segments:
            if seg.end_ms < seg.start_ms:
                raise VideoEditValidationError(
                    f"Segment {seg.index} has end_ms ({seg.end_ms}) earlier than start_ms ({seg.start_ms})."
                )
        if (
            req.options is not None
            and req.options.background_music_id
        ):
            track_obj = get_music_track(
                req.options.background_music_id,
                music_dir=self._settings.local_music_dir,
            )
            if track_obj is None:
                raise VideoEditValidationError(f"Unknown music track {req.options.background_music_id!r}.")
            if req.options.commercial_use and not track_obj.commercial_use_allowed:
                raise VideoEditValidationError(
                    f"Track '{track_obj.name}' cannot be used commercially ({track_obj.license_notes})."
                )
        async with self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is None:
                raise VideoEditNotFoundError(f"Video edit job {edit_id!r} not found.")
            ordered = sorted(req.segments, key=lambda s: (s.start_ms, s.index))
            normalized = [
                seg.model_copy(update={"index": idx, "id": seg.id or f"seg-{idx}"})
                for idx, seg in enumerate(ordered, start=1)
            ]
            media = MediaMetadata.model_validate(record.media_json or {})
            record.segments_json = [s.model_dump(mode="json") for s in normalized]
            if req.options is not None:
                record.options_json = req.options.model_dump(mode="json")
            report = await self._analyze_job_audio(edit_id)
            issues = detect_audio_timeline_issues(normalized, report, duration_ms=media.duration_ms)
            record.timeline_issues_json = [i.model_dump(mode="json") for i in issues]
            record.updated_at = datetime.now(UTC)
            await session.commit()
        await self._refresh_comparison(edit_id)
        return await self.get_edit(edit_id)

    async def polish_segments(self, edit_id: str, req: VideoEditPolishRequest) -> VideoEditDetail:
        self._refresh_settings()
        detail = await self.get_edit(edit_id)
        detail = await self._ensure_not_running(edit_id, detail)
        base_segments = detail.original_segments if (req.use_raw and detail.original_segments) else detail.segments
        if not base_segments:
            raise VideoEditValidationError("No transcript segments available to polish yet.")

        await self._set_status(edit_id, "polishing", error=None)
        await self._emit_activity(
            edit_id,
            operation="Comparing original and AI transcripts",
            detail="Preparing segments for grammar, spelling, and sentence flow refinement",
            status="in_progress",
            progress_pct=35,
        )
        try:
            next_opts = detail.options.model_copy(
                update={
                    "polish_prompt": req.polish_prompt if req.polish_prompt is not None else detail.options.polish_prompt,
                    "target_language": req.target_language or detail.options.target_language,
                }
            )
            source_for_polish = (
                merge_broken_sentences(base_segments) if req.use_raw else list(base_segments)
            )
            polisher = self._build_polisher(next_opts)
            polished, summary = await polisher.polish(
                source_for_polish,
                custom_prompt=next_opts.polish_prompt,
                target_language=next_opts.target_language,
                use_raw=req.use_raw,
            )
            report = await self._analyze_job_audio(edit_id)
            issues = detect_audio_timeline_issues(polished, report, duration_ms=detail.media.duration_ms)
            async with self._session_factory() as session:
                record = await session.get(VideoEditRecord, edit_id)
                if record is not None:
                    record.options_json = next_opts.model_dump(mode="json")
                    record.segments_json = [s.model_dump(mode="json") for s in polished]
                    record.timeline_issues_json = [i.model_dump(mode="json") for i in issues]
                    record.polish_summary = summary
                    record.status = "ready"
                    record.error = None
                    record.updated_at = datetime.now(UTC)
                    await session.commit()
            await self._emit_activity(
                edit_id,
                operation="AI transcript polish complete",
                detail=summary,
                status="completed",
                progress_pct=100,
            )
            await self._refresh_comparison(edit_id)
        except Exception as exc:
            await self._emit_activity(
                edit_id,
                operation="AI transcript polish failed",
                status="failed",
                progress_pct=100,
                error=str(exc),
            )
            await self._set_status(edit_id, "failed", error=str(exc))
            raise
        return await self.get_edit(edit_id)

    async def propose_ai_edit(self, edit_id: str, req: VideoEditAiPromptRequest) -> VideoEditDetail:
        self._refresh_settings()
        detail = await self.get_edit(edit_id)
        detail = await self._ensure_not_running(edit_id, detail)

        await self._emit_activity(
            edit_id,
            operation="Analyzing prompt against transcript & timeline",
            detail=req.prompt[:120],
            status="in_progress",
            progress_pct=50,
        )
        use_stub = detail.options.use_stub or self._settings.use_stub_clients
        api_key = self._settings.resolved_openai_key()
        client = None if (use_stub or not api_key) else OpenAIResponsesClient(api_key=api_key)
        model = self._settings.audio_polish_model or self._settings.planner_model

        try:
            local_tracks = self._local_tracks()
            proposal = await generate_ai_edit_proposal(
                req=req,
                ai_segments=detail.segments,
                original_segments=detail.original_segments or detail.segments,
                timeline_issues=detail.timeline_issues,
                current_options=detail.options,
                duration_ms=detail.media.duration_ms,
                openai_client=client,
                model=model,
                available_tracks=local_tracks,
            )
            if proposal.is_ai_generated_content:
                proposal = await self._render_proposal_audio_previews(
                    edit_id, proposal, detail.options
                )
            async with self._session_factory() as session:
                record = await session.get(VideoEditRecord, edit_id)
                if record is not None:
                    existing_props = list(record.proposals_json or [])
                    existing_props.append(proposal.model_dump(mode="json"))
                    record.proposals_json = existing_props[-15:]
                    record.updated_at = datetime.now(UTC)
                    await session.commit()
            await self._emit_activity(
                edit_id,
                operation="Prepared AI edit preview for review",
                detail=proposal.summary,
                status="completed",
                progress_pct=100,
            )
            return await self.get_edit(edit_id)
        except Exception as exc:
            await self._emit_activity(
                edit_id,
                operation="AI edit proposal failed",
                status="failed",
                progress_pct=100,
                error=str(exc),
            )
            raise VideoEditValidationError(str(exc)) from exc

    async def resolve_proposal(
        self,
        edit_id: str,
        proposal_id: str,
        req: VideoEditProposalResolveRequest,
    ) -> VideoEditDetail:
        detail = await self.get_edit(edit_id)
        target_prop = next((p for p in detail.proposals if p.id == proposal_id), None)
        if target_prop is None:
            raise VideoEditNotFoundError(f"Proposal {proposal_id!r} not found.")
        if target_prop.status != "pending":
            return detail

        report = await self._analyze_job_audio(edit_id)
        async with self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is None:
                raise VideoEditNotFoundError(f"Video edit job {edit_id!r} not found.")
            updated_props: list[dict[str, Any]] = []
            for item in detail.proposals:
                if item.id == proposal_id:
                    updated_props.append(
                        item.model_copy(update={"status": "approved" if req.decision == "approve" else "rejected"}).model_dump(mode="json")
                    )
                else:
                    updated_props.append(item.model_dump(mode="json"))
            record.proposals_json = updated_props

            if req.decision == "approve":
                next_segs = req.edited_segments if req.edited_segments else target_prop.proposed_segments
                if next_segs:
                    ordered = sorted(next_segs, key=lambda s: (s.start_ms, s.index))
                    reindexed = [s.model_copy(update={"index": idx}) for idx, s in enumerate(ordered, start=1)]
                    record.segments_json = [s.model_dump(mode="json") for s in reindexed]
                    issues = detect_audio_timeline_issues(reindexed, report, duration_ms=detail.media.duration_ms)
                    record.timeline_issues_json = [i.model_dump(mode="json") for i in issues]
                if target_prop.proposed_options is not None:
                    record.options_json = target_prop.proposed_options.model_dump(mode="json")
                record.polish_summary = target_prop.summary
            record.updated_at = datetime.now(UTC)
            await session.commit()

        await self._emit_activity(
            edit_id,
            operation="Applied approved AI proposal" if req.decision == "approve" else "Rejected AI proposal",
            detail=target_prop.summary,
            status="completed",
            progress_pct=100,
        )
        await self._refresh_comparison(edit_id)
        return await self.get_edit(edit_id)

    async def select_background_audio(
        self, edit_id: str, req: VideoEditSelectAudioRequest
    ) -> VideoEditDetail:
        self._refresh_settings()
        detail = await self.get_edit(edit_id)
        await self._emit_activity(
            edit_id,
            operation="Scanning local NCM audio directory & selecting best track",
            detail=f"Directory: {self._settings.local_music_dir} (commercial_use={req.commercial_use})",
            status="in_progress",
            progress_pct=45,
        )
        tracks = self._local_tracks()
        use_stub = detail.options.use_stub or self._settings.use_stub_clients
        api_key = self._settings.resolved_openai_key()
        client = None if (use_stub or not api_key) else OpenAIResponsesClient(api_key=api_key)
        model = self._settings.audio_polish_model or self._settings.planner_model

        selection = await select_best_local_audio_track(
            tracks=tracks,
            ai_segments=detail.segments,
            original_segments=detail.original_segments or detail.segments,
            duration_ms=detail.media.duration_ms,
            commercial_use=req.commercial_use,
            preference_note=req.preference_note,
            openai_client=client,
            model=model,
        )

        async with self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is None:
                raise VideoEditNotFoundError(f"Video edit job {edit_id!r} not found.")
            record.ai_audio_selection_json = selection.model_dump(mode="json")
            next_opts = detail.options.model_copy(
                update={
                    "commercial_use": req.commercial_use,
                    "background_music_id": selection.selected_track_id,
                    "background_music_volume": selection.recommended_volume,
                    "auto_selected_music": selection.selected_track_id is not None,
                }
            )
            record.options_json = next_opts.model_dump(mode="json")
            record.updated_at = datetime.now(UTC)
            await session.commit()

        await self._emit_activity(
            edit_id,
            operation="AI background audio selection complete",
            detail=selection.reason,
            status="completed",
            progress_pct=100,
        )
        await self._refresh_comparison(edit_id)
        return await self.get_edit(edit_id)

    async def fill_gaps_with_ai(
        self, edit_id: str, req: VideoEditFillGapsRequest
    ) -> VideoEditDetail:
        self._refresh_settings()
        detail = await self.get_edit(edit_id)
        detail = await self._ensure_not_running(edit_id, detail)

        await self._emit_activity(
            edit_id,
            operation="Analyzing silence & missing narration gaps",
            detail="Distinguishing intentional pauses from true missing-narration intervals",
            status="in_progress",
            progress_pct=40,
        )
        use_stub = detail.options.use_stub or self._settings.use_stub_clients
        api_key = self._settings.resolved_openai_key()
        client = None if (use_stub or not api_key) else OpenAIResponsesClient(api_key=api_key)
        model = self._settings.audio_polish_model or self._settings.planner_model

        try:
            proposal = await generate_gap_fill_proposal(
                req=req,
                ai_segments=detail.segments,
                original_segments=detail.original_segments or detail.segments,
                timeline_issues=detail.timeline_issues,
                duration_ms=detail.media.duration_ms,
                style_hint=detail.options.tts_style or detail.options.polish_prompt,
                openai_client=client,
                model=model,
            )
            await self._emit_activity(
                edit_id,
                operation="Synthesizing preview audio for gap narration",
                detail=f"Rendering {len(proposal.operations)} audio preview clip(s) for user review",
                status="in_progress",
                progress_pct=78,
            )
            proposal = await self._render_proposal_audio_previews(edit_id, proposal, detail.options)

            async with self._session_factory() as session:
                record = await session.get(VideoEditRecord, edit_id)
                if record is not None:
                    props: list[dict[str, Any]] = []
                    for existing in detail.proposals:
                        if req.regenerate_proposal_id and existing.id == req.regenerate_proposal_id and existing.status == "pending":
                            props.append(existing.model_copy(update={"status": "rejected"}).model_dump(mode="json"))
                        else:
                            props.append(existing.model_dump(mode="json"))
                    props.append(proposal.model_dump(mode="json"))
                    record.proposals_json = props[-15:]
                    record.updated_at = datetime.now(UTC)
                    await session.commit()

            await self._emit_activity(
                edit_id,
                operation="Gap-fill narration & audio preview ready for review",
                detail=proposal.summary,
                status="completed",
                progress_pct=100,
            )
            return await self.get_edit(edit_id)
        except Exception as exc:
            await self._emit_activity(
                edit_id,
                operation="Fill gaps analysis failed",
                status="failed",
                progress_pct=100,
                error=str(exc),
            )
            raise VideoEditValidationError(str(exc)) from exc

    async def resolve_anomaly(
        self, edit_id: str, anomaly_id: str, req: VideoEditAnomalyResolveRequest
    ) -> VideoEditDetail:
        detail = await self.get_edit(edit_id)
        if detail.comparison is None:
            detail = await self._refresh_comparison(edit_id)
        assert detail.comparison is not None
        target = next((a for a in detail.comparison.anomalies if a.id == anomaly_id), None)
        if target is None:
            raise VideoEditNotFoundError(f"Anomaly {anomaly_id!r} not found.")

        if req.decision == "approve":
            if not target.auto_fixable:
                raise VideoEditValidationError(
                    f"Anomaly '{target.title}' requires manual transcript/audio adjustment."
                )
            corrected = apply_anomaly_correction(
                target,
                detail.segments,
                detail.original_segments or detail.segments,
            )
            report = await self._analyze_job_audio(edit_id)
            issues = detect_audio_timeline_issues(corrected, report, duration_ms=detail.media.duration_ms)
            async with self._session_factory() as session:
                record = await session.get(VideoEditRecord, edit_id)
                if record is not None:
                    record.segments_json = [s.model_dump(mode="json") for s in corrected]
                    record.timeline_issues_json = [i.model_dump(mode="json") for i in issues]
                    record.updated_at = datetime.now(UTC)
                    await session.commit()
        else:
            if target.severity == "critical":
                raise VideoEditValidationError(
                    "Critical synchronization or content anomalies must be fixed rather than dismissed."
                )
            async with self._session_factory() as session:
                record = await session.get(VideoEditRecord, edit_id)
                if record is not None:
                    next_anoms = [
                        a.model_copy(update={"status": "dismissed"}) if a.id == anomaly_id else a
                        for a in detail.comparison.anomalies
                    ]
                    updated_cmp = detail.comparison.model_copy(update={"anomalies": next_anoms})
                    record.comparison_json = updated_cmp.model_dump(mode="json")
                    await session.commit()

        await self._emit_activity(
            edit_id,
            operation="Resolved comparison anomaly & re-validated",
            detail=f"{target.title} ({req.decision})",
            status="completed",
            progress_pct=100,
        )
        return await self._refresh_comparison(edit_id)

    async def rerun_comparison_validation(self, edit_id: str) -> VideoEditDetail:
        updated = await self._refresh_comparison(edit_id)
        await self._emit_activity(
            edit_id,
            operation="Completed Original vs Edited validation",
            detail=updated.comparison.summary if updated.comparison else "",
            status="completed",
            progress_pct=100,
        )
        return await self.get_edit(edit_id)

    async def _render_proposal_audio_previews(
        self,
        edit_id: str,
        proposal: VideoEditProposal,
        options: VideoEditOptions,
    ) -> VideoEditProposal:
        edit_dir = self._storage.video_edit_dir(edit_id)
        preview_dir = edit_dir / "previews"
        tts_engine = self._build_tts(options)
        tracker = AudioTimelineTracker(tts_engine)

        updated_segs: list[TranscriptSegment] = []
        preview_by_seg_id: dict[str, str] = {}
        for idx, seg in enumerate(proposal.proposed_segments, start=1):
            if seg.is_ai_generated and seg.edited_text.strip():
                wav_name = f"{proposal.id}_{seg.id}.wav"
                clean = sanitize_narration_text(seg.edited_text)
                if clean:
                    clip = await asyncio.wait_for(
                        asyncio.to_thread(
                            tts_engine.synthesize,
                            step_id=idx,
                            text=clean,
                            output_dir=preview_dir,
                            style=options.tts_style,
                            voice=options.tts_voice or "Kore",
                        ),
                        timeout=120.0,
                    )
                    target_wav = preview_dir / wav_name
                    if clip.file_path.resolve() != target_wav.resolve():
                        target_wav.parent.mkdir(parents=True, exist_ok=True)
                        target_wav.write_bytes(clip.file_path.read_bytes())
                    url = f"/video-edits/{edit_id}/artifacts/previews/{wav_name}"
                    preview_by_seg_id[seg.id] = url
                    updated_segs.append(seg.model_copy(update={"preview_audio_url": url}))
                    continue
            updated_segs.append(seg)
        del tracker

        updated_ops = [
            op.model_copy(
                update={
                    "preview_audio_url": next(
                        (preview_by_seg_id[tid] for tid in op.target_segment_ids if tid in preview_by_seg_id),
                        op.preview_audio_url,
                    )
                }
            )
            for op in proposal.operations
        ]
        return proposal.model_copy(update={"proposed_segments": updated_segs, "operations": updated_ops})

    async def _refresh_comparison(self, edit_id: str) -> VideoEditDetail:
        detail = await self.get_edit(edit_id)
        orig_report = await self._analyze_job_audio(edit_id)

        edited_video_art = next((a for a in detail.artifacts if a.kind == "edited_video"), None)
        edited_mp3_art = next((a for a in detail.artifacts if a.kind == "audio_mp3"), None)
        edited_media = None
        edited_report: AudioAnalysisReport | None = None
        if edited_video_art is not None:
            vpath = self._storage.resolve_video_edit_path(edit_id, edited_video_art.path)
            p = await asyncio.to_thread(probe_media_info, vpath)
            edited_media = MediaMetadata(
                duration_ms=p.duration_ms,
                width=p.width,
                height=p.height,
                vcodec=p.vcodec,
                acodec=p.acodec,
                has_audio=p.has_audio,
            )
            if p.has_audio and edited_mp3_art is not None:
                check_wav = self._storage.video_edit_dir(edit_id) / "_edited_check.wav"
                try:
                    await asyncio.to_thread(extract_audio_for_stt, vpath, check_wav)
                    edited_report = await asyncio.to_thread(analyze_wav_activity, check_wav)
                except Exception:
                    edited_report = None

        track_name: str | None = None
        if detail.options.background_music_id:
            tr = get_music_track(
                detail.options.background_music_id,
                music_dir=self._settings.local_music_dir,
            )
            track_name = tr.name if tr else detail.options.background_music_id

        cmp_report = build_comparison_and_anomalies(
            original_segments=detail.original_segments or detail.segments,
            edited_segments=detail.segments,
            original_media=detail.media,
            options=detail.options,
            edited_media=edited_media,
            original_audio_report=orig_report,
            edited_audio_report=edited_report,
            audio_track_name=track_name,
            existing_report=detail.comparison,
        )
        async with self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is not None:
                record.comparison_json = cmp_report.model_dump(mode="json")
                await session.commit()
        return await self.get_edit(edit_id)

    async def start_render(self, edit_id: str, req: VideoEditRenderRequest | None = None) -> VideoEditDetail:
        self._refresh_settings()
        detail = await self.get_edit(edit_id)
        detail = await self._ensure_not_running(edit_id, detail)
        if not detail.segments or not any(s.edited_text.strip() for s in detail.segments):
            raise VideoEditValidationError("At least one non-empty transcript segment is required to render audio.")

        next_opts = req.options if (req is not None and req.options is not None) else detail.options
        if next_opts.background_music_id:
            track_obj = get_music_track(
                next_opts.background_music_id,
                music_dir=self._settings.local_music_dir,
            )
            if track_obj is None:
                raise VideoEditValidationError(f"Unknown music track {next_opts.background_music_id!r}.")
            if next_opts.commercial_use and not track_obj.commercial_use_allowed:
                raise VideoEditValidationError(
                    f"Cannot render for commercial use: track '{track_obj.name}' lacks verified commercial rights."
                )
        async with self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is not None:
                record.options_json = next_opts.model_dump(mode="json")
                record.status = "rendering"
                record.error = None
                record.updated_at = datetime.now(UTC)
                await session.commit()

        self._track_task(
            self._run_render_pipeline(edit_id),
            name=f"vedit-render-{edit_id}",
            edit_id=edit_id,
        )
        return await self.get_edit(edit_id)

    async def create_audio_from_timestamps(
        self,
        req: CreateAudioFromTimestampsRequest,
    ) -> VideoEditDetail:
        """Create synchronized narration audio (MP3/WAV/SRT/JSON) directly from text + timestamps."""
        self._refresh_settings()
        raw_items = list(req.segments)
        if not raw_items and req.script_text:
            raw_items = parse_timestamped_script(req.script_text)
        if not raw_items:
            raise VideoEditValidationError("Provide at least one timestamped segment or script.")

        sorted_items = sorted(raw_items, key=lambda s: s.start_ms)
        segments: list[TranscriptSegment] = []
        for idx, item in enumerate(sorted_items, start=1):
            clean = item.text.strip()
            if not clean:
                raise VideoEditValidationError(f"Segment {idx} text cannot be empty.")
            if item.end_ms <= item.start_ms:
                raise VideoEditValidationError(
                    f"Segment {idx} end time ({item.end_ms} ms) must be greater than start time ({item.start_ms} ms)."
                )
            segments.append(
                TranscriptSegment(
                    id=f"seg-{idx}",
                    index=idx,
                    start_ms=item.start_ms,
                    end_ms=item.end_ms,
                    raw_text=clean,
                    edited_text=clean,
                    origin="manual",
                    source_segment_ids=[f"seg-{idx}"],
                )
            )

        options = req.options
        if options.background_music_id:
            track_obj = get_music_track(
                options.background_music_id,
                music_dir=self._settings.local_music_dir,
            )
            if track_obj is None:
                raise VideoEditValidationError(f"Unknown music track {options.background_music_id!r}.")
            if options.commercial_use and not track_obj.commercial_use_allowed:
                raise VideoEditValidationError(
                    f"Cannot render for commercial use: track '{track_obj.name}' lacks verified commercial rights."
                )

        total_duration_ms = max(seg.end_ms for seg in segments)
        safe_title = re.sub(r"[^A-Za-z0-9_.-]+", "_", (req.title or "timestamped_audio").strip()).strip("_.")
        source_label = f"{safe_title or 'timestamped_audio'}.audio"

        edit_id = f"aud-{uuid.uuid4().hex[:12]}"
        self._storage.video_edit_dir(edit_id)
        media = MediaMetadata(
            duration_ms=total_duration_ms,
            width=None,
            height=None,
            vcodec="audio_only",
            acodec="aac",
            has_audio=True,
            size_bytes=0,
        )
        now = datetime.now(UTC)
        init_entry = VideoEditActivityEntry(
            id=f"act-{uuid.uuid4().hex[:8]}",
            operation="Queued timestamped audio synthesis",
            detail=f"{len(segments)} timestamped segment(s), duration {(total_duration_ms / 1000):.1f}s",
            status="in_progress",
            progress_pct=5,
            timestamp=now,
        )
        record = VideoEditRecord(
            id=edit_id,
            status="rendering",
            source_filename=source_label,
            media_json=media.model_dump(mode="json"),
            options_json=options.model_dump(mode="json"),
            original_segments_json=[s.model_dump(mode="json") for s in segments],
            segments_json=[s.model_dump(mode="json") for s in segments],
            timeline_issues_json=[],
            activity_log_json=[init_entry.model_dump(mode="json")],
            progress_pct=5,
            current_operation=init_entry.operation,
            created_at=now,
            updated_at=now,
        )
        async with self._session_factory() as session:
            session.add(record)
            await session.commit()

        self._track_task(
            self._run_render_pipeline(edit_id),
            name=f"vedit-render-{edit_id}",
            edit_id=edit_id,
        )
        return await self.get_edit(edit_id)

    async def retry_edit(self, edit_id: str, req: VideoEditRenderRequest | None = None) -> VideoEditDetail:
        """Resume an interrupted/failed job from saved transcript & cached TTS clips without wasting tokens."""
        self._refresh_settings()
        detail = await self.get_edit(edit_id)
        await self._cancel_active_task(edit_id)

        if detail.segments and any(s.edited_text.strip() for s in detail.segments):
            next_opts = req.options if (req is not None and req.options is not None) else detail.options
            if next_opts.background_music_id:
                track_obj = get_music_track(
                    next_opts.background_music_id,
                    music_dir=self._settings.local_music_dir,
                )
                if track_obj is None:
                    raise VideoEditValidationError(f"Unknown music track {next_opts.background_music_id!r}.")
                if next_opts.commercial_use and not track_obj.commercial_use_allowed:
                    raise VideoEditValidationError(
                        f"Cannot render for commercial use: track '{track_obj.name}' lacks verified commercial rights."
                    )
            async with self._session_factory() as session:
                record = await session.get(VideoEditRecord, edit_id)
                if record is not None:
                    record.options_json = next_opts.model_dump(mode="json")
                    record.status = "rendering"
                    record.error = None
                    record.current_operation = "Resuming from saved transcript & TTS cache"
                    record.updated_at = datetime.now(UTC)
                    await session.commit()
            await self._emit_activity(
                edit_id,
                operation="Retrying render from saved checkpoint",
                detail="Reusing saved transcript & cached audio clips (0 STT/LLM tokens spent)",
                status="in_progress",
                progress_pct=10,
            )
            self._track_task(
                self._run_render_pipeline(edit_id),
                name=f"vedit-render-{edit_id}",
                edit_id=edit_id,
            )
            return await self.get_edit(edit_id)

        ext = Path(detail.source_filename).suffix.lower() or ".mp4"
        source_path = self._storage.resolve_video_edit_path(edit_id, f"source{ext}")
        async with self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is not None:
                record.status = "transcribing"
                record.error = None
                record.current_operation = "Retrying transcription pipeline"
                record.updated_at = datetime.now(UTC)
                await session.commit()
        self._track_task(
            self._run_transcribe_pipeline(
                edit_id,
                source_path,
                detail.media,
                detail.options,
                auto_polish=True,
            ),
            name=f"vedit-stt-{edit_id}",
            edit_id=edit_id,
        )
        return await self.get_edit(edit_id)

    async def _analyze_job_audio(self, edit_id: str) -> AudioAnalysisReport | None:
        stt_wav = self._storage.video_edit_dir(edit_id) / "extracted_audio.wav"
        if not stt_wav.exists():
            return None
        return await asyncio.to_thread(analyze_wav_activity, stt_wav)

    async def _emit_activity(
        self,
        edit_id: str,
        *,
        operation: str,
        detail: str = "",
        segment_id: str | None = None,
        status: str = "completed",
        progress_pct: int = 0,
        error: str | None = None,
    ) -> None:
        entry = VideoEditActivityEntry(
            id=f"act-{uuid.uuid4().hex[:8]}",
            operation=operation,
            detail=detail,
            segment_id=segment_id,
            status=cast(Any, status),
            progress_pct=max(0, min(100, int(progress_pct))),
            error=error,
            timestamp=datetime.now(UTC),
        )
        lock = self._emit_locks.setdefault(edit_id, asyncio.Lock())
        async with lock, self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is not None:
                logs = list(record.activity_log_json or [])
                logs.append(entry.model_dump(mode="json"))
                record.activity_log_json = logs[-80:]
                record.progress_pct = entry.progress_pct
                record.current_operation = operation
                record.updated_at = datetime.now(UTC)
                await session.commit()
        self._notify_subscribers(edit_id, entry)

    async def _run_transcribe_pipeline(
        self,
        edit_id: str,
        source_path: Path,
        media: MediaMetadata,
        options: VideoEditOptions,
        *,
        auto_polish: bool,
    ) -> None:
        edit_dir = self._storage.video_edit_dir(edit_id)
        stt_wav = edit_dir / "extracted_audio.wav"
        try:
            await self._emit_activity(
                edit_id,
                operation="Processing source audio",
                detail="Probing streams and extracting 16kHz PCM audio",
                status="in_progress",
                progress_pct=15,
            )
            transcriber = self._build_transcriber(options)
            audio_report: AudioAnalysisReport | None = None
            if media.has_audio:
                if not (stt_wav.exists() and stt_wav.stat().st_size > 44):
                    await asyncio.to_thread(extract_audio_for_stt, source_path, stt_wav)
                audio_input = stt_wav
                await self._emit_activity(
                    edit_id,
                    operation="Detecting speech & silent sections",
                    detail="Analyzing frame RMS waveform energy against ambient noise floor",
                    status="in_progress",
                    progress_pct=30,
                )
                audio_report = await asyncio.to_thread(analyze_wav_activity, stt_wav)
            elif isinstance(transcriber, StubTranscriber) or options.use_stub:
                audio_input = source_path
            else:
                raise VideoEditValidationError("Uploaded video has no audio track to transcribe.")

            await self._emit_activity(
                edit_id,
                operation="Transcribing speech with timestamps",
                detail=f"Extracting speech segments in language '{options.target_language}'",
                status="in_progress",
                progress_pct=48,
            )
            raw_segments = await transcriber.transcribe(
                audio_input,
                language=options.target_language,
                duration_ms=media.duration_ms,
            )

            await self._emit_activity(
                edit_id,
                operation="Aligning sentence timestamps",
                detail=f"Synchronizing {len(raw_segments)} original segments with audio energy bounds",
                status="in_progress",
                progress_pct=65,
            )
            original_segments = align_segments_with_audio(
                raw_segments, audio_report, duration_ms=media.duration_ms
            )

            await self._emit_activity(
                edit_id,
                operation="Improving sentence continuity & detecting gaps",
                detail="Merging mid-sentence splits and checking for long pauses or missing transcript",
                status="in_progress",
                progress_pct=76,
            )
            ai_segments = merge_broken_sentences(original_segments)
            issues = detect_audio_timeline_issues(
                ai_segments, audio_report, duration_ms=media.duration_ms
            )

            summary: str | None = None
            if auto_polish and ai_segments:
                await self._set_status(edit_id, "polishing", error=None)
                await self._emit_activity(
                    edit_id,
                    operation="Generating AI-polished transcript",
                    detail="Refining grammar, punctuation, and clarity while preserving original transcript",
                    status="in_progress",
                    progress_pct=88,
                )
                polisher = self._build_polisher(options)
                ai_segments, summary = await polisher.polish(
                    ai_segments,
                    custom_prompt=options.polish_prompt,
                    target_language=options.target_language,
                )

            cmp_report = build_comparison_and_anomalies(
                original_segments=original_segments,
                edited_segments=ai_segments,
                original_media=media,
                options=options,
                original_audio_report=audio_report,
            )
            done_entry = VideoEditActivityEntry(
                id=f"act-{uuid.uuid4().hex[:8]}",
                operation="Completed synchronization",
                detail=(
                    f"Ready: {len(original_segments)} original, {len(ai_segments)} AI segments, "
                    f"{len(issues)} timeline note(s)"
                ),
                status="completed",
                progress_pct=100,
                timestamp=datetime.now(UTC),
            )
            async with self._session_factory() as session:
                record = await session.get(VideoEditRecord, edit_id)
                if record is not None:
                    logs = list(record.activity_log_json or [])
                    logs.append(done_entry.model_dump(mode="json"))
                    record.original_segments_json = [s.model_dump(mode="json") for s in original_segments]
                    record.segments_json = [s.model_dump(mode="json") for s in ai_segments]
                    record.timeline_issues_json = [i.model_dump(mode="json") for i in issues]
                    record.comparison_json = cmp_report.model_dump(mode="json")
                    record.activity_log_json = logs[-80:]
                    record.progress_pct = 100
                    record.current_operation = done_entry.operation
                    record.polish_summary = summary
                    record.status = "ready"
                    record.error = None
                    record.updated_at = datetime.now(UTC)
                    await session.commit()

            self._notify_subscribers(edit_id, done_entry)
            self._notify_subscribers(edit_id, None)
        except asyncio.CancelledError:
            raise
        except (FFmpegMuxError, Exception) as exc:
            logger.exception("Transcription pipeline failed for %s", edit_id)
            await self._emit_activity(
                edit_id,
                operation="Transcription & sync failed",
                status="failed",
                progress_pct=100,
                error=str(exc),
            )
            await self._set_status(edit_id, "failed", error=str(exc))
            self._notify_subscribers(edit_id, None)

    async def _run_render_pipeline(self, edit_id: str) -> None:
        try:
            detail = await self.get_edit(edit_id)
            edit_dir = self._storage.video_edit_dir(edit_id)
            is_audio_only = detail.media.vcodec == "audio_only"
            ext = Path(detail.source_filename).suffix.lower() or ".mp4"
            source_path = (
                None
                if is_audio_only
                else self._storage.resolve_video_edit_path(edit_id, f"source{ext}")
            )

            options = detail.options
            await self._emit_activity(
                edit_id,
                operation="Preparing narration timeline",
                detail=f"Voice '{options.tts_voice}', tighten_pauses={options.tighten_pauses}",
                status="in_progress",
                progress_pct=12,
            )

            render_segments = (
                tighten_unnecessary_pauses(detail.segments, duration_ms=detail.media.duration_ms)
                if options.tighten_pauses
                else list(detail.segments)
            )

            tts_engine = self._build_tts(options)
            clips_dir = edit_dir / "_tts_clips"
            steps_payload: list[dict[str, Any]] = []
            segment_by_step: dict[int, TranscriptSegment] = {}
            for idx, seg in enumerate(render_segments, start=1):
                clean = sanitize_narration_text(seg.edited_text)
                if not clean:
                    continue
                steps_payload.append(
                    {
                        "step_id": idx,
                        "title": f"Segment {idx}",
                        "text": clean,
                        "voice": options.tts_voice,
                        "style": options.tts_style,
                    }
                )
                segment_by_step[idx] = seg

            if not steps_payload:
                raise VideoEditValidationError("No non-empty segments to synthesize.")

            tracker = AudioTimelineTracker(tts_engine)
            clips: dict[int, Any] = {}
            total_steps = len(steps_payload)
            has_cache_fn = getattr(tts_engine, "has_cached_clip", None)
            cached_estimate = (
                sum(
                    1
                    for sp in steps_payload
                    if callable(has_cache_fn)
                    and has_cache_fn(
                        text=str(sp["text"]),
                        style=str(sp.get("style") or options.tts_style or ""),
                        voice=str(sp.get("voice") or options.tts_voice or "Kore"),
                    )
                )
                if callable(has_cache_fn)
                else 0
            )
            uncached_estimate = max(0, total_steps - cached_estimate)
            await self._emit_activity(
                edit_id,
                operation="Checked TTS disk cache",
                detail=f"{cached_estimate} cached clip(s) (0 tokens) · {uncached_estimate} live clip(s) queued (2 parallel workers)",
                status="completed",
                progress_pct=15,
            )

            sem = asyncio.Semaphore(2)
            completed_cnt = 0
            count_lock = asyncio.Lock()
            failed_event = asyncio.Event()
            cooldown_until = 0.0
            cooldown_lock = asyncio.Lock()
            loop = asyncio.get_running_loop()
            is_live_tts = not (
                options.use_stub
                or self._settings.use_stub_clients
                or "Stub" in type(tts_engine).__name__
                or "OpenAI" in type(tts_engine).__name__
            )

            async def _synth_one(pos: int, sp: dict[str, Any]) -> None:
                nonlocal completed_cnt, cooldown_until
                seg_obj = segment_by_step[int(sp["step_id"])]
                rl_attempts = 0
                is_cached_before = bool(
                    callable(has_cache_fn)
                    and has_cache_fn(
                        text=str(sp["text"]),
                        style=str(sp.get("style") or options.tts_style or ""),
                        voice=str(sp.get("voice") or options.tts_voice or "Kore"),
                    )
                )
                async with sem:
                    while True:
                        if failed_event.is_set():
                            return
                        now = loop.time()
                        if cooldown_until > now:
                            await asyncio.sleep(cooldown_until - now)
                        if failed_event.is_set():
                            return
                        if is_live_tts and (not is_cached_before or rl_attempts > 0):
                            await self._acquire_tts_rpm_slot(
                                edit_id,
                                seg_index=seg_obj.index,
                                pos=pos,
                                total_steps=total_steps,
                                progress_pct=15 + int((completed_cnt / max(1, total_steps)) * 45),
                                failed_event=failed_event,
                            )
                            if failed_event.is_set():
                                return
                        try:
                            one_clip = await asyncio.wait_for(
                                asyncio.to_thread(
                                    tracker.prepare_step_audio,
                                    [sp],
                                    clips_dir,
                                    default_style=options.tts_style,
                                    default_voice=options.tts_voice or "Kore",
                                ),
                                timeout=45.0,
                            )
                            break
                        except TimeoutError as exc:
                            failed_event.set()
                            raise FFmpegMuxError(
                                f"Gemini TTS timed out after 45s on Segment {seg_obj.index} ({pos}/{total_steps}). "
                                "Completed segments remain cached — click Retry to continue."
                            ) from exc
                        except Exception as exc:
                            clean_msg, is_rate_limit = _format_tts_error(exc)
                            retry_secs, is_daily = _extract_rate_limit_retry_seconds(exc)
                            if (
                                is_rate_limit
                                and not is_daily
                                and retry_secs is not None
                                and retry_secs <= 180.0
                                and rl_attempts < 8
                            ):
                                rl_attempts += 1
                                pad = 1.0 if retry_secs >= 2.0 else 0.0
                                wait_sec = max(0.05, min(180.0, retry_secs + pad))
                                should_emit = False
                                async with cooldown_lock:
                                    target = loop.time() + wait_sec
                                    if target > cooldown_until:
                                        cooldown_until = target
                                        should_emit = True
                                    cur_done_snapshot = completed_cnt
                                if should_emit:
                                    await self._emit_activity(
                                        edit_id,
                                        operation=f"Rate limit pause ({wait_sec:.0f}s) — auto-retrying",
                                        detail=(
                                            f"Segment {seg_obj.index} ({pos}/{total_steps}): {clean_msg}. "
                                            "Waiting for cooldown then continuing automatically."
                                        ),
                                        segment_id=seg_obj.id,
                                        status="in_progress",
                                        progress_pct=15 + int((cur_done_snapshot / max(1, total_steps)) * 45),
                                    )
                                remaining = cooldown_until - loop.time()
                                if remaining > 0:
                                    await asyncio.sleep(remaining)
                                continue

                            failed_event.set()
                            if is_rate_limit:
                                raise FFmpegMuxError(
                                    f"Gemini TTS rate limit reached on Segment {seg_obj.index} ({pos}/{total_steps}): "
                                    f"{clean_msg}. Completed segments remain cached — click Retry after cooldown."
                                ) from exc
                            raise FFmpegMuxError(
                                f"TTS error on Segment {seg_obj.index} ({pos}/{total_steps}): {clean_msg}. "
                                "Completed segments remain cached — click Retry to continue."
                            ) from exc

                if failed_event.is_set():
                    return
                clips.update(one_clip)
                clip_obj = one_clip.get(int(sp["step_id"]))
                is_cached = bool(clip_obj is not None and clip_obj.cached)
                async with count_lock:
                    completed_cnt += 1
                    cur_done = completed_cnt
                pct = 15 + int((cur_done / max(1, total_steps)) * 45)
                if not failed_event.is_set() and (not is_cached or cur_done == total_steps or cur_done % 5 == 0):
                    await self._emit_activity(
                        edit_id,
                        operation=(
                            f"Reused cached audio up to {cur_done}/{total_steps}"
                            if is_cached
                            else f"Synthesized Segment {seg_obj.index} ({cur_done}/{total_steps})"
                        ),
                        detail=(
                            "0 TTS tokens spent (disk cache hit)"
                            if is_cached
                            else seg_obj.edited_text[:90]
                        ),
                        segment_id=seg_obj.id,
                        status="completed",
                        progress_pct=pct,
                    )

            synth_tasks = [
                asyncio.create_task(_synth_one(pos, sp))
                for pos, sp in enumerate(steps_payload, start=1)
            ]
            try:
                await asyncio.gather(*synth_tasks)
            except BaseException:
                failed_event.set()
                for t in synth_tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*synth_tasks, return_exceptions=True)
                raise

            await self._emit_activity(
                edit_id,
                operation="Trimming clip silence & aligning tempo",
                detail="Synchronizing voice onset with video timeline",
                status="in_progress",
                progress_pct=68,
            )
            timed_clips: list[tuple[int, int, Path]] = []
            for step_id, clip in sorted(clips.items()):
                seg = segment_by_step[step_id]
                timed_clips.append((seg.start_ms, seg.end_ms, clip.file_path))

            events, tempos = await asyncio.to_thread(
                fit_segment_tempos,
                timed_clips,
                video_duration_ms=detail.media.duration_ms,
                max_atempo=1.25 if options.preserve_timing else 1.0,
                trim_silence=True,
            )

            for idx, (step_id, clip) in enumerate(sorted(clips.items())):
                seg = segment_by_step[step_id]
                ev_start_ms, ev_path = events[idx]
                eff_dur = int(clip.duration_ms / max(1.0, tempos[idx]))
                tracker.audio_events.append((ev_start_ms, ev_path))
                tracker.timeline_events.append(
                    AudioTimelineEvent(
                        step_id=step_id,
                        title=f"Segment {seg.index}",
                        text=clip.text,
                        start_ms=ev_start_ms,
                        duration_ms=eff_dur,
                        end_ms=ev_start_ms + eff_dur,
                        file_path=ev_path,
                        cached=clip.cached,
                    )
                )

            bgm_wav: Path | None = None
            if options.background_music_id:
                await self._emit_activity(
                    edit_id,
                    operation="Preparing copyright-safe background music",
                    detail=f"Track: {options.background_music_id} (volume {int(options.background_music_volume * 100)}%)",
                    status="in_progress",
                    progress_pct=78,
                )
                bgm_wav = await self.get_or_render_music_wav(options.background_music_id)

            stem = Path(detail.source_filename).stem or ("audio" if is_audio_only else "video")
            safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("_.") or "audio"
            out_ext = ext if ext in {".mp4", ".webm", ".mov", ".mkv"} else ".mp4"
            edited_video_path = edit_dir / f"edited_{safe_stem}{out_ext}"
            mp3_path = edit_dir / (
                f"{safe_stem}.mp3" if is_audio_only else f"edited_{safe_stem}_audio.mp3"
            )
            wav_path = edit_dir / f"{safe_stem}.wav"
            transcript_json_path = edit_dir / "transcript.json"
            srt_path = edit_dir / "subtitles.srt"

            await self._emit_activity(
                edit_id,
                operation=(
                    "Mixing synchronized audio & subtitles"
                    if is_audio_only
                    else "Updating video timeline & mixing audio"
                ),
                detail=(
                    "Exporting SRT captions, MP3, and WAV audio"
                    if is_audio_only
                    else "Exporting SRT captions, MP3 audio, and remuxing lossless video (-c:v copy)"
                ),
                status="in_progress",
                progress_pct=90,
            )
            await asyncio.to_thread(tracker.export_timestamps_json, transcript_json_path)
            await asyncio.to_thread(tracker.export_srt, srt_path)
            await asyncio.to_thread(
                export_timeline_audio,
                events,
                mp3_path,
                tempo_factors=tempos,
                background_music_path=bgm_wav,
                background_music_volume=options.background_music_volume,
                total_duration_ms=detail.media.duration_ms,
            )
            if is_audio_only:
                await asyncio.to_thread(
                    export_timeline_audio,
                    events,
                    wav_path,
                    tempo_factors=tempos,
                    background_music_path=bgm_wav,
                    background_music_volume=options.background_music_volume,
                    total_duration_ms=detail.media.duration_ms,
                )
            elif source_path is not None:
                effective_audio_mode = "replace" if not detail.media.has_audio else options.audio_mode
                await asyncio.to_thread(
                    replace_video_audio_copy,
                    source_path,
                    events,
                    edited_video_path,
                    tempo_factors=tempos,
                    audio_mode=effective_audio_mode,
                    background_music_path=bgm_wav,
                    background_music_volume=options.background_music_volume,
                )
                await self._refresh_comparison(edit_id)

            await self._emit_activity(
                edit_id,
                operation=(
                    "Completed synchronized audio export"
                    if is_audio_only
                    else "Completed video audio export"
                ),
                detail=(
                    "Synchronized MP3, WAV, SRT, and timestamps JSON ready"
                    if is_audio_only
                    else "Video frames preserved cleanly with synchronized audio and subtitles"
                ),
                status="completed",
                progress_pct=100,
            )
            await self._set_status(edit_id, "completed", error=None)
            self._notify_subscribers(edit_id, None)
        except asyncio.CancelledError:
            raise
        except (FFmpegMuxError, Exception) as exc:
            logger.exception("Video edit render failed for %s", edit_id)
            await self._emit_activity(
                edit_id,
                operation="Video render failed",
                status="failed",
                progress_pct=100,
                error=str(exc),
            )
            await self._set_status(edit_id, "failed", error=str(exc))
            self._notify_subscribers(edit_id, None)

    async def _set_status(self, edit_id: str, status: VideoEditStatus, *, error: str | None) -> None:
        async with self._session_factory() as session:
            record = await session.get(VideoEditRecord, edit_id)
            if record is not None:
                record.status = status
                record.error = error
                record.updated_at = datetime.now(UTC)
                await session.commit()

    def _record_to_detail(self, record: VideoEditRecord) -> VideoEditDetail:
        media = MediaMetadata.model_validate(record.media_json or {})
        options = VideoEditOptions.model_validate(record.options_json or {})
        segments = [TranscriptSegment.model_validate(item) for item in (record.segments_json or [])]
        original_segments = [
            TranscriptSegment.model_validate(item)
            for item in (getattr(record, "original_segments_json", None) or [])
        ] or [seg.model_copy(update={"edited_text": seg.raw_text, "origin": "original_asr"}) for seg in segments]
        timeline_issues = [
            AudioTimelineIssue.model_validate(item)
            for item in (getattr(record, "timeline_issues_json", None) or [])
        ]
        activity_log = [
            VideoEditActivityEntry.model_validate(item)
            for item in (getattr(record, "activity_log_json", None) or [])
        ]
        proposals = [
            VideoEditProposal.model_validate(item)
            for item in (getattr(record, "proposals_json", None) or [])
        ]
        ai_audio_sel_raw = getattr(record, "ai_audio_selection_json", None)
        ai_audio_selection = (
            AiAudioSelectionResult.model_validate(ai_audio_sel_raw)
            if ai_audio_sel_raw
            else None
        )
        cmp_raw = getattr(record, "comparison_json", None)
        comparison = VideoEditComparisonReport.model_validate(cmp_raw) if cmp_raw else None
        artifacts = self._storage.list_video_edit_artifacts(record.id)
        return VideoEditDetail(
            id=record.id,
            status=cast(VideoEditStatus, record.status),
            source_filename=record.source_filename,
            media=media,
            options=options,
            original_segments=original_segments,
            segments=segments,
            timeline_issues=timeline_issues,
            activity_log=activity_log,
            progress_pct=int(getattr(record, "progress_pct", 0) or 0),
            current_operation=getattr(record, "current_operation", None),
            proposals=proposals,
            ai_audio_selection=ai_audio_selection,
            comparison=comparison,
            artifacts=artifacts,
            polish_summary=record.polish_summary,
            error=record.error,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )
