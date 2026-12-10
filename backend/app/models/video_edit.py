"""Pydantic domain schemas for Edit Video Mode (transcription, sync, gaps, AI prompts, music, and mux)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

VideoEditStatus = Literal[
    "uploaded",
    "transcribing",
    "polishing",
    "ready",
    "rendering",
    "completed",
    "failed",
]

AudioReplaceMode = Literal["replace", "mix_duck"]

VideoEditArtifactKind = Literal[
    "source_video",
    "edited_video",
    "extracted_audio",
    "audio_mp3",
    "transcript_json",
    "subtitles_srt",
]

SegmentOrigin = Literal[
    "original_asr",
    "ai_polished",
    "merged_sentence",
    "ai_generated",
    "manual",
]

TimelineIssueKind = Literal[
    "long_pause",
    "silent_section",
    "speech_without_transcript",
    "transcript_without_audio",
    "large_gap",
]


class WordTiming(BaseModel):
    """Word-level speech timestamp when provided by transcription."""

    word: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)


class TranscriptSegment(BaseModel):
    """Single timestamped speech segment extracted from an uploaded video."""

    id: str
    index: int = Field(ge=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    raw_text: str
    edited_text: str
    speaker: str | None = None
    words: list[WordTiming] = Field(default_factory=list)
    origin: SegmentOrigin = "original_asr"
    is_ai_generated: bool = False
    source_segment_ids: list[str] = Field(default_factory=list)
    provenance_note: str | None = None
    preview_audio_url: str | None = None


class AudioTimelineIssue(BaseModel):
    """Detected pause, silence, un-transcribed speech, or audio-transcript mismatch."""

    id: str
    kind: TimelineIssueKind
    severity: Literal["warning", "high"] = "warning"
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    title: str
    description: str
    related_segment_ids: list[str] = Field(default_factory=list)
    suggested_action: str | None = None
    resolved: bool = False


class VideoEditActivityEntry(BaseModel):
    """Real-time logged backend operation step for progress visibility."""

    id: str
    operation: str
    detail: str = ""
    segment_id: str | None = None
    status: Literal["pending", "in_progress", "completed", "failed"] = "completed"
    progress_pct: int = Field(default=0, ge=0, le=100)
    error: str | None = None
    timestamp: datetime


class MediaMetadata(BaseModel):
    """Probed media stream summary for an uploaded video file."""

    duration_ms: int = Field(default=0, ge=0)
    width: int | None = None
    height: int | None = None
    vcodec: str | None = None
    acodec: str | None = None
    has_audio: bool = False


class VideoEditOptions(BaseModel):
    """Configuration options controlling AI transcript polish, Gemini TTS, and background music."""

    polish_prompt: str | None = None
    target_language: str = "en"
    tts_model: str | None = None
    tts_voice: str = "Kore"
    tts_style: str | None = None
    preserve_timing: bool = True
    audio_mode: AudioReplaceMode = "replace"
    use_stub: bool = False
    background_music_id: str | None = None
    background_music_volume: float = Field(default=0.14, ge=0.0, le=0.6)
    tighten_pauses: bool = False
    commercial_use: bool = False
    auto_selected_music: bool = False


class VideoEditArtifact(BaseModel):
    """Downloadable artifact emitted during a Video Edit job."""

    name: str
    kind: VideoEditArtifactKind
    path: str
    url: str
    size_bytes: int = Field(default=0, ge=0)


class VideoEditProposalOperation(BaseModel):
    """Single previewable change proposed by the AI editor."""

    op_id: str
    action: Literal[
        "update_segment",
        "merge_segments",
        "insert_segment",
        "adjust_timing",
        "trim_pauses",
        "set_music",
    ]
    target_segment_ids: list[str] = Field(default_factory=list)
    start_ms: int | None = None
    end_ms: int | None = None
    before_text: str | None = None
    after_text: str | None = None
    music_track_id: str | None = None
    preview_audio_url: str | None = None
    rationale: str = ""
    is_ai_generated: bool = False


class VideoEditProposal(BaseModel):
    """Pending or resolved AI edit proposal requiring explicit user approval before applying."""

    id: str
    prompt: str
    summary: str
    status: Literal["pending", "approved", "rejected"] = "pending"
    is_ai_generated_content: bool = False
    operations: list[VideoEditProposalOperation] = Field(default_factory=list)
    proposed_segments: list[TranscriptSegment] = Field(default_factory=list)
    proposed_options: VideoEditOptions | None = None
    created_at: datetime


class BackgroundMusicTrackSchema(BaseModel):
    """Background music track metadata exposed to the UI with license verification state."""

    id: str
    name: str
    genre: str
    mood: str
    duration_sec: int
    bpm: int
    license_name: str
    commercial_use_allowed: bool
    attribution_required: bool
    attribution_text: str
    description: str
    preview_url: str
    source_kind: Literal["local_dir", "generative_cc0"] = "local_dir"
    license_status: Literal["verified_commercial", "non_commercial", "unverified"] = "unverified"
    license_notes: str = ""
    artist: str | None = None
    file_name: str | None = None


class AiAudioSelectionResult(BaseModel):
    """Structured LLM track recommendation & license assessment."""

    selected_track_id: str | None = None
    selected_track_name: str | None = None
    reason: str
    recommended_volume: float = Field(default=0.14, ge=0.02, le=0.4)
    loop_required: bool = False
    trim_required: bool = False
    fade_applied: bool = True
    license_status: Literal["verified_commercial", "non_commercial", "unverified"] = "unverified"
    commercial_use_permitted: bool = False
    license_warning: str | None = None
    selected_at: datetime


AnomalySeverity = Literal["critical", "warning", "validated"]

AnomalyKind = Literal[
    "duration_mismatch",
    "audio_video_desync",
    "missing_sentence",
    "duplicated_sentence",
    "sentence_order_change",
    "unintended_silence",
    "audio_overlap",
    "abrupt_transition",
    "incorrect_ai_narration",
    "validated_section",
]


class ComparisonAnomaly(BaseModel):
    """Single detected synchronization or content difference between original and edited media."""

    id: str
    kind: AnomalyKind
    severity: AnomalySeverity
    title: str
    description: str
    timestamp_ms: int = Field(default=0, ge=0)
    end_ms: int = Field(default=0, ge=0)
    original_content: str = ""
    edited_content: str = ""
    suggested_correction: str | None = None
    related_segment_ids: list[str] = Field(default_factory=list)
    auto_fixable: bool = False
    status: Literal["open", "approved", "dismissed"] = "open"


class VideoEditComparisonReport(BaseModel):
    """Full Original vs Edited comparison & visual anomaly report."""

    overall_status: Literal["validated", "warnings", "critical"] = "validated"
    summary: str = ""
    original_duration_ms: int = Field(default=0, ge=0)
    edited_duration_ms: int = Field(default=0, ge=0)
    original_segment_count: int = Field(default=0, ge=0)
    edited_segment_count: int = Field(default=0, ge=0)
    original_word_count: int = Field(default=0, ge=0)
    edited_word_count: int = Field(default=0, ge=0)
    ai_added_segments: int = Field(default=0, ge=0)
    audio_track_name: str | None = None
    critical_count: int = Field(default=0, ge=0)
    warning_count: int = Field(default=0, ge=0)
    validated_count: int = Field(default=0, ge=0)
    anomalies: list[ComparisonAnomaly] = Field(default_factory=list)
    checked_at: datetime


class VideoEditDetail(BaseModel):
    """Full persisted view returned to API callers for a Video Edit job."""

    id: str
    status: VideoEditStatus
    source_filename: str
    media: MediaMetadata = Field(default_factory=MediaMetadata)
    options: VideoEditOptions = Field(default_factory=VideoEditOptions)
    original_segments: list[TranscriptSegment] = Field(default_factory=list)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    timeline_issues: list[AudioTimelineIssue] = Field(default_factory=list)
    activity_log: list[VideoEditActivityEntry] = Field(default_factory=list)
    progress_pct: int = Field(default=0, ge=0, le=100)
    current_operation: str | None = None
    proposals: list[VideoEditProposal] = Field(default_factory=list)
    ai_audio_selection: AiAudioSelectionResult | None = None
    comparison: VideoEditComparisonReport | None = None
    artifacts: list[VideoEditArtifact] = Field(default_factory=list)
    polish_summary: str | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class VideoEditSegmentsUpdateRequest(BaseModel):
    """User-edited transcript segments and/or updated TTS audio/music options."""

    segments: list[TranscriptSegment] = Field(min_length=1)
    options: VideoEditOptions | None = None


class VideoEditPolishRequest(BaseModel):
    """Trigger AI grammar, spelling, continuity, and professional polish on existing segments."""

    polish_prompt: str | None = None
    target_language: str = "en"
    use_raw: bool = False


class VideoEditRenderRequest(BaseModel):
    """Optional updated voice/style/music options before rendering the replacement audio onto the video."""

    options: VideoEditOptions | None = None


class VideoEditAiPromptRequest(BaseModel):
    """Natural-language AI edit request scoped to the video transcript/timeline/music."""

    prompt: str = Field(min_length=1)
    playhead_ms: int | None = Field(default=None, ge=0)
    selected_segment_ids: list[str] = Field(default_factory=list)
    selected_issue_id: str | None = None
    mode: Literal["general", "fill_gap", "continuity"] = "general"


class VideoEditProposalResolveRequest(BaseModel):
    """Approve (with optional inline adjustments) or reject a pending AI proposal."""

    decision: Literal["approve", "reject"]
    edited_segments: list[TranscriptSegment] | None = None


class VideoEditSelectAudioRequest(BaseModel):
    """Ask the LLM to choose and fit a suitable background track from local directory."""

    commercial_use: bool = False
    preference_note: str | None = None


class VideoEditFillGapsRequest(BaseModel):
    """Analyze true missing-narration gaps and generate editable preview segments + audio."""

    issue_ids: list[str] = Field(default_factory=list)
    max_gaps: int = Field(default=3, ge=1, le=8)
    custom_instruction: str | None = None
    regenerate_proposal_id: str | None = None


class VideoEditAnomalyResolveRequest(BaseModel):
    """Approve applying a suggested correction for an anomaly, or dismiss a non-blocking warning."""

    decision: Literal["approve", "dismiss"]


class TimestampedAudioSegmentInput(BaseModel):
    """Single user-supplied timestamped narration segment for audio creation."""

    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str = Field(min_length=1)


class CreateAudioFromTimestampsRequest(BaseModel):
    """Create a synchronized narration MP3/WAV track + SRT directly from timestamped text."""

    title: str = "timestamped_audio"
    segments: list[TimestampedAudioSegmentInput] = Field(default_factory=list)
    script_text: str | None = None
    options: VideoEditOptions = Field(default_factory=VideoEditOptions)
