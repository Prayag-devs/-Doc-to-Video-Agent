"""Gemini 3.8 TTS narration, timeline synchronization, and FFmpeg muxing package."""

from .audio_muxer import (
    FFmpegMuxError,
    concat_videos,
    export_timeline_audio,
    mux_audio_with_video,
    probe_video_duration_ms,
)
from .audio_sync import AudioTimelineEvent, AudioTimelineTracker
from .tts_engine import AudioClip, GeminiTTSEngine, StubTTSEngine, TTSEngine, VoiceInfo

__all__ = [
    "AudioClip",
    "AudioTimelineEvent",
    "AudioTimelineTracker",
    "FFmpegMuxError",
    "GeminiTTSEngine",
    "StubTTSEngine",
    "TTSEngine",
    "VoiceInfo",
    "concat_videos",
    "export_timeline_audio",
    "mux_audio_with_video",
    "probe_video_duration_ms",
]
