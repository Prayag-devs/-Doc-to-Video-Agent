"""Gemini 3.8 TTS narration, timeline synchronization, and FFmpeg muxing package."""

from .audio_muxer import FFmpegMuxError, export_timeline_audio, mux_audio_with_video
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
    "export_timeline_audio",
    "mux_audio_with_video",
]
