"""Tests for gemini_audio_pipeline: GeminiTTSEngine, cache, wave durations, tracker, and FFmpeg muxing."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from gemini_audio_pipeline.audio_muxer import (
    FFmpegMuxError,
    export_timeline_audio,
    mux_audio_with_video,
)
from gemini_audio_pipeline.audio_sync import AudioTimelineTracker
from gemini_audio_pipeline.tts_engine import GeminiTTSEngine, StubTTSEngine


def _make_wav_bytes(duration_ms: int = 500, sample_rate: int = 24_000) -> bytes:
    frames = int(sample_rate * (duration_ms / 1000.0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


class _FakeInteractions:
    def __init__(self, wav_bytes: bytes, *, fail_first_n: int = 0) -> None:
        self.wav_bytes = wav_bytes
        self.fail_first_n = fail_first_n
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_first_n:
            raise RuntimeError("429 rate limit exceeded")
        b64 = base64.b64encode(self.wav_bytes).decode("ascii")
        return SimpleNamespace(
            status="completed",
            output_audio=SimpleNamespace(data=b64),
        )


class _FakeVoices:
    def list(self, **kwargs: Any) -> Any:
        del kwargs
        return SimpleNamespace(
            voices=[
                SimpleNamespace(name="Kore", display_name="Kore", type="prebuilt", language_codes=["en-US"]),
                SimpleNamespace(name="Puck", display_name="Puck", type="prebuilt", language_codes=["en-US"]),
            ]
        )


class _FakeClient:
    def __init__(self, wav_bytes: bytes, *, fail_first_n: int = 0) -> None:
        self.interactions = _FakeInteractions(wav_bytes, fail_first_n=fail_first_n)
        self.voices = _FakeVoices()


def test_gemini_tts_engine_verbatim_payload_caching_retry_and_voices(tmp_path: Path) -> None:
    wav_bytes = _make_wav_bytes(duration_ms=750)
    fake = _FakeClient(wav_bytes, fail_first_n=1)
    engine = GeminiTTSEngine(
        api_key="test-key",
        model="gemini-3.8-flash-tts",
        cache_dir=tmp_path / "cache",
        base_backoff_seconds=0.05,
        client=fake,
    )

    voices = engine.list_available_voices(language_code=["en-US"])
    assert [v.name for v in voices] == ["Kore", "Puck"]

    clip1 = engine.synthesize(
        step_id=1,
        text="Opening login page. <short pause>",
        output_dir=tmp_path / "out",
        style="clear, calm, professional software walkthrough",
        voice="Kore",
    )
    assert clip1.cached is False
    assert clip1.duration_ms == 750
    assert clip1.file_path.exists()
    assert len(fake.interactions.calls) == 2  # 1 transient failure + 1 success

    sent_payload = fake.interactions.calls[-1]
    assert sent_payload["response_format"] == {"type": "audio"}
    assert sent_payload["generation_config"] == {"speech_config": [{"voice": "Kore"}]}
    content_block = sent_payload["input"][0]["content"][0]
    assert content_block["text"] == "Opening login page. <short pause>"
    assert content_block["annotations"][0]["type"] == "speech_metadata"

    # Second call with identical parameters must hit SHA-256 cache with zero extra API calls
    clip2 = engine.synthesize(
        step_id=2,
        text="Opening login page. <short pause>",
        output_dir=tmp_path / "out",
        style="clear, calm, professional software walkthrough",
        voice="Kore",
    )
    assert clip2.cached is True
    assert clip2.duration_ms == 750
    assert len(fake.interactions.calls) == 2


def test_tracker_timestamps_and_ffmpeg_audio_video_muxing(tmp_path: Path) -> None:
    tracker = AudioTimelineTracker(StubTTSEngine())
    steps = [
        {"step_id": 1, "text": "Step one narration clip.", "title": "Step One"},
        {"step_id": 2, "text": "Step two narration clip.", "title": "Step Two"},
    ]
    clips = tracker.prepare_step_audio(steps, tmp_path / "clips")
    assert set(clips.keys()) == {1, 2}

    tracker.start_clock()
    t0 = time.monotonic()
    s1 = tracker.mark_step_start(1, clips[1], title="Step One")
    time.sleep(0.05)
    wait1 = tracker.calculate_post_action_wait_ms(t0, clips[1].duration_ms, buffer_ms=200)
    assert s1 >= 0
    assert wait1 >= 0

    s2 = tracker.mark_step_start(2, clips[2], title="Step Two")
    assert s2 >= s1

    # Export timestamps JSON and SRT
    ts_json = tracker.export_timestamps_json(tmp_path / "timestamps.json")
    srt_file = tracker.export_srt(tmp_path / "captions.srt")
    ts_payload = json.loads(ts_json.read_text(encoding="utf-8"))
    assert ts_payload["total_clips"] == 2
    assert "-->" in srt_file.read_text(encoding="utf-8")

    # Export combined MP3 & WAV
    mp3 = export_timeline_audio(tracker.audio_events, tmp_path / "out.mp3")
    wav = export_timeline_audio(tracker.audio_events[:1], tmp_path / "single.wav")
    assert mp3.exists() and mp3.stat().st_size > 100
    assert wav.exists() and wav.stat().st_size > 1000

    # Generate tiny synthetic raw .webm video via FFmpeg, then mux 0, 1, and 2 audio events
    raw_webm = tmp_path / "raw.webm"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=1.5:r=15",
            "-c:v",
            "libvpx",
            str(raw_webm),
        ],
        check=True,
        capture_output=True,
    )

    out_zero = mux_audio_with_video(raw_webm, [], tmp_path / "zero.mp4")
    out_one = mux_audio_with_video(raw_webm, tracker.audio_events[:1], tmp_path / "one.mp4")
    out_two = mux_audio_with_video(raw_webm, tracker.audio_events, tmp_path / "two.mp4")
    for p in (out_zero, out_one, out_two):
        assert p.exists() and p.stat().st_size > 1000

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(out_two),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    codec_types = {s["codec_type"] for s in json.loads(probe.stdout)["streams"]}
    assert codec_types == {"video", "audio"}

    with pytest.raises(ValueError):
        export_timeline_audio([], tmp_path / "empty.mp3")
    with pytest.raises((FileNotFoundError, FFmpegMuxError)):
        mux_audio_with_video(tmp_path / "missing.webm", [], tmp_path / "nope.mp4")
