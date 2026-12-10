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
    extract_audio_for_stt,
    fit_segment_tempos,
    mux_audio_with_video,
    probe_media_info,
    replace_video_audio_copy,
    split_audio_chunks,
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


    class _TimeoutInteractions(_FakeInteractions):
        def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            if len(self.calls) <= self.fail_first_n:
                raise TimeoutError("CloseWait read timed out")
            b64 = base64.b64encode(self.wav_bytes).decode("ascii")
            return SimpleNamespace(status="completed", output_audio=SimpleNamespace(data=b64))

    timeout_client = SimpleNamespace(interactions=_TimeoutInteractions(wav_bytes, fail_first_n=1), voices=_FakeVoices())
    timeout_engine = GeminiTTSEngine(
        api_key="test-key",
        cache_dir=tmp_path / "cache2",
        base_backoff_seconds=0.05,
        request_timeout_seconds=12.0,
        client=timeout_client,
    )
    assert timeout_engine._request_timeout_ms == 12_000
    tclip = timeout_engine.synthesize(step_id=3, text="Retry timeout check", output_dir=tmp_path / "out2")
    assert tclip.duration_ms == 750
    assert len(timeout_client.interactions.calls) == 2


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


def test_extract_audio_and_replace_audio_copy_preserves_video_stream(tmp_path: Path) -> None:
    src_mp4 = tmp_path / "input.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=15:duration=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )

    before_probe = probe_media_info(src_mp4)
    assert before_probe.has_audio is True
    assert before_probe.vcodec == "h264"
    assert before_probe.width == 320
    assert before_probe.height == 240
    assert before_probe.duration_ms >= 1800

    stt_wav = extract_audio_for_stt(src_mp4, tmp_path / "stt.wav")
    assert stt_wav.exists() and stt_wav.stat().st_size > 1000
    chunks = split_audio_chunks(stt_wav, tmp_path / "chunks")
    assert len(chunks) == 1 and chunks[0][0] == 0

    tts_wav_1 = tmp_path / "tts_1.wav"
    tts_wav_2 = tmp_path / "tts_2.wav"
    tts_wav_1.write_bytes(_make_wav_bytes(duration_ms=1150))
    tts_wav_2.write_bytes(_make_wav_bytes(duration_ms=900))
    events, tempos = fit_segment_tempos(
        [(0, 800, tts_wav_1), (1000, 1800, tts_wav_2)],
        video_duration_ms=before_probe.duration_ms,
        max_atempo=1.25,
    )
    assert len(events) == 2 and tempos[0] > 1.0

    edited_mp4 = replace_video_audio_copy(
        src_mp4,
        events,
        tmp_path / "edited.mp4",
        tempo_factors=tempos,
        audio_mode="replace",
    )
    after_probe = probe_media_info(edited_mp4)
    assert after_probe.has_audio is True
    assert after_probe.vcodec == before_probe.vcodec
    assert after_probe.width == before_probe.width
    assert after_probe.height == before_probe.height
    assert abs(after_probe.duration_ms - before_probe.duration_ms) <= 250


def test_waveform_activity_silence_trim_and_music_mixing(tmp_path: Path) -> None:
    import math
    import struct
    from gemini_audio_pipeline import (
        COPYRIGHT_SAFE_MUSIC_CATALOG,
        align_segment_bounds_to_speech,
        analyze_wav_activity,
        render_music_track_wav,
        trim_wav_silence,
    )

    sample_rate = 16_000
    # Build 4s WAV: [0-1s silence] + [1-2s speech-level tone] + [2-3.5s silence] + [3.5-4s speech tone]
    samples: list[int] = []
    for idx in range(sample_rate * 4):
        t = idx / sample_rate
        if (1.0 <= t < 2.0) or (3.5 <= t < 4.0):
            samples.append(int(0.45 * 32767 * math.sin(2.0 * math.pi * 440.0 * t)))
        else:
            samples.append(0)
    wav_path = tmp_path / "speech_mix.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    report = analyze_wav_activity(wav_path, min_silence_ms=800)
    assert len(report.speech_windows) == 2
    assert 900 <= report.speech_windows[0].start_ms <= 1100
    assert 1900 <= report.speech_windows[0].end_ms <= 2100
    assert len(report.silence_windows) >= 2

    aligned_st, aligned_en = align_segment_bounds_to_speech(400, 2300, report)
    assert aligned_st >= 950 and aligned_en <= 2050

    trimmed_path, lead_ms = trim_wav_silence(wav_path, tmp_path / "trimmed.wav")
    assert trimmed_path.exists()
    assert lead_ms >= 900

    assert len(COPYRIGHT_SAFE_MUSIC_CATALOG) >= 4
    assert all(tr.commercial_use_allowed for tr in COPYRIGHT_SAFE_MUSIC_CATALOG)
    bgm_wav = render_music_track_wav(
        COPYRIGHT_SAFE_MUSIC_CATALOG[0].id,
        tmp_path / "bgm.wav",
        duration_sec=3.0,
    )
    assert bgm_wav.exists() and bgm_wav.stat().st_size > 10_000

    src_mp4 = tmp_path / "bg_src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=15:duration=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )
    out_with_bgm = replace_video_audio_copy(
        src_mp4,
        [(0, trimmed_path)],
        tmp_path / "edited_bgm.mp4",
        audio_mode="replace",
        background_music_path=bgm_wav,
        background_music_volume=0.15,
    )
    bgm_probe = probe_media_info(out_with_bgm)
    assert bgm_probe.has_audio is True
    assert bgm_probe.vcodec == "h264"


def test_tts_retry_classifier_fails_fast_on_daily_quota_and_long_cooldowns() -> None:
    from gemini_audio_pipeline.tts_engine import _is_retryable_error

    daily_quota_err = RuntimeError(
        "Rate limit exceeded for model gemini-3.8-flash-tts (limit: 100 requests per day on Tier 1). Please retry in 8m5s."
    )
    transient_err = RuntimeError("503 Service Unavailable - transient upstream hiccup")

    assert _is_retryable_error(daily_quota_err) is False
    assert _is_retryable_error(transient_err) is True


def test_openai_tts_engine_synthesis_instructions_and_cache(tmp_path: Path) -> None:
    from gemini_audio_pipeline import OpenAITTSEngine, is_openai_tts_model

    assert is_openai_tts_model("gpt-4o-mini-tts") is True
    assert is_openai_tts_model("tts-1-hd") is True
    assert is_openai_tts_model("gemini-3.8-flash-tts") is False

    wav_bytes = _make_wav_bytes(duration_ms=650)
    calls: list[dict[str, Any]] = []

    class _FakeSpeech:
        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(content=wav_bytes)

    fake_client = SimpleNamespace(audio=SimpleNamespace(speech=_FakeSpeech()))
    engine = OpenAITTSEngine(
        api_key="test-openai-key",
        model="gpt-4o-mini-tts",
        default_voice="marin",
        default_style="warm executive presentation",
        cache_dir=tmp_path / "oa_cache",
        client=fake_client,
    )

    clip1 = engine.synthesize(
        step_id=1,
        text="Welcome to Optimo360.",
        output_dir=tmp_path / "oa_out",
        voice="Kore",  # Gemini voice name falls back cleanly to OpenAI presentation default 'marin'
    )
    assert clip1.cached is False
    assert clip1.duration_ms == 650
    assert calls[0]["model"] == "gpt-4o-mini-tts"
    assert calls[0]["voice"] == "marin"
    assert calls[0]["response_format"] == "wav"
    assert calls[0]["instructions"] == "warm executive presentation"
    assert engine.has_cached_clip(text="Welcome to Optimo360.", voice="Kore") is True

    # Second call hits disk cache with zero API calls
    clip2 = engine.synthesize(
        step_id=2,
        text="Welcome to Optimo360.",
        output_dir=tmp_path / "oa_out",
        voice="marin",
    )
    assert clip2.cached is True
    assert len(calls) == 1



