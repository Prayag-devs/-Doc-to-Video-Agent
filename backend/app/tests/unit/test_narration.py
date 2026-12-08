"""Unit tests for backend narration scrubbing, script builder, and artifact classification."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import Settings
from app.models.run import RunOptions
from app.models.storyboard import Storyboard, StoryboardStep
from app.services.narration import (
    build_narration_steps,
    list_gemini_voices,
    sanitize_narration_text,
    synthesize_voice_preview,
)
from app.services.secrets import SecretVault
from app.services.storage import LocalArtifactStorage


def test_sanitize_narration_text_removes_secrets_and_placeholders() -> None:
    secret_pw = "UltraSecretPass!88"
    vault = SecretVault({"password": secret_pw})
    raw = "Enter {{secret:password}} or UltraSecretPass!88 into the password field."

    cleaned = sanitize_narration_text(raw, vault=vault)

    assert secret_pw not in cleaned
    assert "{{secret:" not in cleaned
    assert "the configured credential" in cleaned


def test_build_narration_steps_prefers_manual_override_and_plan_narration() -> None:
    secret_pw = "HiddenToken#42"
    vault = SecretVault({"api_key": secret_pw})
    storyboard = Storyboard(
        run_id="run-nar-1",
        target_url="http://127.0.0.1:8000",
        steps=[
            StoryboardStep(
                id="sb-1",
                plan_step_id="step-1",
                order=1,
                action="chapter",
                description="Chapter 1",
                chapter_title="Open Login",
                chapter_description="Navigate to Optimo360 login",
                narration_text="Opening the Optimo360 portal.",
            ),
            StoryboardStep(
                id="sb-2",
                plan_step_id="step-1",
                order=2,
                action="click",
                description="Click Login",
            ),
            StoryboardStep(
                id="sb-3",
                plan_step_id="step-2",
                order=3,
                action="chapter",
                description="Chapter 2",
                chapter_title="Fill Token",
                chapter_description="Use {{secret:api_key}} in field",
                narration_text="Enter {{secret:api_key}} into API key.",
            ),
        ],
    )

    prep = build_narration_steps(
        storyboard,
        vault=vault,
        overrides={"step-1": "Custom manual override for step 1."},
    )

    assert prep.narrated_on_chapters is True
    assert len(prep.tracker_steps) == 2
    assert prep.tracker_steps[0]["text"] == "Custom manual override for step 1."
    assert prep.tracker_steps[1]["text"] == "Enter the configured credential into API key."
    assert prep.storyboard_to_narration_id == {"sb-1": 1, "sb-3": 2}


def test_list_gemini_voices_returns_fallback_offline() -> None:
    settings = Settings(_env_file=None, gemini_api_key=None, use_stub_clients=True)
    voices = list_gemini_voices(settings)
    assert any(v["name"] == "Kore" for v in voices)
    opts = RunOptions(narrate=True, tts_voice="Puck")
    assert opts.narrate is True


def test_storage_classifies_audio_and_timestamps_and_ignores_internal_clips(tmp_path: Path) -> None:
    storage = LocalArtifactStorage(tmp_path)
    storage.save_bytes("run-a", "_tts_clips/step_001.wav", b"RIFF")
    storage.save_bytes("run-a", "take_0.mp4", b"ftypmp42")
    storage.save_bytes("run-a", "take_0_narration.mp3", b"ID3")
    storage.save_bytes("run-a", "take_0_timestamps.json", b"{}")
    storage.save_bytes("run-a", "take_0_subtitles.srt", b"1\n00:00:00,000 --> 00:00:01,000\nHi\n")

    items = storage.list_artifacts("run-a")
    kinds_by_name = {item.name: item.kind for item in items}

    assert "step_001.wav" not in kinds_by_name
    assert kinds_by_name["take_0.mp4"] == "video_mp4"
    assert kinds_by_name["take_0_narration.mp3"] == "audio_mp3"
    assert kinds_by_name["take_0_timestamps.json"] == "timestamps"
    assert kinds_by_name["take_0_subtitles.srt"] == "timestamps"


def test_synthesize_voice_preview_generates_playable_wav_in_stub_mode(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=None,
        use_stub_clients=True,
        gemini_tts_cache_dir=tmp_path / "tts_cache",
    )
    wav_path = synthesize_voice_preview(settings, voice="Puck")
    assert wav_path.exists()
    data = wav_path.read_bytes()
    assert data[:4] == b"RIFF"


def test_synthesize_voice_preview_requires_gemini_key_when_live(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=None,
        use_stub_clients=False,
        gemini_tts_cache_dir=tmp_path / "tts_cache",
    )
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        synthesize_voice_preview(settings, voice="Puck")
