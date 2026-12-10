"""Narration script preparation, secret scrubbing, and Gemini TTS factory helpers."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gemini_audio_pipeline import (
    GeminiTTSEngine,
    OpenAITTSEngine,
    StubTTSEngine,
    TTSEngine,
    VoiceInfo,
    is_openai_tts_model,
)

from app.core.config import Settings
from app.models.run import RunOptions
from app.models.storyboard import Storyboard, StoryboardStep
from app.services.secrets import REDACTED, SECRET_PLACEHOLDER_RE, SecretVault, redact_text

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_PREBUILT_VOICES: list[dict[str, Any]] = [
    {"name": "Kore", "gender": "Female", "language_codes": ["en-US"]},
    {"name": "Puck", "gender": "Male", "language_codes": ["en-US"]},
    {"name": "Charon", "gender": "Male", "language_codes": ["en-US"]},
    {"name": "Aoede", "gender": "Female", "language_codes": ["en-US"]},
    {"name": "Fenrir", "gender": "Male", "language_codes": ["en-US"]},
    {"name": "Leda", "gender": "Female", "language_codes": ["en-US"]},
    {"name": "Orus", "gender": "Male", "language_codes": ["en-US"]},
    {"name": "Zephyr", "gender": "Female", "language_codes": ["en-US"]},
]

OPENAI_PREBUILT_VOICES: list[dict[str, Any]] = [
    {"name": "marin", "gender": "Female · Presentation", "language_codes": ["en-US"]},
    {"name": "cedar", "gender": "Male · Presentation", "language_codes": ["en-US"]},
    {"name": "coral", "gender": "Female", "language_codes": ["en-US"]},
    {"name": "sage", "gender": "Female", "language_codes": ["en-US"]},
    {"name": "alloy", "gender": "Neutral", "language_codes": ["en-US"]},
    {"name": "ash", "gender": "Male", "language_codes": ["en-US"]},
    {"name": "ballad", "gender": "Male", "language_codes": ["en-US"]},
    {"name": "echo", "gender": "Male", "language_codes": ["en-US"]},
    {"name": "fable", "gender": "Neutral", "language_codes": ["en-US"]},
    {"name": "nova", "gender": "Female", "language_codes": ["en-US"]},
    {"name": "onyx", "gender": "Male", "language_codes": ["en-US"]},
    {"name": "shimmer", "gender": "Female", "language_codes": ["en-US"]},
    {"name": "verse", "gender": "Male", "language_codes": ["en-US"]},
]


@dataclass(frozen=True, slots=True)
class NarrationBuildResult:
    """Prepared TTS steps plus StoryboardStep ID -> sequential narration step ID map."""

    tracker_steps: list[dict[str, Any]]
    storyboard_to_narration_id: dict[str, int]
    narrated_on_chapters: bool


def sanitize_narration_text(text: str, vault: SecretVault | None = None) -> str:
    """Scrub secret values and `{{secret:...}}` placeholders before sending text to TTS."""
    scrubbed = SECRET_PLACEHOLDER_RE.sub("the configured credential", text)
    scrubbed = vault.redact(scrubbed) if vault is not None else redact_text(scrubbed)
    scrubbed = scrubbed.replace(REDACTED, "authorized credentials")
    return _WHITESPACE_RE.sub(" ", scrubbed).strip()


def build_narration_steps(
    storyboard: Storyboard,
    *,
    vault: SecretVault | None = None,
    overrides: Mapping[str, str] | None = None,
    style: str | None = None,
    voice: str | None = None,
) -> NarrationBuildResult:
    """Build sanitized step narration inputs mapped cleanly onto `StoryboardStep.id`."""
    override_map = {str(k): v for k, v in (overrides or {}).items()}
    has_chapters = any(step.action == "chapter" for step in storyboard.steps)

    tracker_steps: list[dict[str, Any]] = []
    sb_to_narration_id: dict[str, int] = {}
    seq_id = 1

    for step in storyboard.steps:
        if has_chapters:
            if step.action != "chapter":
                continue
        elif step.action in {"pause", "assert"}:
            continue

        raw_text = _pick_step_narration_text(step, override_map)
        if not raw_text:
            continue

        clean_text = sanitize_narration_text(raw_text, vault=vault)
        if not clean_text:
            continue

        title = sanitize_narration_text(
            step.chapter_title or step.description or f"Step {seq_id}",
            vault=vault,
        )
        entry: dict[str, Any] = {
            "step_id": seq_id,
            "storyboard_step_id": step.id,
            "plan_step_id": step.plan_step_id,
            "title": title,
            "text": clean_text,
        }
        if style:
            entry["style"] = style
        if voice:
            entry["voice"] = voice

        tracker_steps.append(entry)
        sb_to_narration_id[step.id] = seq_id
        seq_id += 1

    return NarrationBuildResult(
        tracker_steps=tracker_steps,
        storyboard_to_narration_id=sb_to_narration_id,
        narrated_on_chapters=has_chapters,
    )


def _pick_step_narration_text(step: StoryboardStep, overrides: Mapping[str, str]) -> str:
    candidates = [
        overrides.get(step.plan_step_id) if step.plan_step_id else None,
        overrides.get(step.id),
        step.narration_text,
        step.chapter_description,
        step.chapter_title,
        step.description,
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def create_tts_engine(settings: Settings, options: RunOptions | None = None) -> TTSEngine:
    """Create OpenAITTSEngine, GeminiTTSEngine, or StubTTSEngine from settings + per-run options."""
    model = (options.tts_model if options and options.tts_model else None) or settings.gemini_tts_model
    voice = (options.tts_voice if options and options.tts_voice else None) or settings.gemini_tts_voice
    style = (options.tts_style if options and options.tts_style else None) or settings.gemini_tts_style
    use_stub = (options.use_stub if options else False) or settings.use_stub_clients

    if use_stub:
        return StubTTSEngine()

    if is_openai_tts_model(model):
        openai_key = settings.resolved_openai_key()
        if not openai_key:
            logger.warning("OPENAI_API_KEY not configured for OpenAI TTS; falling back to offline StubTTSEngine.")
            return StubTTSEngine()
        return OpenAITTSEngine(
            api_key=openai_key,
            model=model,
            default_voice=voice,
            default_style=style,
            cache_dir=settings.gemini_tts_cache_dir,
        )

    api_key = settings.resolved_gemini_key()
    if not api_key:
        openai_key = settings.resolved_openai_key()
        if openai_key:
            logger.info("GEMINI_API_KEY not configured; using OpenAITTSEngine (gpt-4o-mini-tts) backup.")
            return OpenAITTSEngine(
                api_key=openai_key,
                model="gpt-4o-mini-tts",
                default_voice="marin",
                default_style=style,
                cache_dir=settings.gemini_tts_cache_dir,
            )
        logger.warning("GEMINI_API_KEY not configured; falling back to offline StubTTSEngine.")
        return StubTTSEngine()

    return GeminiTTSEngine(
        api_key=api_key,
        model=model,
        default_voice=voice,
        default_style=style,
        cache_dir=settings.gemini_tts_cache_dir,
    )


def list_gemini_voices(settings: Settings, *, language_code: list[str] | None = None) -> list[dict[str, Any]]:
    """Return available Gemini TTS voices when online, or curated prebuilt defaults offline."""
    api_key = settings.resolved_gemini_key()
    if settings.use_stub_clients or not api_key:
        return list(DEFAULT_PREBUILT_VOICES)

    try:
        engine = GeminiTTSEngine(
            api_key=api_key,
            model=settings.gemini_tts_model,
            default_voice=settings.gemini_tts_voice,
            default_style=settings.gemini_tts_style,
            cache_dir=settings.gemini_tts_cache_dir,
        )
        voices: list[VoiceInfo] = engine.list_available_voices(language_code=language_code)
        if voices:
            return [
                {
                    "name": v.name,
                    "gender": v.gender,
                    "language_codes": v.language_codes,
                }
                for v in voices
            ]
    except Exception as exc:
        logger.warning("Failed to list Gemini voices dynamically; using curated fallback: %s", exc)

    return list(DEFAULT_PREBUILT_VOICES)


def synthesize_voice_preview(
    settings: Settings,
    *,
    voice: str = "Kore",
    model: str | None = None,
    style: str | None = None,
) -> Path:
    """Synthesize a short WAV voice preview via Gemini 3.8 TTS (or StubTTSEngine in stub mode)."""
    clean_voice = voice.strip() or settings.gemini_tts_voice
    selected_model = (model or settings.gemini_tts_model).strip() or settings.gemini_tts_model
    selected_style = (style or settings.gemini_tts_style).strip() or settings.gemini_tts_style
    preview_dir = settings.gemini_tts_cache_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    sample_text = f"Hello, this is the {clean_voice} narration voice preview."

    if settings.use_stub_clients:
        clip = StubTTSEngine().synthesize(
            step_id=1,
            text=sample_text,
            output_dir=preview_dir,
            style=selected_style,
            voice=clean_voice,
        )
        return Path(clip.file_path)

    if is_openai_tts_model(selected_model):
        openai_key = settings.resolved_openai_key()
        if not openai_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not configured in .env. Add your key in .env to preview OpenAI TTS voices."
            )
        engine: TTSEngine = OpenAITTSEngine(
            api_key=openai_key,
            model=selected_model,
            default_voice=clean_voice,
            default_style=selected_style,
            cache_dir=settings.gemini_tts_cache_dir,
        )
    else:
        api_key = settings.resolved_gemini_key()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured in .env. Add your key in .env to preview live Gemini TTS voices."
            )
        engine = GeminiTTSEngine(
            api_key=api_key,
            model=selected_model,
            default_voice=clean_voice,
            default_style=selected_style,
            cache_dir=settings.gemini_tts_cache_dir,
        )
    clip = engine.synthesize(
        step_id=1,
        text=sample_text,
        output_dir=preview_dir,
        style=selected_style,
        voice=clean_voice,
    )
    return Path(clip.file_path)
