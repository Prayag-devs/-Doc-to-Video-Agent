"""Gemini 3.8 TTS synthesis engine with SHA-256 clip caching, wave duration inspection, and voice listing."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from google import genai


@dataclass(frozen=True)
class AudioClip:
    """Synthesized or cached WAV narration clip for a single walkthrough step."""

    step_id: int
    text: str
    file_path: Path
    duration_ms: int
    cached: bool


@dataclass(frozen=True)
class VoiceInfo:
    """Summary metadata for an available Gemini voice."""

    name: str
    display_name: str | None = None
    voice_type: str | None = None
    gender: str | None = None
    language_codes: tuple[str, ...] = ()


class TTSEngine(Protocol):
    """Protocol implemented by GeminiTTSEngine and offline test/stub engines."""

    def synthesize(
        self,
        step_id: int,
        text: str,
        output_dir: Path,
        style: str | None = None,
        voice: str = "Kore",
    ) -> AudioClip:
        """Synthesize `text` to a WAV file in `output_dir` and return its AudioClip."""


def measure_wav_duration_ms(wav_path: Path) -> int:
    """Measure exact duration in milliseconds from a RIFF WAV header using built-in `wave`."""
    with wave.open(str(wav_path), "rb") as wav_file:
        frame_rate = wav_file.getframerate()
        n_frames = wav_file.getnframes()
        if frame_rate <= 0:
            raise ValueError(f"Invalid WAV frame rate {frame_rate} in {wav_path}")
        return int((n_frames / frame_rate) * 1000)


def _decode_audio_payload(raw_data: str | bytes) -> bytes:
    if isinstance(raw_data, bytes):
        if raw_data.startswith(b"RIFF"):
            return raw_data
        return base64.b64decode(raw_data)
    return base64.b64decode(raw_data)


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int) and status in {429, 500, 502, 503, 504}:
        return True
    return any(tok in msg for tok in ("429", "rate limit", "resource exhausted", "timeout", "503", "502", "500"))


class GeminiTTSEngine:
    """Google Gemini 3.8 TTS engine via Interactions API (`v1beta`) with SHA-256 caching."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        default_voice: str | None = None,
        default_style: str | None = None,
        cache_dir: Path | str | None = None,
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        resolved_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_TTS_MODEL") or "gemini-3.8-flash-tts"
        self.default_voice = default_voice or os.getenv("GEMINI_TTS_VOICE") or "Kore"
        self.default_style = (
            default_style
            or os.getenv("GEMINI_TTS_STYLE")
            or "clear, calm, professional software walkthrough"
        )
        self.cache_dir = Path(cache_dir or os.getenv("GEMINI_TTS_CACHE_DIR") or ".tts_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._max_retries = max(0, max_retries)
        self._base_backoff = max(0.05, base_backoff_seconds)

        if client is not None:
            self.client = client
        else:
            client_kwargs: dict[str, Any] = {"http_options": {"api_version": "v1beta"}}
            if resolved_key:
                client_kwargs["api_key"] = resolved_key
            self.client = genai.Client(**client_kwargs)

    def list_available_voices(self, language_code: list[str] | None = None) -> list[VoiceInfo]:
        """Query `client.voices.list` for available prebuilt, prompted, or replicated voices."""
        kwargs: dict[str, Any] = {}
        if language_code:
            kwargs["language_code"] = language_code
        response = self.client.voices.list(**kwargs)
        raw_voices = getattr(response, "voices", None) or []
        results: list[VoiceInfo] = []
        for voice_obj in raw_voices:
            langs = getattr(voice_obj, "language_codes", None) or ()
            lang_single = getattr(voice_obj, "language_code", None)
            if not langs and lang_single:
                langs = (str(lang_single),)
            voice_id = (
                getattr(voice_obj, "id", None)
                or getattr(voice_obj, "name", None)
                or getattr(voice_obj, "display_name", "")
            )
            results.append(
                VoiceInfo(
                    name=str(voice_id),
                    display_name=getattr(voice_obj, "display_name", None),
                    voice_type=getattr(voice_obj, "type", None),
                    gender=getattr(voice_obj, "gender", None),
                    language_codes=tuple(str(x) for x in langs),
                )
            )
        return results

    def synthesize(
        self,
        step_id: int,
        text: str,
        output_dir: Path,
        style: str | None = None,
        voice: str = "Kore",
    ) -> AudioClip:
        """Synthesize `text` into a `.wav` file, reusing SHA-256 cached clips when present."""
        output_dir.mkdir(parents=True, exist_ok=True)
        effective_voice = voice or self.default_voice
        effective_style = style or self.default_style
        cache_key = self._cache_key(
            model=self.model,
            voice=effective_voice,
            style=effective_style,
            text=text,
        )
        cached_wav = self.cache_dir / f"{cache_key}.wav"
        step_wav = output_dir / f"step_{step_id:03d}_{cache_key[:10]}.wav"

        if cached_wav.exists() and cached_wav.stat().st_size > 44:
            shutil.copy2(cached_wav, step_wav)
            duration_ms = measure_wav_duration_ms(step_wav)
            return AudioClip(
                step_id=step_id,
                text=text,
                file_path=step_wav,
                duration_ms=duration_ms,
                cached=True,
            )

        interaction = self._create_interaction_with_retry(
            text=text,
            style=effective_style,
            voice=effective_voice,
        )
        output_audio = getattr(interaction, "output_audio", None)
        raw_data = getattr(output_audio, "data", None) if output_audio is not None else None
        if not raw_data:
            raise RuntimeError(
                f"Gemini TTS returned no output_audio.data for step {step_id} (status={getattr(interaction, 'status', None)})."
            )

        wav_bytes = _decode_audio_payload(raw_data)
        cached_wav.write_bytes(wav_bytes)
        shutil.copy2(cached_wav, step_wav)
        duration_ms = measure_wav_duration_ms(step_wav)
        return AudioClip(
            step_id=step_id,
            text=text,
            file_path=step_wav,
            duration_ms=duration_ms,
            cached=False,
        )

    def _create_interaction_with_retry(self, *, text: str, style: str, voice: str) -> Any:
        attempt = 0
        while True:
            try:
                return self.client.interactions.create(
                    model=self.model,
                    input=[
                        {
                            "type": "user_input",
                            "content": [
                                {
                                    "type": "text",
                                    "text": text,
                                    "annotations": [
                                        {
                                            "type": "speech_metadata",
                                            "style": style,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                    response_format={"type": "audio"},
                    generation_config={"speech_config": [{"voice": voice}]},
                )
            except Exception as exc:
                if attempt >= self._max_retries or not _is_retryable_error(exc):
                    raise
                delay = self._base_backoff * (2**attempt)
                attempt += 1
                time.sleep(delay)

    @staticmethod
    def _cache_key(*, model: str, voice: str, style: str, text: str) -> str:
        canonical = json.dumps(
            {"model": model, "voice": voice, "style": style, "text": text},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class StubTTSEngine:
    """Offline deterministic WAV synthesizer (for unit/integration tests without GEMINI_API_KEY)."""

    def __init__(self, *, sample_rate: int = 24_000, ms_per_word: int = 120) -> None:
        self._sample_rate = sample_rate
        self._ms_per_word = ms_per_word

    def synthesize(
        self,
        step_id: int,
        text: str,
        output_dir: Path,
        style: str | None = None,
        voice: str = "Kore",
    ) -> AudioClip:
        del style, voice
        output_dir.mkdir(parents=True, exist_ok=True)
        words = max(1, len(text.split()))
        duration_ms = max(400, min(2_000, words * self._ms_per_word))
        n_frames = int(self._sample_rate * (duration_ms / 1000.0))

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
        step_wav = output_dir / f"step_{step_id:03d}_{digest}.wav"

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_out:
            wav_out.setnchannels(1)
            wav_out.setsampwidth(2)
            wav_out.setframerate(self._sample_rate)
            wav_out.writeframes(b"\x00\x00" * n_frames)
        step_wav.write_bytes(buf.getvalue())

        return AudioClip(
            step_id=step_id,
            text=text,
            file_path=step_wav,
            duration_ms=measure_wav_duration_ms(step_wav),
            cached=False,
        )
