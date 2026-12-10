"""Typed application settings loaded from environment and calibration overrides."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from app.core.thresholds import (
    DEFAULT_ACT_THRESHOLD,
    DEFAULT_POPUP_THRESHOLD,
    DEFAULT_PRESENCE_THRESHOLD,
    DEFAULT_VERIFY_THRESHOLD,
    Thresholds,
    load_thresholds,
)
from app.services.secrets import register_global_secret


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=(Path(__file__).resolve().parents[3] / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # TypeSafe / Jev
    typesafe_api_key: SecretStr | None = Field(default=None, validation_alias="TYPESAFE_API_KEY")
    typesafe_base_url: str = Field(default="https://api.typesafe.ai", validation_alias="TYPESAFE_BASE_URL")
    jev_model: str = Field(default="jev-1.14.0", validation_alias="JEV_MODEL")

    # OpenAI
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    planner_model: str = Field(default="gpt-6.2-sol", validation_alias="PLANNER_MODEL")
    basic_planner_fallback_model: str = Field(
        default="gpt-6-luna", validation_alias="BASIC_PLANNER_FALLBACK_MODEL"
    )
    complex_planner_model: str = Field(default="gpt-6.2-sol", validation_alias="COMPLEX_PLANNER_MODEL")
    fallback_model: str = Field(default="gpt-6.1-terra", validation_alias="FALLBACK_MODEL")
    decisions_model: str = Field(default="gpt-6-luna", validation_alias="DECISIONS_MODEL")

    # Complexity & Performance Routing Thresholds
    complex_page_threshold: int = Field(default=3, ge=1, validation_alias="COMPLEX_PAGE_THRESHOLD")
    complex_word_threshold: int = Field(default=800, ge=1, validation_alias="COMPLEX_WORD_THRESHOLD")
    complex_line_threshold: int = Field(default=25, ge=1, validation_alias="COMPLEX_LINE_THRESHOLD")
    slow_network_ms_threshold: int = Field(default=1500, ge=100, validation_alias="SLOW_NETWORK_MS_THRESHOLD")

    # Gemini TTS Narration & Video Audio Editing
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    gemini_tts_model: str = Field(default="gemini-3.8-flash-tts", validation_alias="GEMINI_TTS_MODEL")
    gemini_tts_voice: str = Field(default="Kore", validation_alias="GEMINI_TTS_VOICE")
    gemini_tts_style: str = Field(
        default="clear, calm, professional software walkthrough",
        validation_alias="GEMINI_TTS_STYLE",
    )
    gemini_tts_cache_dir: Path = Field(
        default=Path("./storage/tts_cache"),
        validation_alias="GEMINI_TTS_CACHE_DIR",
    )
    audio_transcribe_model: str = Field(
        default="whisper-1",
        validation_alias="AUDIO_TRANSCRIBE_MODEL",
    )
    audio_polish_model: str | None = Field(
        default=None,
        validation_alias="AUDIO_POLISH_MODEL",
    )
    max_video_upload_mb: int = Field(default=500, ge=1, le=2048, validation_alias="MAX_VIDEO_UPLOAD_MB")
    local_music_dir: Path = Field(
        default=Path(r"C:\Users\praya\Downloads\NCM"),
        validation_alias="LOCAL_MUSIC_DIR",
    )

    # Storage & Database
    database_url: str = Field(default="sqlite+aiosqlite:///./data/doc2video.db", validation_alias="DATABASE_URL")
    artifact_dir: Path = Field(default=Path("./artifacts"), validation_alias="ARTIFACT_DIR")
    calibration_file: Path = Field(default=Path("./calibration.json"), validation_alias="CALIBRATION_FILE")

    # Security & Policy
    allowed_domains: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1"],
        validation_alias="ALLOWED_DOMAINS",
    )

    # Browser & Recording
    viewport_width: int = Field(default=1920, ge=320, validation_alias="VIEWPORT_WIDTH")
    viewport_height: int = Field(default=1080, ge=240, validation_alias="VIEWPORT_HEIGHT")
    screencast_fps: int = Field(default=30, ge=1, le=60, validation_alias="SCREENCAST_FPS")
    screencast_quality: int = Field(default=90, ge=1, le=100, validation_alias="SCREENCAST_QUALITY")
    headless: bool = Field(default=True, validation_alias="HEADLESS")

    # Thresholds (overridden at startup if CALIBRATION_FILE exists)
    threshold_act: float = Field(default=DEFAULT_ACT_THRESHOLD, ge=0.0, le=1.0, validation_alias="THRESHOLD_ACT")
    threshold_presence: float = Field(
        default=DEFAULT_PRESENCE_THRESHOLD, ge=0.0, le=1.0, validation_alias="THRESHOLD_PRESENCE"
    )
    threshold_verify: float = Field(
        default=DEFAULT_VERIFY_THRESHOLD, ge=0.0, le=1.0, validation_alias="THRESHOLD_VERIFY"
    )
    threshold_popup: float = Field(
        default=DEFAULT_POPUP_THRESHOLD, ge=0.0, le=1.0, validation_alias="THRESHOLD_POPUP"
    )

    # Budgets
    max_attempts_per_step: int = Field(default=3, ge=1, validation_alias="MAX_ATTEMPTS_PER_STEP")
    max_steps_per_run: int = Field(default=150, ge=1, validation_alias="MAX_STEPS_PER_RUN")
    max_run_seconds: int = Field(default=1200, ge=10, validation_alias="MAX_RUN_SECONDS")
    max_cost_usd: float = Field(default=2.0, ge=0.0, validation_alias="MAX_COST_USD")
    max_retakes: int = Field(default=2, ge=0, validation_alias="MAX_RETAKES")
    max_replans: int = Field(default=10, ge=0, validation_alias="MAX_REPLANS")

    # Offline / Stub toggle
    use_stub_clients: bool = Field(default=False, validation_alias="USE_STUB_CLIENTS")

    @field_validator("allowed_domains", mode="before")
    @classmethod
    def _parse_allowed_domains(cls, value: Any) -> list[str]:
        if value is None:
            return ["localhost", "127.0.0.1"]
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(item).strip().lower() for item in parsed if str(item).strip()]
            return [part.strip().lower() for part in stripped.split(",") if part.strip()]
        if isinstance(value, (list, tuple, set)):
            return [str(item).strip().lower() for item in value if str(item).strip()]
        raise ValueError("ALLOWED_DOMAINS must be a comma-separated string or list of domains.")

    def model_post_init(self, __context: Any) -> None:
        if self.typesafe_api_key is not None:
            register_global_secret(self.typesafe_api_key.get_secret_value())
        if self.openai_api_key is not None:
            register_global_secret(self.openai_api_key.get_secret_value())
        if self.gemini_api_key is not None:
            register_global_secret(self.gemini_api_key.get_secret_value())

    @property
    def thresholds(self) -> Thresholds:
        """Return effective thresholds with calibration overrides applied."""
        return load_thresholds(
            act=self.threshold_act,
            presence=self.threshold_presence,
            verify=self.threshold_verify,
            popup=self.threshold_popup,
            calibration_file=self.calibration_file,
        )

    def resolved_typesafe_key(self) -> str | None:
        """Return plain TypeSafe API key string when set (do not log)."""
        return self.typesafe_api_key.get_secret_value() if self.typesafe_api_key else None

    def resolved_openai_key(self) -> str | None:
        """Return plain OpenAI API key string when set (do not log)."""
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None

    def resolved_gemini_key(self) -> str | None:
        """Return plain Gemini API key string when set (do not log)."""
        return self.gemini_api_key.get_secret_value() if self.gemini_api_key else None


def get_settings() -> Settings:
    """Construct fresh Settings loaded from environment and `.env`."""
    return Settings()
