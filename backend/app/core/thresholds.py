"""Confidence thresholds and calibration persistence."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

DEFAULT_ACT_THRESHOLD = 0.75
DEFAULT_PRESENCE_THRESHOLD = 0.70
DEFAULT_VERIFY_THRESHOLD = 0.80
DEFAULT_POPUP_THRESHOLD = 0.70


class Thresholds(BaseModel):
    """Decision confidence thresholds controlling autonomous execution vs fallback/handoff."""

    act: float = Field(default=DEFAULT_ACT_THRESHOLD, ge=0.0, le=1.0)
    presence: float = Field(default=DEFAULT_PRESENCE_THRESHOLD, ge=0.0, le=1.0)
    verify: float = Field(default=DEFAULT_VERIFY_THRESHOLD, ge=0.0, le=1.0)
    popup: float = Field(default=DEFAULT_POPUP_THRESHOLD, ge=0.0, le=1.0)
    source: str = Field(default="placeholder")
    calibrated_at: datetime | None = Field(default=None)
    metrics: dict[str, Any] = Field(default_factory=dict)


def load_thresholds(
    *,
    act: float = DEFAULT_ACT_THRESHOLD,
    presence: float = DEFAULT_PRESENCE_THRESHOLD,
    verify: float = DEFAULT_VERIFY_THRESHOLD,
    popup: float = DEFAULT_POPUP_THRESHOLD,
    calibration_file: Path | None = None,
) -> Thresholds:
    """Load thresholds, applying overrides from `calibration_file` when present."""
    base = Thresholds(act=act, presence=presence, verify=verify, popup=popup)
    if calibration_file is not None and calibration_file.exists():
        raw = json.loads(calibration_file.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            payload = raw.get("thresholds", raw)
            if isinstance(payload, dict):
                return Thresholds.model_validate(
                    {
                        **base.model_dump(),
                        **payload,
                        "source": str(raw.get("source", payload.get("source", "calibrated"))),
                        "calibrated_at": raw.get("calibrated_at", payload.get("calibrated_at")),
                        "metrics": raw.get("metrics", payload.get("metrics", {})),
                    }
                )
    return base


def save_thresholds(calibration_file: Path, thresholds: Thresholds) -> None:
    """Persist calibrated thresholds and benchmark metrics to `calibration_file`."""
    calibration_file.parent.mkdir(parents=True, exist_ok=True)
    calibration_file.write_text(thresholds.model_dump_json(indent=2), encoding="utf-8")
