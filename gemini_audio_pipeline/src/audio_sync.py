"""Step timeline clock tracking and post-action UI pacing synchronization."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tts_engine import AudioClip, TTSEngine


@dataclass(frozen=True)
class AudioTimelineEvent:
    """Synchronized timeline entry emitted for timestamp export and subtitle tracks."""

    step_id: int
    title: str
    text: str
    start_ms: int
    duration_ms: int
    end_ms: int
    file_path: Path
    cached: bool


class AudioTimelineTracker:
    """Tracks monotonic screen-recording offsets and computes UI hold durations per voice clip."""

    def __init__(self, tts_engine: TTSEngine) -> None:
        self._tts_engine = tts_engine
        self.recording_start: float | None = None
        self._offset_ms: int = 0
        self.audio_events: list[tuple[int, Path]] = []
        self.timeline_events: list[AudioTimelineEvent] = []
        self.prepared_clips: dict[int, AudioClip] = {}

    def start_clock(self, *, offset_ms: int = 0, clear_existing: bool = True) -> float:
        """Capture the monotonic start timestamp of the screen recording (or chapter segment)."""
        self.recording_start = time.monotonic()
        self._offset_ms = max(0, int(offset_ms))
        if clear_existing:
            self.audio_events.clear()
            self.timeline_events.clear()
        return self.recording_start

    def prepare_step_audio(
        self,
        steps: Sequence[Mapping[str, Any]],
        output_dir: Path,
        *,
        default_style: str | None = None,
        default_voice: str = "Kore",
    ) -> dict[int, AudioClip]:
        """Pre-synthesize all step `.wav` files before opening/recording the browser."""
        clips: dict[int, AudioClip] = {}
        for idx, step in enumerate(steps, start=1):
            step_id = int(step.get("step_id", idx))
            text = str(step.get("text", "")).strip()
            if not text:
                continue
            style = step.get("style", default_style)
            voice = str(step.get("voice") or default_voice)
            clip = self._tts_engine.synthesize(
                step_id=step_id,
                text=text,
                output_dir=output_dir,
                style=str(style) if style is not None else None,
                voice=voice,
            )
            clips[step_id] = clip
        self.prepared_clips.update(clips)
        return clips

    def mark_step_start(
        self,
        step_id: int,
        clip: AudioClip,
        *,
        title: str | None = None,
    ) -> int:
        """Log `start_ms` relative to `start_clock()` and record `(start_ms, clip.file_path)`."""
        if self.recording_start is None:
            raise RuntimeError("start_clock() must be called before mark_step_start().")
        start_ms = self._offset_ms + max(0, int((time.monotonic() - self.recording_start) * 1000))
        self.audio_events.append((start_ms, clip.file_path))
        self.timeline_events.append(
            AudioTimelineEvent(
                step_id=step_id,
                title=title or f"Step {step_id}",
                text=clip.text,
                start_ms=start_ms,
                duration_ms=clip.duration_ms,
                end_ms=start_ms + clip.duration_ms,
                file_path=clip.file_path,
                cached=clip.cached,
            )
        )
        return start_ms

    @staticmethod
    def calculate_post_action_wait_ms(
        step_monotonic_start: float,
        audio_duration_ms: int,
        buffer_ms: int = 350,
    ) -> int:
        """Compute remaining milliseconds to hold on screen so voice clip + buffer finishes."""
        elapsed_action_ms = max(0, int((time.monotonic() - step_monotonic_start) * 1000))
        return max(0, (audio_duration_ms + buffer_ms) - elapsed_action_ms)

    def export_timestamps_json(self, output_path: Path) -> Path:
        """Write timeline offsets, durations, and transcripts to JSON for separate download."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_clips": len(self.timeline_events),
            "total_duration_ms": max((e.end_ms for e in self.timeline_events), default=0),
            "events": [
                {
                    "step_id": e.step_id,
                    "title": e.title,
                    "text": e.text,
                    "start_ms": e.start_ms,
                    "duration_ms": e.duration_ms,
                    "end_ms": e.end_ms,
                    "start_timecode": _ms_to_srt(e.start_ms),
                    "end_timecode": _ms_to_srt(e.end_ms),
                    "clip_filename": e.file_path.name,
                    "cached": e.cached,
                }
                for e in self.timeline_events
            ],
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path

    def export_srt(self, output_path: Path) -> Path:
        """Write synchronized SubRip (`.srt`) captions/timestamps for separate download."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        blocks: list[str] = []
        for idx, evt in enumerate(self.timeline_events, start=1):
            start_tc = _ms_to_srt(evt.start_ms)
            end_tc = _ms_to_srt(max(evt.start_ms + 100, evt.end_ms))
            blocks.append(f"{idx}\n{start_tc} --> {end_tc}\n{evt.text}\n")
        output_path.write_text("\n".join(blocks), encoding="utf-8")
        return output_path


def _ms_to_srt(ms: int) -> str:
    hours, rem = divmod(max(0, ms), 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"
