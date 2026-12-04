"""Runnable demo for the 3 Optimo360 walkthrough narration steps.

Verify FFmpeg and run:
    ffmpeg -version
    python example_usage.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from src.audio_muxer import export_timeline_audio, mux_audio_with_video
from src.audio_sync import AudioTimelineTracker
from src.tts_engine import GeminiTTSEngine, StubTTSEngine, TTSEngine

OPTIMO360_STEPS = [
    {
        "step_id": 1,
        "title": "Open Login Page",
        "text": "Opening the Optimo360 Tool Management System login page.",
        "simulated_action_sec": 0.45,
    },
    {
        "step_id": 2,
        "title": "Enter Credentials",
        "text": "Entering authorized credentials into the email and password fields.",
        "simulated_action_sec": 0.60,
    },
    {
        "step_id": 3,
        "title": "Route to Dashboard",
        "text": "Signing in and routing to the main tools management dashboard.",
        "simulated_action_sec": 0.50,
    },
]


def main() -> None:
    load_dotenv()
    out_dir = Path("demo_output")
    clips_dir = out_dir / "clips"

    style = os.getenv("GEMINI_TTS_STYLE", "clear, calm, professional software walkthrough")
    voice = os.getenv("GEMINI_TTS_VOICE", "Kore")

    engine: TTSEngine
    if os.getenv("GEMINI_API_KEY"):
        engine = GeminiTTSEngine(default_style=style, default_voice=voice)
        print(f"Using GeminiTTSEngine (model={engine.model}, voice={voice})")
    else:
        print("GEMINI_API_KEY not set; falling back to StubTTSEngine for offline timing/FFmpeg demo.")
        engine = StubTTSEngine()

    tracker = AudioTimelineTracker(engine)
    clips = tracker.prepare_step_audio(
        OPTIMO360_STEPS,
        clips_dir,
        default_style=style,
        default_voice=voice,
    )

    tracker.start_clock()
    for step in OPTIMO360_STEPS:
        step_id = int(step["step_id"])
        clip = clips[step_id]
        step_start = time.monotonic()
        start_ms = tracker.mark_step_start(step_id, clip, title=str(step["title"]))

        # Simulate UI action execution duration
        time.sleep(float(step["simulated_action_sec"]))

        wait_ms = tracker.calculate_post_action_wait_ms(step_start, clip.duration_ms, buffer_ms=350)
        print(
            f"Step {step_id}: start_ms={start_ms}, duration_ms={clip.duration_ms}, "
            f"cached={clip.cached}, post_action_wait_ms={wait_ms}"
        )
        # In live Playwright/Appium execution: time.sleep(wait_ms / 1000.0)

    mp3_path = export_timeline_audio(tracker.audio_events, out_dir / "optimo360_narration.mp3")
    ts_json_path = tracker.export_timestamps_json(out_dir / "optimo360_timestamps.json")
    srt_path = tracker.export_srt(out_dir / "optimo360_subtitles.srt")
    print(f"Exported narration audio: {mp3_path}")
    print(f"Exported timestamps JSON: {ts_json_path}")
    print(f"Exported SRT captions:    {srt_path}")

    raw_video = Path("raw_recording.webm")
    if raw_video.exists():
        mp4_path = mux_audio_with_video(
            raw_video,
            tracker.audio_events,
            out_dir / "optimo360_narrated.mp4",
        )
        print(f"Muxed narrated video: {mp4_path}")
    else:
        print(
            "No raw_recording.webm found; once recorded, mux with:\n"
            '  mux_audio_with_video(Path("raw_recording.webm"), tracker.audio_events, Path("demo_output/optimo360_narrated.mp4"))'
        )


if __name__ == "__main__":
    main()
