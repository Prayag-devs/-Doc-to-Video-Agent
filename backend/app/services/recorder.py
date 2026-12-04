"""Deterministic ReplayRecorder: plain code, zero model calls, 1080p screencast."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import shutil
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gemini_audio_pipeline import (
    AudioClip,
    AudioTimelineTracker,
    FFmpegMuxError,
    TTSEngine,
    export_timeline_audio,
    mux_audio_with_video,
)
from playwright.async_api import Page
from pydantic import BaseModel, Field

from app.core.allowlist import validate_action_policy, validate_url_allowed
from app.core.logging import get_logger, log_context
from app.models.run import EventType, SSEEventMessage
from app.models.storyboard import Storyboard, StoryboardStep
from app.services.browser import BrowserService, resolve_locator
from app.services.narration import build_narration_steps
from app.services.secrets import SecretVault

logger = get_logger("recorder")

EventSink = Callable[[SSEEventMessage], Awaitable[None] | None]


class ReplayStepOutcome(BaseModel):
    """Deterministic execution result of a single StoryboardStep."""

    step_id: str
    plan_step_id: str | None = None
    order: int
    action: str
    success: bool
    url_after: str = ""
    screenshot_path: str | None = None
    error: str | None = None


class ReplayResult(BaseModel):
    """Result of a deterministic Storyboard replay and screencast recording."""

    run_id: str
    success: bool
    video_webm_path: str | None = None
    video_mp4_path: str | None = None
    audio_mp3_path: str | None = None
    timestamps_path: str | None = None
    srt_path: str | None = None
    report_path: str | None = None
    outcomes: list[ReplayStepOutcome] = Field(default_factory=list)
    failed_step: StoryboardStep | None = None
    error: str | None = None


class ReplayRecorder:
    """Replays a compiled Storyboard in a fresh Playwright context with zero model calls."""

    def __init__(
        self,
        *,
        browser: BrowserService,
        vault: SecretVault,
        allowed_domains: Sequence[str],
        fps: int = 30,
        quality: int = 90,
        convert_mp4: bool = False,
        narrate: bool = False,
        narration_engine: TTSEngine | None = None,
        narration_overrides: Mapping[str, str] | None = None,
        tts_voice: str | None = None,
        tts_style: str | None = None,
        on_event: EventSink | None = None,
    ) -> None:
        self._browser = browser
        self._vault = vault
        self._allowed_domains = list(allowed_domains)
        self._fps = fps
        self._quality = quality
        self._convert_mp4 = convert_mp4
        self._narrate = narrate
        self._narration_engine = narration_engine
        self._narration_overrides = dict(narration_overrides or {})
        self._tts_voice = tts_voice
        self._tts_style = tts_style
        self._on_event = on_event

    async def replay(
        self,
        *,
        storyboard: Storyboard,
        output_dir: Path,
        storage_state: dict[str, Any] | None = None,
        record_video: bool = True,
        take_name: str = "recording",
    ) -> ReplayResult:
        """Execute `storyboard` deterministically, recording 1080p screencast if `record_video` is True."""
        output_dir.mkdir(parents=True, exist_ok=True)
        webm_path = output_dir / f"{take_name}.webm"
        mp4_path = output_dir / f"{take_name}.mp4"
        mp3_path = output_dir / f"{take_name}_narration.mp3"
        timestamps_path = output_dir / f"{take_name}_timestamps.json"
        srt_path = output_dir / f"{take_name}_subtitles.srt"
        report_path = output_dir / f"{take_name}_report.json"

        steps = sorted(storyboard.steps, key=lambda s: s.order)
        start_idx = 1 if (steps and steps[0].action == "goto") else 0

        tracker: AudioTimelineTracker | None = None
        clips_by_step_id: dict[int, AudioClip] = {}
        sb_to_narration_id: dict[str, int] = {}
        narration_titles: dict[int, str] = {}
        narrated_on_chapters = True

        if self._narrate and self._narration_engine is not None and record_video:
            narration_board = (
                storyboard.model_copy(update={"steps": steps[start_idx:]})
                if start_idx > 0
                else storyboard
            )
            prep = build_narration_steps(
                narration_board,
                vault=self._vault,
                overrides=self._narration_overrides,
                style=self._tts_style,
                voice=self._tts_voice,
            )
            if prep.tracker_steps:
                tracker = AudioTimelineTracker(self._narration_engine)
                clips_by_step_id = await asyncio.to_thread(
                    tracker.prepare_step_audio,
                    prep.tracker_steps,
                    output_dir / "_tts_clips",
                )
                sb_to_narration_id = prep.storyboard_to_narration_id
                narration_titles = {
                    int(item["step_id"]): str(item.get("title") or f"Step {item['step_id']}")
                    for item in prep.tracker_steps
                }
                narrated_on_chapters = prep.narrated_on_chapters

        context = await self._browser.new_context(
            storage_state=storage_state  # type: ignore[arg-type]
        )
        outcomes: list[ReplayStepOutcome] = []
        failed_step: StoryboardStep | None = None
        overall_error: str | None = None
        screencast_active = False

        try:
            page = await context.new_page()
            await self._browser.register_popup_handlers(page)

            # Start recording ONLY after the first page has loaded
            if start_idx == 1:
                first_step = steps[0]
                await self._execute_step(storyboard.run_id, page, first_step, output_dir, outcomes)
            else:
                initial_url = validate_url_allowed(storyboard.target_url, self._allowed_domains)
                await page.goto(initial_url, wait_until="domcontentloaded")
                await page.wait_for_timeout(200)

            if record_video:
                await page.screencast.start(
                    path=webm_path,
                    size={"width": storyboard.viewport_width, "height": storyboard.viewport_height},
                    fps=self._fps,
                    quality=self._quality,
                )
                screencast_active = True
                if tracker is not None:
                    tracker.start_clock()
                await page.screencast.show_actions(
                    cursor="pointer",
                    position="top-right",
                    duration=600,
                    style={
                        "point": "width: 16px; height: 16px; border-radius: 50%; background: #2563eb; border: 2px solid #ffffff;",
                        "highlight": "outline: 3px solid #2563eb; background: rgba(37, 99, 235, 0.14);",
                        "title": "font-size: 16px; background: rgba(15, 23, 42, 0.88); color: #f8fafc; padding: 6px 10px; border-radius: 6px;",
                    },
                )

            active_narration_id: int | None = None
            active_narration_start: float | None = None

            async def _finish_active_narration() -> None:
                nonlocal active_narration_id, active_narration_start
                if active_narration_id is not None and active_narration_start is not None and tracker is not None:
                    clip = clips_by_step_id[active_narration_id]
                    wait_ms = tracker.calculate_post_action_wait_ms(
                        active_narration_start,
                        clip.duration_ms,
                    )
                    if wait_ms > 0:
                        await page.wait_for_timeout(wait_ms)
                active_narration_id = None
                active_narration_start = None

            for step in steps[start_idx:]:
                nar_id = sb_to_narration_id.get(step.id) if tracker is not None else None
                if nar_id is not None and tracker is not None:
                    await _finish_active_narration()
                    clip = clips_by_step_id[nar_id]
                    active_narration_start = time.monotonic()
                    active_narration_id = nar_id
                    tracker.mark_step_start(nar_id, clip, title=narration_titles.get(nar_id))

                with log_context(run_id=storyboard.run_id, step_id=step.id):
                    try:
                        await self._execute_step(storyboard.run_id, page, step, output_dir, outcomes)
                    except Exception as exc:
                        redacted_err = self._vault.redact(str(exc))
                        outcomes.append(
                            ReplayStepOutcome(
                                step_id=step.id,
                                plan_step_id=step.plan_step_id,
                                order=step.order,
                                action=step.action,
                                success=False,
                                url_after=page.url,
                                error=redacted_err,
                            )
                        )
                        await self._emit(
                            "step.failed",
                            storyboard.run_id,
                            step.id,
                            {"phase": "replay", "error": redacted_err},
                        )
                        if step.critical:
                            failed_step = step
                            overall_error = redacted_err
                            break
                        logger.warning("Non-critical replay step %s failed: %s", step.id, redacted_err)

                if not narrated_on_chapters and nar_id is not None and failed_step is None:
                    await _finish_active_narration()

            if failed_step is None:
                await _finish_active_narration()
        finally:
            if screencast_active:
                with contextlib.suppress(Exception):
                    await page.screencast.stop()
            await context.close()

        produced_webm = str(webm_path) if record_video and webm_path.exists() else None
        produced_mp4: str | None = None
        produced_mp3: str | None = None
        produced_timestamps: str | None = None
        produced_srt: str | None = None

        if tracker is not None and tracker.audio_events:
            await asyncio.to_thread(tracker.export_timestamps_json, timestamps_path)
            produced_timestamps = str(timestamps_path)
            await asyncio.to_thread(tracker.export_srt, srt_path)
            produced_srt = str(srt_path)
            try:
                await asyncio.to_thread(export_timeline_audio, tracker.audio_events, mp3_path)
                if mp3_path.exists():
                    produced_mp3 = str(mp3_path)
            except (FFmpegMuxError, OSError) as exc:
                logger.warning("Failed to export standalone narration MP3: %s", exc)

        if produced_webm is not None:
            if tracker is not None and tracker.audio_events:
                try:
                    await asyncio.to_thread(mux_audio_with_video, webm_path, tracker.audio_events, mp4_path)
                    if mp4_path.exists():
                        produced_mp4 = str(mp4_path)
                except (FFmpegMuxError, OSError) as exc:
                    logger.warning("Failed to mux narration audio onto MP4; falling back to silent MP4: %s", exc)
            if produced_mp4 is None and (self._convert_mp4 or self._narrate):
                converted = await transcode_webm_to_mp4(webm_path, mp4_path)
                if converted is not None:
                    produced_mp4 = str(converted)

        result = ReplayResult(
            run_id=storyboard.run_id,
            success=failed_step is None and overall_error is None,
            video_webm_path=produced_webm,
            video_mp4_path=produced_mp4,
            audio_mp3_path=produced_mp3,
            timestamps_path=produced_timestamps,
            srt_path=produced_srt,
            report_path=str(report_path),
            outcomes=outcomes,
            failed_step=failed_step,
            error=overall_error,
        )
        report_path.write_text(
            self._vault.redact(result.model_dump_json(indent=2)),
            encoding="utf-8",
        )
        return result

    async def _execute_step(
        self,
        run_id: str,
        page: Page,
        step: StoryboardStep,
        output_dir: Path,
        outcomes: list[ReplayStepOutcome],
    ) -> None:
        validate_action_policy(
            step.action,
            description=step.description,
            confirmed=step.confirmed or step.action in {"goto", "chapter", "assert", "wait_for", "pause"},
        )

        if step.action == "chapter":
            await page.screencast.show_chapter(
                step.chapter_title or step.description,
                description=step.chapter_description,
                duration=min(1000, max(250, step.wait_after_ms)),
            )
            await page.wait_for_timeout(min(600, max(150, step.wait_after_ms)))
            outcomes.append(
                ReplayStepOutcome(
                    step_id=step.id,
                    plan_step_id=step.plan_step_id,
                    order=step.order,
                    action="chapter",
                    success=True,
                    url_after=page.url,
                )
            )
            return

        await self._emit(
            "step.started",
            run_id,
            step.id,
            {"order": step.order, "action": step.action, "phase": "replay"},
        )

        if step.action == "goto":
            target = validate_url_allowed(step.url or step.value or "", self._allowed_domains)
            await page.goto(target, wait_until="domcontentloaded", timeout=step.timeout_ms)
        elif step.action == "pause":
            await page.wait_for_timeout(max(100, step.wait_after_ms))
        elif step.action == "assert":
            if step.expected_url_contains and step.expected_url_contains not in page.url:
                await page.wait_for_url(f"**{step.expected_url_contains}**", timeout=step.timeout_ms)
            if step.expected_text:
                await page.get_by_text(step.expected_text).first.wait_for(
                    state="visible", timeout=step.timeout_ms
                )
            if step.locator is not None:
                await resolve_locator(page, step.locator).wait_for(
                    state="visible", timeout=step.timeout_ms
                )
        elif step.action == "scroll":
            if step.locator is not None:
                await resolve_locator(page, step.locator).scroll_into_view_if_needed(
                    timeout=step.timeout_ms
                )
            else:
                await page.mouse.wheel(0, 400)
        else:
            if step.locator is None:
                raise ValueError(f"Action {step.action!r} on step {step.id!r} requires a StructuredLocator.")
            loc = resolve_locator(page, step.locator)
            if step.action == "click":
                await loc.click(timeout=step.timeout_ms)
            elif step.action == "fill":
                raw_val = step.value or ""
                resolved_val = (
                    self._vault.resolve_text(raw_val)
                    if self._vault.contains_placeholder(raw_val)
                    else raw_val
                )
                await loc.fill(resolved_val, timeout=step.timeout_ms)
            elif step.action == "select":
                opt = step.value or ""
                try:
                    await loc.select_option(label=opt, timeout=step.timeout_ms)
                except Exception:
                    await loc.select_option(value=opt, timeout=step.timeout_ms)
            elif step.action == "press":
                await loc.press(step.value or "Enter", timeout=step.timeout_ms)
            elif step.action == "wait_for":
                await loc.wait_for(state="visible", timeout=step.timeout_ms)

        if step.wait_after_ms > 0:
            await page.wait_for_timeout(step.wait_after_ms)

        shot_path = output_dir / "replay_screenshots" / f"{step.order:03d}_{step.id}.png"
        await self._browser.capture_masked_screenshot(page, path=shot_path)

        outcomes.append(
            ReplayStepOutcome(
                step_id=step.id,
                plan_step_id=step.plan_step_id,
                order=step.order,
                action=step.action,
                success=True,
                url_after=page.url,
                screenshot_path=str(shot_path),
            )
        )
        await self._emit(
            "step.verified",
            run_id,
            step.id,
            {"phase": "replay", "action": step.action, "screenshot": str(shot_path)},
        )

    async def _emit(
        self,
        event_type: EventType,
        run_id: str,
        step_id: str | None,
        data: dict[str, Any],
    ) -> None:
        if self._on_event is None:
            return
        msg = SSEEventMessage(
            event=event_type,
            run_id=run_id,
            step_id=step_id,
            data=self._vault.redact_obj(data),
        )
        res = self._on_event(msg)
        if inspect.isawaitable(res):
            await res


async def transcode_webm_to_mp4(webm_path: Path, mp4_path: Path) -> Path | None:
    """Convert recorded `.webm` to `.mp4` using ffmpeg if installed on PATH."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not webm_path.exists():
        return None
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-i",
        str(webm_path),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(mp4_path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0 or not mp4_path.exists():
        logger.warning("ffmpeg conversion failed (rc=%s): %s", proc.returncode, stderr.decode("utf-8", errors="ignore")[:300])
        return None
    return mp4_path
