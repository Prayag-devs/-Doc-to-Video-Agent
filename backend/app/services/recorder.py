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
    concat_videos,
    export_timeline_audio,
    mux_audio_with_video,
    probe_video_duration_ms,
)
from playwright.async_api import Page
from pydantic import BaseModel, Field

from app.core.allowlist import validate_action_policy, validate_url_allowed
from app.core.logging import get_logger, log_context
from app.models.run import EventType, SSEEventMessage
from app.models.storyboard import Storyboard, StoryboardStep
from app.services.browser import (
    BrowserService,
    human_fill_input,
    human_move_and_highlight,
    resolve_locator,
    select_dropdown_option,
)
from app.services.narration import build_narration_steps
from app.services.secrets import SecretVault
from app.services.telemetry import wait_for_ui_ready

logger = get_logger("recorder")

EventSink = Callable[[SSEEventMessage], Awaitable[None] | None]
ControlCheck = Callable[[], Awaitable[None]]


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
        capture_screenshots: bool = False,
        normal_speed: bool = True,
        typing_delay_ms: int = 45,
        segment_by_chapter: bool = False,
        check_control: ControlCheck | None = None,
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
        self._capture_screenshots = capture_screenshots
        self._normal_speed = normal_speed
        self._typing_delay_ms = typing_delay_ms
        self._segment_by_chapter = segment_by_chapter
        self._check_control_fn = check_control

    async def _check_control(self) -> None:
        if self._check_control_fn is not None:
            await self._check_control_fn()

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
        in_memory_script: list[StoryboardStep] = list(steps)
        start_idx = 1 if (in_memory_script and in_memory_script[0].action == "goto") else 0
        normal_pace = bool(record_video and self._normal_speed)
        logger.info(
            "Loaded %d script steps into memory for Playwright execution (narrate=%s, normal_speed=%s)",
            len(in_memory_script),
            self._narrate,
            normal_pace,
        )

        tracker: AudioTimelineTracker | None = None
        clips_by_step_id: dict[int, AudioClip] = {}
        sb_to_narration_id: dict[str, int] = {}
        narration_titles: dict[int, str] = {}
        narrated_on_chapters = True

        if self._narrate and self._narration_engine is not None and record_video:
            narration_board = (
                storyboard.model_copy(update={"steps": in_memory_script[start_idx:]})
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
                    default_voice=self._tts_voice or "Kore",
                )
                sb_to_narration_id = prep.storyboard_to_narration_id
                narration_titles = {
                    int(item["step_id"]): str(item.get("title") or f"Step {item['step_id']}")
                    for item in prep.tracker_steps
                }
                narrated_on_chapters = prep.narrated_on_chapters

        segments = _split_chapter_segments(in_memory_script[start_idx:])
        if (
            self._segment_by_chapter
            and record_video
            and len(segments) >= 2
            and shutil.which("ffmpeg")
        ):
            return await self._replay_segmented(
                storyboard=storyboard,
                in_memory_script=in_memory_script,
                start_idx=start_idx,
                segments=segments,
                output_dir=output_dir,
                storage_state=storage_state,
                take_name=take_name,
                normal_pace=normal_pace,
                tracker=tracker,
                clips_by_step_id=clips_by_step_id,
                sb_to_narration_id=sb_to_narration_id,
                narration_titles=narration_titles,
                narrated_on_chapters=narrated_on_chapters,
            )

        context = await self._browser.new_context(
            storage_state=storage_state,  # type: ignore[arg-type]
            enable_cursor=normal_pace,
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
                first_step = in_memory_script[0]
                await self._execute_step(
                    storyboard.run_id,
                    page,
                    first_step,
                    output_dir,
                    outcomes,
                    normal_pace=False,
                )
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

            total_replay_steps = len(in_memory_script)
            completed_replay_steps = 1 if start_idx == 1 else 0

            for idx, step in enumerate(in_memory_script[start_idx:]):
                await self._check_control()
                prev_step = in_memory_script[start_idx + idx - 1] if (start_idx + idx) > 0 else None
                nar_id = sb_to_narration_id.get(step.id) if tracker is not None else None
                if nar_id is not None and tracker is not None:
                    await _finish_active_narration()
                    clip = clips_by_step_id[nar_id]
                    active_narration_start = time.monotonic()
                    active_narration_id = nar_id
                    tracker.mark_step_start(nar_id, clip, title=narration_titles.get(nar_id))

                step_ok = await self._run_step_guarded(
                    run_id=storyboard.run_id,
                    page=page,
                    step=step,
                    output_dir=output_dir,
                    outcomes=outcomes,
                    normal_pace=normal_pace,
                    total_steps=total_replay_steps,
                    completed_steps=completed_replay_steps,
                    prev_step=prev_step,
                )
                completed_replay_steps += 1
                if not step_ok:
                    if step.critical:
                        failed_step = step
                        overall_error = outcomes[-1].error if outcomes else "Step failed"
                        break
                    logger.warning(
                        "Non-critical replay step %s failed: %s",
                        step.id,
                        outcomes[-1].error if outcomes else "unknown error",
                    )

                if not narrated_on_chapters and nar_id is not None and failed_step is None:
                    await _finish_active_narration()

            if failed_step is None:
                await _finish_active_narration()
                if normal_pace:
                    await page.wait_for_timeout(700)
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

        if failed_step is None and tracker is not None and tracker.audio_events:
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

        if failed_step is None and produced_webm is not None:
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

    async def _run_step_guarded(
        self,
        *,
        run_id: str,
        page: Page,
        step: StoryboardStep,
        output_dir: Path,
        outcomes: list[ReplayStepOutcome],
        normal_pace: bool,
        total_steps: int,
        completed_steps: int,
        segment_idx: int | None = None,
        prev_step: StoryboardStep | None = None,
    ) -> bool:
        """Execute a single StoryboardStep under a bounded watchdog timeout and emit progress/error events."""
        typing_overhead_s = (
            len(step.value or "") * (self._typing_delay_ms / 1000.0)
            if step.action == "fill" and step.input_mode == "human_type"
            else 0.0
        )
        watchdog_s = max(18.0, (step.timeout_ms / 1000.0) + (step.wait_after_ms / 1000.0) + typing_overhead_s + 10.0)
        with log_context(run_id=run_id, step_id=step.id):
            try:
                await asyncio.wait_for(
                    self._execute_step(
                        run_id,
                        page,
                        step,
                        output_dir,
                        outcomes,
                        normal_pace=normal_pace,
                        total_steps=total_steps,
                        completed_steps=completed_steps,
                        prev_step=prev_step,
                    ),
                    timeout=watchdog_s,
                )
                return True
            except TimeoutError:
                err_msg = f"Step timed out after {watchdog_s:.0f}s ({step.description or step.action})"
            except Exception as exc:
                err_msg = self._vault.redact(str(exc).strip() or type(exc).__name__)

            outcomes.append(
                ReplayStepOutcome(
                    step_id=step.id,
                    plan_step_id=step.plan_step_id,
                    order=step.order,
                    action=step.action,
                    success=False,
                    url_after=page.url,
                    error=err_msg,
                )
            )
            fail_payload: dict[str, Any] = {
                "phase": "replay",
                "order": step.order,
                "title": step.description or step.chapter_title or step.id,
                "action": step.action,
                "error": err_msg,
                "critical": step.critical,
                "total_steps": total_steps,
                "completed_steps": completed_steps + 1,
            }
            if segment_idx is not None:
                fail_payload["segment"] = segment_idx
            await self._emit("step.failed", run_id, step.id, fail_payload)
            return False

    async def _execute_step(
        self,
        run_id: str,
        page: Page,
        step: StoryboardStep,
        output_dir: Path,
        outcomes: list[ReplayStepOutcome],
        *,
        normal_pace: bool = False,
        total_steps: int | None = None,
        completed_steps: int | None = None,
        prev_step: StoryboardStep | None = None,
    ) -> None:
        validate_action_policy(
            step.action,
            description=step.description,
            confirmed=step.confirmed or step.action in {"goto", "chapter", "assert", "wait_for", "pause"},
        )

        if step.action == "chapter":
            chap_dur = max(950, min(1800, step.wait_after_ms * 2)) if normal_pace else min(1000, max(250, step.wait_after_ms))
            await page.screencast.show_chapter(
                step.chapter_title or step.description,
                description=step.chapter_description,
                duration=chap_dur,
            )
            chap_wait = max(800, step.wait_after_ms) if normal_pace else min(600, max(150, step.wait_after_ms))
            await page.wait_for_timeout(chap_wait)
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
            await self._emit(
                "step.verified",
                run_id,
                step.id,
                {
                    "phase": "replay",
                    "order": step.order,
                    "title": step.chapter_title or step.description,
                    "action": "chapter",
                    "total_steps": total_steps,
                    "completed_steps": (completed_steps + 1) if completed_steps is not None else None,
                },
            )
            return

        await self._emit(
            "step.started",
            run_id,
            step.id,
            {
                "order": step.order,
                "title": step.description or step.action,
                "action": step.action,
                "phase": "replay",
                "total_steps": total_steps,
                "completed_steps": completed_steps,
            },
        )

        post_wait_ms = step.wait_after_ms
        if step.action == "goto":
            target = validate_url_allowed(step.url or step.value or "", self._allowed_domains)
            await page.goto(target, wait_until="domcontentloaded", timeout=step.timeout_ms)
            if normal_pace:
                post_wait_ms = max(1100, step.wait_after_ms)
        elif step.action == "pause":
            await page.wait_for_timeout(max(500 if normal_pace else 100, step.wait_after_ms))
            post_wait_ms = 0
        elif step.action in {"assert", "wait_for"}:
            with contextlib.suppress(Exception):
                await page.wait_for_load_state("domcontentloaded", timeout=step.timeout_ms)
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
            elif step.action == "wait_for" and not step.expected_text and not step.expected_url_contains:
                await page.wait_for_timeout(max(800 if normal_pace else 600, step.wait_after_ms))
            if normal_pace:
                post_wait_ms = max(650, step.wait_after_ms)
        elif step.action == "scroll":
            if step.locator is not None:
                await resolve_locator(page, step.locator).scroll_into_view_if_needed(
                    timeout=step.timeout_ms
                )
            else:
                await page.mouse.wheel(0, 400)
            if normal_pace:
                post_wait_ms = max(700, step.wait_after_ms)
        else:
            if step.locator is None:
                raise ValueError(f"Action {step.action!r} on step {step.id!r} requires a StructuredLocator.")
            loc = resolve_locator(page, step.locator)
            if step.action == "click":
                await wait_for_ui_ready(page, max_wait_ms=2_500)
                with contextlib.suppress(Exception):
                    await loc.scroll_into_view_if_needed(timeout=1_500)
                await _wait_visible_or_retoggle_parent(page, loc, timeout_ms=step.timeout_ms, prev_step=prev_step)
                already_expanded = False
                if _is_open_toggle_step(step):
                    with contextlib.suppress(Exception):
                        already_expanded = (await loc.first.get_attribute("aria-expanded")) == "true"
                if normal_pace:
                    await human_move_and_highlight(page, loc, highlight=True, ripple=True, move_pause_ms=240)
                if not already_expanded:
                    await loc.click(timeout=step.timeout_ms)
                if normal_pace:
                    post_wait_ms = max(950, step.wait_after_ms)
            elif step.action == "fill":
                await wait_for_ui_ready(page, max_wait_ms=2_500)
                raw_val = step.value or ""
                if self._vault.contains_placeholder(raw_val):
                    try:
                        resolved_val = self._vault.resolve_text(raw_val)
                    except KeyError as exc:
                        raise ValueError(
                            f"Missing credential in Credentials Vault: {exc.args[0]}"
                        ) from exc
                else:
                    resolved_val = raw_val
                effective_delay = 0 if step.input_mode == "fill_at_once" else self._typing_delay_ms
                if normal_pace:
                    await loc.wait_for(state="visible", timeout=step.timeout_ms)
                    await human_move_and_highlight(page, loc, highlight=True, ripple=True, move_pause_ms=220)
                    await human_fill_input(
                        page,
                        loc,
                        resolved_val,
                        char_delay_ms=effective_delay,
                        timeout_ms=step.timeout_ms,
                    )
                    post_wait_ms = max(850 if effective_delay > 0 else 500, step.wait_after_ms)
                else:
                    await loc.fill(resolved_val, timeout=step.timeout_ms)
            elif step.action == "select":
                await wait_for_ui_ready(page, max_wait_ms=2_500)
                opt = step.value or ""
                with contextlib.suppress(Exception):
                    await loc.scroll_into_view_if_needed(timeout=1_500)
                await loc.wait_for(state="visible", timeout=step.timeout_ms)
                if normal_pace:
                    await human_move_and_highlight(page, loc, highlight=True, ripple=True, move_pause_ms=220)
                await select_dropdown_option(loc, opt, timeout_ms=step.timeout_ms)
                if normal_pace:
                    post_wait_ms = max(900, step.wait_after_ms)
            elif step.action == "press":
                press_key = step.value or "Enter"
                is_dismiss_escape = press_key.lower() in {"escape", "esc"} or any(
                    kw in (step.description or "").lower()
                    for kw in ("close", "dismiss", "picker", "dropdown", "popover")
                )
                is_nav_key = press_key in {"PageDown", "PageUp", "Home", "End", "ControlOrMeta+Home", "ControlOrMeta+End"}
                if is_dismiss_escape:
                    await page.keyboard.press(press_key)
                else:
                    try:
                        await loc.wait_for(state="visible", timeout=min(step.timeout_ms, 2_500 if is_nav_key else step.timeout_ms))
                        if normal_pace:
                            await human_move_and_highlight(page, loc, highlight=True, ripple=False, move_pause_ms=160)
                        await loc.press(press_key, timeout=step.timeout_ms)
                    except Exception:
                        if not is_nav_key:
                            raise
                        await page.keyboard.press(press_key)
                if normal_pace:
                    post_wait_ms = max(850, step.wait_after_ms)
            elif step.action == "wait_for":
                await loc.wait_for(state="visible", timeout=step.timeout_ms)

        if post_wait_ms > 0:
            await page.wait_for_timeout(post_wait_ms)

        shot_path: str | None = None
        if self._capture_screenshots:
            png_path = output_dir / "replay_screenshots" / f"{step.order:03d}_{step.id}.png"
            await self._browser.capture_masked_screenshot(page, path=png_path)
            shot_path = str(png_path)

        outcomes.append(
            ReplayStepOutcome(
                step_id=step.id,
                plan_step_id=step.plan_step_id,
                order=step.order,
                action=step.action,
                success=True,
                url_after=page.url,
                screenshot_path=shot_path,
            )
        )
        verified_payload: dict[str, Any] = {
            "phase": "replay",
            "order": step.order,
            "title": step.description or step.action,
            "action": step.action,
            "total_steps": total_steps,
            "completed_steps": (completed_steps + 1) if completed_steps is not None else None,
        }
        if shot_path is not None:
            verified_payload["screenshot"] = shot_path
        await self._emit(
            "step.verified",
            run_id,
            step.id,
            verified_payload,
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

    async def _replay_segmented(
        self,
        *,
        storyboard: Storyboard,
        in_memory_script: list[StoryboardStep],
        start_idx: int,
        segments: list[list[StoryboardStep]],
        output_dir: Path,
        storage_state: dict[str, Any] | None,
        take_name: str,
        normal_pace: bool,
        tracker: AudioTimelineTracker | None,
        clips_by_step_id: dict[int, AudioClip],
        sb_to_narration_id: dict[str, int],
        narration_titles: dict[int, str],
        narrated_on_chapters: bool,
    ) -> ReplayResult:
        """Record long multi-chapter workflows as chapter segments and stitch cleanly via FFmpeg."""
        webm_path = output_dir / f"{take_name}.webm"
        mp4_path = output_dir / f"{take_name}.mp4"
        mp3_path = output_dir / f"{take_name}_narration.mp3"
        timestamps_path = output_dir / f"{take_name}_timestamps.json"
        srt_path = output_dir / f"{take_name}_subtitles.srt"
        report_path = output_dir / f"{take_name}_report.json"
        seg_dir = output_dir / f"{take_name}_segments"
        seg_dir.mkdir(parents=True, exist_ok=True)

        outcomes: list[ReplayStepOutcome] = []
        failed_step: StoryboardStep | None = None
        overall_error: str | None = None
        segment_paths: list[Path] = []

        active_storage = storage_state
        current_url = (
            in_memory_script[0].url or in_memory_script[0].value or storyboard.target_url
            if start_idx == 1
            else storyboard.target_url
        )
        cumulative_offset_ms = 0

        if tracker is not None:
            tracker.audio_events.clear()
            tracker.timeline_events.clear()

        total_replay_steps = len(in_memory_script)
        completed_replay_steps = 1 if start_idx == 1 else 0

        context = await self._browser.new_context(
            storage_state=active_storage,  # type: ignore[arg-type]
            enable_cursor=normal_pace,
        )
        try:
            page = await context.new_page()
            await self._browser.register_popup_handlers(page)
            if start_idx == 1:
                await self._execute_step(
                    storyboard.run_id,
                    page,
                    in_memory_script[0],
                    output_dir,
                    outcomes,
                    normal_pace=False,
                )
            else:
                target = validate_url_allowed(current_url, self._allowed_domains)
                await page.goto(target, wait_until="domcontentloaded")
                await page.wait_for_timeout(150)

            for seg_idx, seg_steps in enumerate(segments, start=1):
                seg_webm = seg_dir / f"seg_{seg_idx:03d}.webm"
                screencast_active = False
                seg_wall_start = time.monotonic()
                try:
                    await page.screencast.start(
                        path=seg_webm,
                        size={"width": storyboard.viewport_width, "height": storyboard.viewport_height},
                        fps=self._fps,
                        quality=self._quality,
                    )
                    screencast_active = True
                    seg_wall_start = time.monotonic()
                    if tracker is not None:
                        tracker.start_clock(offset_ms=cumulative_offset_ms, clear_existing=False)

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

                    async def _finish_seg_narration(target_page: Page = page) -> None:
                        nonlocal active_narration_id, active_narration_start
                        if active_narration_id is not None and active_narration_start is not None and tracker is not None:
                            clip = clips_by_step_id[active_narration_id]
                            wait_ms = tracker.calculate_post_action_wait_ms(
                                active_narration_start,
                                clip.duration_ms,
                            )
                            if wait_ms > 0:
                                await target_page.wait_for_timeout(wait_ms)
                        active_narration_id = None
                        active_narration_start = None

                    for step_idx_seg, step in enumerate(seg_steps):
                        await self._check_control()
                        prev_seg_step = seg_steps[step_idx_seg - 1] if step_idx_seg > 0 else None
                        nar_id = sb_to_narration_id.get(step.id) if tracker is not None else None
                        if nar_id is not None and tracker is not None:
                            await _finish_seg_narration()
                            clip = clips_by_step_id[nar_id]
                            active_narration_start = time.monotonic()
                            active_narration_id = nar_id
                            tracker.mark_step_start(nar_id, clip, title=narration_titles.get(nar_id))

                        step_ok = await self._run_step_guarded(
                            run_id=storyboard.run_id,
                            page=page,
                            step=step,
                            output_dir=output_dir,
                            outcomes=outcomes,
                            normal_pace=normal_pace,
                            total_steps=total_replay_steps,
                            completed_steps=completed_replay_steps,
                            segment_idx=seg_idx,
                            prev_step=prev_seg_step,
                        )
                        completed_replay_steps += 1
                        if not step_ok and step.critical:
                            failed_step = step
                            overall_error = outcomes[-1].error if outcomes else "Step failed"
                            break

                        if not narrated_on_chapters and nar_id is not None and failed_step is None:
                            await _finish_seg_narration()

                    if failed_step is None:
                        await _finish_seg_narration()
                        if normal_pace:
                            await page.wait_for_timeout(500)
                finally:
                    if screencast_active:
                        with contextlib.suppress(Exception):
                            await page.screencast.stop()

                wall_elapsed_ms = int((time.monotonic() - seg_wall_start) * 1000.0)
                if seg_webm.exists():
                    segment_paths.append(seg_webm)
                    probed = await asyncio.to_thread(probe_video_duration_ms, seg_webm)
                    cumulative_offset_ms += probed if probed is not None else wall_elapsed_ms

                if failed_step is not None:
                    break

                chap_title = next((s.chapter_title for s in seg_steps if s.action == "chapter"), f"Segment {seg_idx}")
                await self._emit(
                    "chapter.completed",
                    storyboard.run_id,
                    None,
                    {"segment": seg_idx, "total_segments": len(segments), "chapter_title": chap_title},
                )
        finally:
            await context.close()

        produced_webm: str | None = None
        produced_mp4: str | None = None
        produced_mp3: str | None = None
        produced_timestamps: str | None = None
        produced_srt: str | None = None

        if failed_step is None and segment_paths:
            # Concatenate segments into stitched MP4 (and keep primary WebM if single segment or requested)
            try:
                if len(segment_paths) == 1:
                    shutil.copy2(segment_paths[0], webm_path)
                    produced_webm = str(webm_path)
                else:
                    await asyncio.to_thread(concat_videos, segment_paths, webm_path)
                    if webm_path.exists():
                        produced_webm = str(webm_path)
            except Exception as exc:
                logger.warning("Failed to stitch WebM segments (%s); trying direct MP4 concat.", exc)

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

            if self._convert_mp4 or self._narrate or produced_webm is None:
                silent_mp4 = output_dir / f"{take_name}_silent.mp4"
                try:
                    await asyncio.to_thread(concat_videos, segment_paths, silent_mp4)
                    if tracker is not None and tracker.audio_events and silent_mp4.exists():
                        await asyncio.to_thread(mux_audio_with_video, silent_mp4, tracker.audio_events, mp4_path)
                    elif silent_mp4.exists():
                        shutil.move(str(silent_mp4), str(mp4_path))
                    if mp4_path.exists():
                        produced_mp4 = str(mp4_path)
                except (FFmpegMuxError, OSError) as exc:
                    logger.warning("Failed to build stitched MP4: %s", exc)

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


def _is_open_toggle_step(step: StoryboardStep) -> bool:
    desc = f"{step.description} {step.chapter_title or ''}".lower()
    if any(k in desc for k in ("close", "collapse", "hide", "save", "submit", "cancel")):
        return False
    return any(k in desc for k in ("open", "expand", "masters", "operations", "sidebar", "menu"))


async def _wait_visible_or_retoggle_parent(
    page: Page,
    loc: Any,
    *,
    timeout_ms: int,
    prev_step: StoryboardStep | None,
) -> None:
    try:
        await loc.wait_for(state="visible", timeout=timeout_ms)
    except Exception:
        if prev_step is not None and prev_step.action == "click" and prev_step.locator is not None:
            parent_loc = resolve_locator(page, prev_step.locator)
            with contextlib.suppress(Exception):
                if await parent_loc.first.is_visible():
                    await parent_loc.first.click(timeout=3_000)
                    await wait_for_ui_ready(page, max_wait_ms=1_500)
                    await loc.wait_for(state="visible", timeout=min(timeout_ms, 4_000))
                    return
        raise


def _split_chapter_segments(steps: list[StoryboardStep]) -> list[list[StoryboardStep]]:
    """Group storyboard steps into segments only at genuine chapter boundaries."""
    if not steps:
        return []
    segments: list[list[StoryboardStep]] = []
    current: list[StoryboardStep] = []
    active_chapter_key: str | None = None
    for step in steps:
        if step.action == "chapter":
            chap_key = step.chapter_id or (step.chapter_title or step.description or "").strip().lower() or None
            if current and chap_key != active_chapter_key:
                segments.append(current)
                current = [step]
            else:
                current.append(step)
            active_chapter_key = chap_key
        else:
            current.append(step)
    if current:
        segments.append(current)
    return segments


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
