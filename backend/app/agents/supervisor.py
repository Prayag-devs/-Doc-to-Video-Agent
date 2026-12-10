"""Deterministic Supervisor state machine orchestrating Explore -> Compile -> Replay -> Repair."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gemini_audio_pipeline import TTSEngine
from pydantic import BaseModel, Field

from app.agents.explorer import ExplorerAgent, HandoffRequiredError, ReplanRequiredError
from app.agents.fallback import VisionFallback
from app.agents.planner import Planner, _generate_test_value_for_step
from app.agents.repair import RepairError, RepairService
from app.core.allowlist import (
    PolicyViolationError,
    is_irreversible_description,
    validate_action_policy,
    validate_url_allowed,
)
from app.core.budgets import BudgetExceededError, Budgets, BudgetTracker
from app.core.logging import get_logger, log_context
from app.core.thresholds import Thresholds
from app.models.plan import Plan, PlanStep
from app.models.run import HandoffInfo, HandoffResumeRequest, RunStatus, SSEEventMessage
from app.models.storyboard import ExplorationTrace, Storyboard
from app.services.browser import (
    BrowserService,
    extract_empty_required_modal_fields,
    extract_visible_page_alerts,
)
from app.services.compiler import StoryboardCompiler
from app.services.decision_client import DecisionClient
from app.services.recorder import ReplayRecorder, ReplayResult
from app.services.secrets import SecretVault

logger = get_logger("supervisor")

EventSink = Callable[[SSEEventMessage], Awaitable[None] | None]
StatusSink = Callable[[RunStatus, HandoffInfo | None], Awaitable[None] | None]
HandoffWaiter = Callable[[HandoffInfo], Awaitable[HandoffResumeRequest | None]]


_SECRET_PLACEHOLDER_RE = re.compile(r"\{\{secret:([a-zA-Z0-9_.-]+)\}\}")
_MISSING_CRED_RE = re.compile(r"Secret key ['\"]([a-zA-Z0-9_.-]+)['\"]|Missing credential[^:]*:\s*([a-zA-Z0-9_.-]+)$")


def _extract_secret_key(reason: str, input_value: str | None) -> str | None:
    if input_value:
        ph_match = _SECRET_PLACEHOLDER_RE.search(input_value)
        if ph_match:
            return ph_match.group(1)
    cred_match = _MISSING_CRED_RE.search(reason)
    if cred_match:
        return cred_match.group(1) or cred_match.group(2)
    return None


class RunCancelledError(RuntimeError):
    """Raised when a run is explicitly cancelled while executing or waiting."""


class SupervisorOutcome(BaseModel):
    """Final deterministic summary produced by the Supervisor."""

    run_id: str
    status: RunStatus
    plan: Plan
    trace: ExplorationTrace | None = None
    storyboard: Storyboard | None = None
    replay: ReplayResult | None = None
    retakes: int = 0
    error: str | None = None
    events_emitted: int = 0
    warnings: list[str] = Field(default_factory=list)


def _handoff_instructions_for_step(step: PlanStep | None, reason: str) -> str:
    """Return clear user-facing handoff instructions tailored to whether input is expected."""
    needs_input = (
        step is not None
        and (step.action_hint in {"fill", "select", "press"} or bool(step.input_value))
    ) or any(
        tok in reason.lower()
        for tok in ("missing", "credential", "secret", "required", "2fa", "otp", "captcha")
    )
    if needs_input:
        return (
            "Provide the missing input or instruction for the agent below and click 'Retry Step', "
            "or click 'Resume Run' to skip this step."
        )
    return (
        "No typed value is needed for this step. Click 'Resolve with AI' to adapt and recover "
        "from the current screen, click 'Resume Run' to continue past it, or enter an optional agent instruction."
    )


class Supervisor:
    """Code-driven state machine managing policy, budgets, pause/resume, and repair retakes."""

    def __init__(
        self,
        *,
        browser: BrowserService,
        decision_client: DecisionClient,
        vault: SecretVault,
        thresholds: Thresholds,
        allowed_domains: Sequence[str],
        budgets: Budgets | None = None,
        fallback: VisionFallback | None = None,
        fps: int = 30,
        convert_mp4: bool = False,
        narrate: bool = False,
        narration_engine: TTSEngine | None = None,
        narration_overrides: Mapping[str, str] | None = None,
        tts_voice: str | None = None,
        tts_style: str | None = None,
        capture_screenshots: bool = False,
        normal_speed: bool = True,
        use_vision_fallback: bool = False,
        on_event: EventSink | None = None,
        on_status: StatusSink | None = None,
        wait_for_handoff: HandoffWaiter | None = None,
        cancel_event: asyncio.Event | None = None,
        pause_event: asyncio.Event | None = None,
        planner: Planner | None = None,
        adaptive_replan: bool = False,
        slow_threshold_ms: int = 1500,
        segment_by_chapter: bool | None = None,
    ) -> None:
        self._browser = browser
        self._decision_client = decision_client
        self._vault = vault
        self._thresholds = thresholds
        self._allowed_domains = list(allowed_domains)
        self._budgets_cfg = budgets or Budgets()
        self._fallback = fallback
        self._fps = fps
        self._convert_mp4 = convert_mp4
        self._narrate = narrate
        self._narration_engine = narration_engine
        self._narration_overrides = dict(narration_overrides or {})
        self._tts_voice = tts_voice
        self._tts_style = tts_style
        self._capture_screenshots = capture_screenshots
        self._normal_speed = normal_speed
        self._use_vision_fallback = use_vision_fallback
        self._on_event = on_event
        self._on_status = on_status
        self._wait_for_handoff = wait_for_handoff
        self._cancel_event = cancel_event or asyncio.Event()
        self._pause_event = pause_event
        self._planner = planner
        self._adaptive_replan = adaptive_replan
        self._slow_threshold_ms = slow_threshold_ms
        self._segment_by_chapter = segment_by_chapter
        self._event_count = 0

    async def execute(
        self,
        *,
        run_id: str,
        plan: Plan,
        artifact_dir: Path,
        login_url: str | None = None,
        precompiled_storyboard: Storyboard | None = None,
        storage_state: dict[str, Any] | None = None,
    ) -> SupervisorOutcome:
        """Run the full Explore -> Compile -> Replay (+ Repair retake) state machine."""
        tracker = BudgetTracker(budgets=self._budgets_cfg)
        warnings: list[str] = []

        with log_context(run_id=run_id):
            trace: ExplorationTrace | None = None
            storyboard = precompiled_storyboard
            try:
                validate_url_allowed(plan.target_url, self._allowed_domains)
                await self._check_cancelled()

                # Pre-check irreversible steps before spending exploration budget
                plan = await self._ensure_irreversible_confirmations(run_id, plan)

                # Off-camera login only if auth is required AND walkthrough doesn't already perform login in initial steps
                active_storage = storage_state
                has_inline_login = any(
                    s.action_hint == "fill" and s.input_value and "{{secret:" in s.input_value
                    for s in plan.steps[:5]
                )
                if (
                    plan.requires_auth
                    and active_storage is None
                    and not has_inline_login
                    and (self._vault.has("username") or self._vault.has("password"))
                ):
                    auth_url = validate_url_allowed(login_url or plan.target_url, self._allowed_domains)
                    raw_state = await self._browser.login_off_camera(
                        login_url=auth_url,
                        vault=self._vault,
                    )
                    active_storage = dict(raw_state)

                explorer = ExplorerAgent(
                    browser=self._browser,
                    decision_client=self._decision_client,
                    thresholds=self._thresholds,
                    allowed_domains=self._allowed_domains,
                    vault=self._vault,
                    fallback=self._fallback,
                    budgets=tracker,
                    artifact_dir=artifact_dir,
                    on_event=self._forward_event,
                    capture_screenshots=self._capture_screenshots,
                    use_vision_fallback=self._use_vision_fallback,
                    slow_threshold_ms=self._slow_threshold_ms,
                    adaptive_replan=bool(self._adaptive_replan and self._planner is not None),
                    check_control=self._check_control,
                )

                if storyboard is None:
                    await self._set_status(run_id, RunStatus.EXPLORING)
                    plan, trace = await self._run_explore_with_handoff(
                        run_id=run_id,
                        explorer=explorer,
                        plan=plan,
                        storage_state=active_storage,
                        tracker=tracker,
                        artifact_dir=artifact_dir,
                    )
                    await self._check_cancelled()
                    await self._set_status(run_id, RunStatus.COMPILING)
                    storyboard = StoryboardCompiler(
                        viewport_width=self._browser.viewport_width,
                        viewport_height=self._browser.viewport_height,
                    ).compile(trace=trace, plan=plan, vault=self._vault)

                sb_path = artifact_dir / "storyboard.json"
                sb_path.parent.mkdir(parents=True, exist_ok=True)
                sb_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")

                should_segment = (
                    self._segment_by_chapter
                    if self._segment_by_chapter is not None
                    else (plan.workflow_scope == "whole_app" or len(storyboard.steps) > 45)
                )

                recorder = ReplayRecorder(
                    browser=self._browser,
                    vault=self._vault,
                    allowed_domains=self._allowed_domains,
                    fps=self._fps,
                    convert_mp4=self._convert_mp4,
                    narrate=self._narrate,
                    narration_engine=self._narration_engine,
                    narration_overrides=self._narration_overrides,
                    tts_voice=self._tts_voice,
                    tts_style=self._tts_style,
                    capture_screenshots=self._capture_screenshots,
                    normal_speed=self._normal_speed,
                    on_event=self._forward_event,
                    segment_by_chapter=should_segment,
                    check_control=self._check_control,
                )
                repairer = RepairService(
                    browser=self._browser,
                    explorer=explorer,
                    vault=self._vault,
                    allowed_domains=self._allowed_domains,
                )

                replay_result: ReplayResult | None = None
                take_idx = 0
                while True:
                    await self._check_cancelled()
                    tracker.check_time()
                    await self._set_status(run_id, RunStatus.RECORDING)
                    replay_result = await recorder.replay(
                        storyboard=storyboard,
                        output_dir=artifact_dir,
                        storage_state=active_storage,
                        record_video=True,
                        take_name=f"take_{take_idx}",
                    )
                    if replay_result.success:
                        break

                    # Critical failure -> repair + retake within budget
                    if replay_result.failed_step is None:
                        raise RuntimeError(replay_result.error or "Replay failed without failed_step")

                    tracker.record_retake()
                    take_idx += 1
                    # Replay repair is already bounded by max_retakes; clear explore attempts for this step.
                    if replay_result.failed_step.plan_step_id is not None:
                        tracker.step_attempts.pop(replay_result.failed_step.plan_step_id, None)
                    await self._set_status(run_id, RunStatus.REPAIRING)
                    storyboard = await repairer.repair_failed_step(
                        run_id=run_id,
                        plan=plan,
                        storyboard=storyboard,
                        failed_step=replay_result.failed_step,
                        storage_state=active_storage,
                    )
                    sb_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")

                # Collect non-critical step warnings if any
                for outcome in replay_result.outcomes:
                    if not outcome.success:
                        warnings.append(
                            f"Non-critical step {outcome.step_id} failed: {outcome.error or 'unknown error'}"
                        )

                await self._set_status(run_id, RunStatus.COMPLETED)
                await self._forward_event(
                    SSEEventMessage(
                        event="run.completed",
                        run_id=run_id,
                        data={
                            "retakes": tracker.retakes,
                            "video_webm": replay_result.video_webm_path,
                            "video_mp4": replay_result.video_mp4_path,
                            "audio_mp3": replay_result.audio_mp3_path,
                            "timestamps": replay_result.timestamps_path,
                            "srt": replay_result.srt_path,
                        },
                    )
                )
                return SupervisorOutcome(
                    run_id=run_id,
                    status=RunStatus.COMPLETED,
                    plan=plan,
                    trace=trace,
                    storyboard=storyboard,
                    replay=replay_result,
                    retakes=tracker.retakes,
                    events_emitted=self._event_count,
                    warnings=warnings,
                )

            except asyncio.CancelledError:
                if not self._cancel_event.is_set():
                    raise
                await self._set_status(run_id, RunStatus.CANCELLED)
                await self._forward_event(
                    SSEEventMessage(event="run.failed", run_id=run_id, data={"reason": "Run cancelled by user.", "cancelled": True})
                )
                return SupervisorOutcome(
                    run_id=run_id,
                    status=RunStatus.CANCELLED,
                    plan=plan,
                    trace=trace,
                    storyboard=storyboard,
                    retakes=tracker.retakes,
                    error="Run cancelled by user.",
                    events_emitted=self._event_count,
                )
            except RunCancelledError as exc:
                await self._set_status(run_id, RunStatus.CANCELLED)
                await self._forward_event(
                    SSEEventMessage(event="run.failed", run_id=run_id, data={"reason": str(exc), "cancelled": True})
                )
                return SupervisorOutcome(
                    run_id=run_id,
                    status=RunStatus.CANCELLED,
                    plan=plan,
                    trace=trace,
                    storyboard=storyboard,
                    retakes=tracker.retakes,
                    error=str(exc),
                    events_emitted=self._event_count,
                )
            except (PolicyViolationError, BudgetExceededError, RepairError, HandoffRequiredError, Exception) as exc:
                redacted = self._vault.redact(str(exc))
                await self._set_status(run_id, RunStatus.FAILED)
                await self._forward_event(
                    SSEEventMessage(event="run.failed", run_id=run_id, data={"error": redacted})
                )
                return SupervisorOutcome(
                    run_id=run_id,
                    status=RunStatus.FAILED,
                    plan=plan,
                    trace=trace,
                    storyboard=storyboard,
                    retakes=tracker.retakes,
                    error=redacted,
                    events_emitted=self._event_count,
                )

    async def _ensure_irreversible_confirmations(self, run_id: str, plan: Plan) -> Plan:
        updated_steps = list(plan.steps)
        for idx, step in enumerate(updated_steps):
            desc = f"{step.title} {step.intent} {step.target_description}"
            validate_action_policy(step.action_hint, description=desc, confirmed=True)
            if is_irreversible_description(desc) and not step.confirmed:
                if self._wait_for_handoff is None:
                    raise PolicyViolationError(
                        f"Irreversible step {step.id!r} ({step.title}) requires confirmation."
                    )
                info = HandoffInfo(
                    reason=f"Irreversible action '{step.title}' requires explicit confirmation.",
                    step_id=step.id,
                    instructions="Confirm the irreversible step and resume the run.",
                )
                await self._set_status(run_id, RunStatus.WAITING_HANDOFF, info)
                await self._forward_event(
                    SSEEventMessage(
                        event="handoff.required",
                        run_id=run_id,
                        step_id=step.id,
                        data={"reason": info.reason},
                    )
                )
                resume_req = await self._wait_for_handoff(info)
                await self._check_cancelled()
                if resume_req is None or (
                    resume_req.confirm_step_ids and step.id not in resume_req.confirm_step_ids
                ):
                    raise PolicyViolationError(f"Irreversible step {step.id!r} was not confirmed.")
                updated_steps[idx] = step.model_copy(update={"confirmed": True})
        return plan.model_copy(update={"steps": updated_steps})

    async def _run_explore_with_handoff(
        self,
        *,
        run_id: str,
        explorer: ExplorerAgent,
        plan: Plan,
        storage_state: dict[str, Any] | None,
        tracker: BudgetTracker,
        artifact_dir: Path,
    ) -> tuple[Plan, ExplorationTrace]:
        collected_steps = []
        active_plan = plan
        active_storage = storage_state
        resume_url: str | None = None
        next_idx = 0
        # Keep one live BrowserContext/Page across replans & handoffs so sessionStorage/modals/inputs survive.
        session_context = await self._browser.new_context(
            storage_state=active_storage  # type: ignore[arg-type]
        )
        try:
            session_page = await session_context.new_page()
            await self._browser.register_popup_handlers(session_page)
            initial_url = validate_url_allowed(active_plan.target_url, self._allowed_domains)
            await session_page.goto(initial_url, wait_until="domcontentloaded")
            await session_page.wait_for_timeout(150)

            while next_idx < len(active_plan.steps):
                await self._check_cancelled()
                try:
                    partial = await explorer.explore_plan(
                        run_id=run_id,
                        plan=active_plan,
                        storage_state=active_storage,
                        start_step_index=next_idx,
                        start_url=resume_url,
                        existing_page=session_page,
                    )
                    collected_steps.extend(partial.steps)
                    break
                except ReplanRequiredError as exc:
                    if exc.completed_steps:
                        collected_steps.extend(exc.completed_steps)
                    if exc.storage_state is not None:
                        active_storage = exc.storage_state
                    if exc.current_url:
                        resume_url = exc.current_url

                    failed_idx = next_idx
                    for i, s in enumerate(active_plan.steps):
                        if s.id == exc.step_id:
                            failed_idx = i
                            break

                    adapted = False
                    if self._planner is not None:
                        try:
                            tracker.record_replan()
                            page_alert = await extract_visible_page_alerts(session_page) or ""
                            combined_err = f"{exc.reason} {page_alert}".strip()
                            empty_req_fields = await extract_empty_required_modal_fields(
                                session_page, alert_text=combined_err
                            )
                            replan_reason = combined_err
                            if empty_req_fields:
                                replan_reason = (
                                    f"{combined_err} | EMPTY OR INVALID REQUIRED FIELDS IN MODAL "
                                    f"(MUST FIX ALL OF THESE BEFORE SAVE): {', '.join(empty_req_fields)}"
                                )
                            replacement_steps = await self._planner.replan_from_state(
                                plan=active_plan,
                                failed_step=exc.failed_step,
                                current_url=exc.current_url or active_plan.target_url,
                                aria_snapshot=exc.aria_snapshot,
                                condition_summary=exc.condition_summary,
                                error_reason=replan_reason,
                                remaining_steps=active_plan.steps[failed_idx + 1 :],
                                secret_keys=self._vault.keys(),
                            )
                            # Guard against infinite identical Save-click or invalid-format loops inside modals
                            rem_ids = {s.id for s in active_plan.steps[failed_idx + 1 :]}
                            added_head = [
                                s for s in replacement_steps if s.id not in rem_ids or s.id == exc.step_id
                            ]
                            digits_req = re.search(r"(\d+)\s*digits?", combined_err.lower())
                            if digits_req:
                                normalized_head: list[PlanStep] = []
                                need_len = int(digits_req.group(1))
                                err_low = combined_err.lower()
                                req_lows = [f.lower() for f in empty_req_fields]
                                for s in added_head:
                                    if s.action_hint == "fill":
                                        s_lbl = f"{s.title} {s.target_description}".lower()
                                        targets_err_field = (
                                            any(r in s_lbl or s_lbl in r for r in req_lows)
                                            or any(k in s_lbl for k in ("phone", "mobile", "tel", "contact number", "digit"))
                                            or ("number" in s_lbl and "number" in err_low)
                                        )
                                        cand_val = (s.input_value or "").strip()
                                        if targets_err_field and not (cand_val.isdigit() and len(cand_val) == need_len):
                                            cand_val = _generate_test_value_for_step(
                                                s,
                                                str(session_page.url or active_plan.target_url),
                                                constraint_hint=combined_err,
                                            )
                                            s = s.model_copy(update={"input_value": cand_val})
                                    normalized_head.append(s)
                                added_head = normalized_head
                                replacement_steps = [
                                    *added_head,
                                    *[s for s in replacement_steps if s.id in rem_ids and s.id != exc.step_id],
                                ]
                            is_same_click_loop = (
                                bool(empty_req_fields)
                                and (
                                    (
                                        len(added_head) <= 1
                                        and all(s.action_hint in {"click", "wait_for", "assert"} for s in added_head)
                                    )
                                    or (
                                        any(k in combined_err.lower() for k in ("digits", "must be", "invalid", "format"))
                                        and not any(s.action_hint == "fill" for s in added_head)
                                    )
                                )
                            )
                            is_save_submit = exc.failed_step.action_hint == "click" and any(
                                k in f"{exc.failed_step.title} {exc.failed_step.intent} {exc.failed_step.target_description}".lower()
                                for k in ("save", "submit", "create", "update", "confirm")
                            )
                            if is_same_click_loop:
                                synth_fills: list[PlanStep] = []
                                for fld_label in empty_req_fields:
                                    cand_step = PlanStep(
                                        id=f"fill-{fld_label[:12]}",
                                        order=1,
                                        title=f"Enter {fld_label}",
                                        intent=f"Fill required {fld_label} inside modal",
                                        target_description=fld_label,
                                        action_hint="fill",
                                        expected_outcome=f"{fld_label} populated",
                                        critical=True,
                                        confirmed=True,
                                    )
                                    val = _generate_test_value_for_step(
                                        cand_step,
                                        str(session_page.url or active_plan.target_url),
                                        constraint_hint=combined_err,
                                    )
                                    synth_fills.append(cand_step.model_copy(update={"input_value": val}))
                                save_retry = exc.failed_step.model_copy(
                                    update={"confirmed": True, "critical": True}
                                )
                                replacement_steps = [
                                    *synth_fills,
                                    save_retry,
                                    *active_plan.steps[failed_idx + 1 :],
                                ]
                            elif (
                                is_save_submit
                                and any(s.action_hint in {"fill", "select"} for s in added_head)
                                and not any(
                                    s.action_hint == "click"
                                    and any(
                                        k in f"{s.title} {s.intent} {s.target_description}".lower()
                                        for k in ("save", "submit", "create", "update", "confirm")
                                    )
                                    for s in added_head
                                )
                            ):
                                tail_steps = [s for s in replacement_steps if s in active_plan.steps[failed_idx + 1 :]]
                                if not tail_steps and active_plan.steps[failed_idx + 1 :]:
                                    tail_steps = list(active_plan.steps[failed_idx + 1 :])
                                save_retry = exc.failed_step.model_copy(
                                    update={"confirmed": True, "critical": True}
                                )
                                replacement_steps = [*added_head, save_retry, *tail_steps]
                            prefix_steps = list(active_plan.steps[:failed_idx])
                            remaining_orig = list(active_plan.steps[failed_idx + 1 :])
                            remaining_ids = {s.id for s in remaining_orig}
                            reindexed: list[Any] = []
                            adapt_seq = 0
                            for offset, r_step in enumerate(replacement_steps, start=1):
                                keep_id = r_step.id in remaining_ids and r_step.id != exc.step_id
                                if not keep_id:
                                    adapt_seq += 1
                                reindexed.append(
                                    r_step.model_copy(
                                        update={
                                            "id": r_step.id if keep_id else f"adapt-{tracker.replans}-{adapt_seq}",
                                            "order": len(prefix_steps) + offset,
                                            "chapter_title": r_step.chapter_title or r_step.title,
                                        }
                                    )
                                )
                            active_plan = active_plan.model_copy(update={"steps": [*prefix_steps, *reindexed]})
                            next_idx = len(prefix_steps)
                            adapted = True
                            await self._forward_event(
                                SSEEventMessage(
                                    event="plan.adapted",
                                    run_id=run_id,
                                    step_id=exc.step_id,
                                    data={
                                        "replan_count": tracker.replans,
                                        "reason": self._vault.redact(exc.reason),
                                        "new_step_count": len(reindexed),
                                    },
                                )
                            )
                        except BudgetExceededError:
                            adapted = False

                    if not adapted:
                        if self._wait_for_handoff is None:
                            raise HandoffRequiredError(
                                exc.reason,
                                step_id=exc.step_id,
                                storage_state=active_storage,
                                current_url=resume_url,
                                completed_steps=collected_steps,
                            ) from exc
                        failed_step_obj = active_plan.steps[failed_idx] if 0 <= failed_idx < len(active_plan.steps) else None
                        info = self._build_handoff_info(
                            reason=exc.reason,
                            step_id=exc.step_id,
                            step=failed_step_obj,
                            screenshot_url=exc.screenshot_path,
                            current_url=resume_url or str(session_page.url),
                            instructions=_handoff_instructions_for_step(failed_step_obj, exc.reason),
                        )
                        await self._emit_handoff_required(run_id, info)
                        await self._set_status(run_id, RunStatus.WAITING_HANDOFF, info)
                        resume_req = await self._wait_for_handoff(info)
                        await self._check_cancelled()
                        if resume_req and resume_req.updated_credentials:
                            self._vault.register_many(resume_req.updated_credentials)
                        await self._set_status(run_id, RunStatus.EXPLORING)
                        next_idx = failed_idx + 1 if (resume_req and exc.step_id in resume_req.confirm_step_ids) else failed_idx
                        if next_idx == failed_idx:
                            active_plan = await self._apply_handoff_resume_input(
                                run_id=run_id,
                                active_plan=active_plan,
                                failed_idx=failed_idx,
                                resume_req=resume_req,
                                exc_reason=exc.reason,
                                session_page=session_page,
                            )
                            if exc.step_id is not None:
                                tracker.step_attempts.pop(exc.step_id, None)

                except HandoffRequiredError as exc:
                    if self._wait_for_handoff is None:
                        raise
                    if exc.completed_steps:
                        collected_steps.extend(exc.completed_steps)
                    if exc.storage_state is not None:
                        active_storage = exc.storage_state
                    if exc.current_url:
                        resume_url = exc.current_url
                    step_idx: int | None = None
                    step_obj: PlanStep | None = None
                    if exc.step_id is not None:
                        for i, s in enumerate(active_plan.steps):
                            if s.id == exc.step_id:
                                step_idx = i
                                step_obj = s
                                break
                    info = self._build_handoff_info(
                        reason=exc.reason,
                        step_id=exc.step_id,
                        step=step_obj,
                        screenshot_url=exc.screenshot_path,
                        current_url=resume_url or str(session_page.url),
                        instructions=_handoff_instructions_for_step(step_obj, exc.reason),
                    )
                    await self._emit_handoff_required(run_id, info)
                    await self._set_status(run_id, RunStatus.WAITING_HANDOFF, info)
                    resume_req = await self._wait_for_handoff(info)
                    await self._check_cancelled()
                    if resume_req and resume_req.updated_credentials:
                        self._vault.register_many(resume_req.updated_credentials)
                    await self._set_status(run_id, RunStatus.EXPLORING)
                    # Advance past the handed-off step if user confirmed/skipped it, or retry it if confirm_step_ids empty
                    if step_idx is not None and exc.step_id is not None:
                        next_idx = step_idx + 1 if (resume_req and exc.step_id in resume_req.confirm_step_ids) else step_idx
                        if next_idx == step_idx:
                            active_plan = await self._apply_handoff_resume_input(
                                run_id=run_id,
                                active_plan=active_plan,
                                failed_idx=step_idx,
                                resume_req=resume_req,
                                exc_reason=exc.reason,
                                session_page=session_page,
                            )
                            tracker.step_attempts.pop(exc.step_id, None)

                # Save exploration checkpoint after partial progress
                if collected_steps:
                    ckpt_path = artifact_dir / "checkpoint_trace.json"
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    ckpt = ExplorationTrace(
                        run_id=run_id,
                        target_url=active_plan.target_url,
                        requires_auth=active_plan.requires_auth,
                        steps=collected_steps,
                    )
                    ckpt_path.write_text(self._vault.redact(ckpt.model_dump_json(indent=2)), encoding="utf-8")
        finally:
            await session_context.close()

        return active_plan, ExplorationTrace(
            run_id=run_id,
            target_url=active_plan.target_url,
            requires_auth=active_plan.requires_auth,
            steps=collected_steps,
        )

    def _build_handoff_info(
        self,
        *,
        reason: str,
        step_id: str | None,
        step: PlanStep | None,
        screenshot_url: str | None,
        current_url: str | None,
        instructions: str,
    ) -> HandoffInfo:
        safe_reason = self._vault.redact(reason)
        secret_key = _extract_secret_key(safe_reason, step.input_value if step is not None else None)
        expected_input = self._vault.redact(step.input_value) if (step is not None and step.input_value) else None
        return HandoffInfo(
            reason=safe_reason,
            step_id=step_id,
            step_title=step.title if step is not None else None,
            action_hint=step.action_hint if step is not None else None,
            expected_input=expected_input,
            secret_key=secret_key,
            current_url=current_url,
            screenshot_url=screenshot_url,
            instructions=instructions,
        )

    async def _emit_handoff_required(self, run_id: str, info: HandoffInfo) -> None:
        await self._forward_event(
            SSEEventMessage(
                event="handoff.required",
                run_id=run_id,
                step_id=info.step_id,
                data={
                    "reason": info.reason,
                    "step_title": info.step_title,
                    "action_hint": info.action_hint,
                    "expected_input": info.expected_input,
                    "secret_key": info.secret_key,
                    "current_url": info.current_url,
                    "screenshot": info.screenshot_url,
                },
            )
        )

    async def _apply_handoff_resume_input(
        self,
        *,
        run_id: str,
        active_plan: Plan,
        failed_idx: int,
        resume_req: HandoffResumeRequest | None,
        exc_reason: str,
        session_page: Any,
    ) -> Plan:
        if resume_req is None or not (0 <= failed_idx < len(active_plan.steps)):
            return active_plan
        steps = list(active_plan.steps)
        step_obj = steps[failed_idx]
        changed = False

        raw_val = (resume_req.updated_input_value or "").strip()
        secret_key = _extract_secret_key(exc_reason, step_obj.input_value)
        if raw_val:
            if secret_key:
                self._vault.register(secret_key, raw_val)
            else:
                low_val = raw_val.lower()
                if any(
                    tok in low_val
                    for tok in ("use another", "another one", "pick another", "any valid", "random")
                ) and step_obj.action_hint == "select":
                    step_obj = step_obj.model_copy(update={"input_value": "random"})
                    steps[failed_idx] = step_obj
                    changed = True
                elif any(
                    tok in low_val
                    for tok in ("preloaded", "already loaded", "already selected", "already filled", "please continue")
                ):
                    if step_obj.action_hint in {"fill", "select"}:
                        step_obj = step_obj.model_copy(update={"input_value": "preloaded"})
                        steps[failed_idx] = step_obj
                        changed = True
                    if not (resume_req.note or "").strip():
                        resume_req = resume_req.model_copy(update={"note": raw_val})
                else:
                    step_obj = step_obj.model_copy(update={"input_value": raw_val})
                    steps[failed_idx] = step_obj
                    changed = True
        elif (
            resume_req.resolve_with_ai
            and secret_key
            and not self._vault.has(secret_key)
            and secret_key.lower() not in {"username", "password"}
        ):
            # If user asked AI to resolve a missing field key, generate a realistic test value (except auth secrets).
            fallback_val = _generate_test_value_for_step(
                step_obj, str(session_page.url or active_plan.target_url)
            )
            self._vault.register(secret_key, fallback_val)

        note_txt = (resume_req.note or "").strip()
        if note_txt or resume_req.resolve_with_ai:
            page_alerts = await extract_visible_page_alerts(session_page)
            combined_handoff_err = f"{exc_reason} {page_alerts or ''}".strip()
            modal_fields = await extract_empty_required_modal_fields(
                session_page, alert_text=combined_handoff_err
            )
            if self._planner is not None:
                try:
                    snap_text, _ = await self._browser.get_aria_snapshot(session_page)
                    reason_parts = [exc_reason]
                    if page_alerts:
                        reason_parts.append(f"VISIBLE PAGE ALERTS / MISSING FIELDS: {page_alerts}")
                    if modal_fields:
                        reason_parts.append(
                            f"EMPTY OR INVALID MODAL FIELDS (FIX ALL BEFORE SAVE): {', '.join(modal_fields)}"
                        )
                    if note_txt:
                        reason_parts.append(f"USER HANDOFF INPUT/INSTRUCTION: {note_txt}")
                    if resume_req.resolve_with_ai:
                        reason_parts.append(
                            "RESOLVE WITH AI: Inspect the live ARIA snapshot and visible validation errors, "
                            "fix missing or invalid required fields using valid constraint-matching test values "
                            "or target the exact visible UI element."
                        )
                    replacement = await self._planner.replan_from_state(
                        plan=active_plan,
                        failed_step=step_obj,
                        current_url=str(session_page.url or active_plan.target_url),
                        aria_snapshot=snap_text,
                        error_reason="\n".join(reason_parts),
                        remaining_steps=steps[failed_idx + 1 :],
                        secret_keys=self._vault.keys(),
                    )
                    if replacement:
                        prefix = steps[:failed_idx]
                        remaining_ids = {s.id for s in steps[failed_idx + 1 :]}
                        reindexed: list[PlanStep] = []
                        seq = 0
                        for offset, r_step in enumerate(replacement, start=1):
                            keep_id = r_step.id in remaining_ids and r_step.id != step_obj.id
                            if not keep_id:
                                seq += 1
                            reindexed.append(
                                r_step.model_copy(
                                    update={
                                        "id": r_step.id if keep_id else f"{step_obj.id}-ai{seq}",
                                        "order": len(prefix) + offset,
                                        "chapter_title": r_step.chapter_title or r_step.title,
                                    }
                                )
                            )
                        await self._forward_event(
                            SSEEventMessage(
                                event="plan.adapted",
                                run_id=run_id,
                                step_id=step_obj.id,
                                data={
                                    "reason": "Resolved via AI handoff" if resume_req.resolve_with_ai else "Updated via user handoff input",
                                    "new_step_count": len(reindexed),
                                },
                            )
                        )
                        return active_plan.model_copy(update={"steps": [*prefix, *reindexed]})
                except Exception:
                    pass
            if resume_req.resolve_with_ai and not note_txt and step_obj.action_hint == "assert" and len(steps) > failed_idx + 1:
                prefix = steps[:failed_idx]
                remaining = [
                    r_step.model_copy(update={"order": len(prefix) + offset})
                    for offset, r_step in enumerate(steps[failed_idx + 1 :], start=1)
                ]
                await self._forward_event(
                    SSEEventMessage(
                        event="plan.adapted",
                        run_id=run_id,
                        step_id=step_obj.id,
                        data={
                            "reason": "Skipped non-mutating assertion step via AI handoff",
                            "new_step_count": len(remaining),
                        },
                    )
                )
                return active_plan.model_copy(update={"steps": [*prefix, *remaining]})
            if note_txt:
                steps[failed_idx] = step_obj.model_copy(
                    update={
                        "target_description": f"{step_obj.target_description} ({note_txt})",
                        "intent": f"{step_obj.intent} — User instruction: {note_txt}",
                    }
                )
                changed = True
            elif resume_req.resolve_with_ai and page_alerts:
                steps[failed_idx] = step_obj.model_copy(
                    update={"intent": f"{step_obj.intent} — Resolve: {page_alerts}"}
                )
                changed = True

        return active_plan.model_copy(update={"steps": steps}) if changed else active_plan

    async def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise RunCancelledError("Run cancelled by user.")

    async def _check_control(self) -> None:
        await self._check_cancelled()
        if self._pause_event is not None and not self._pause_event.is_set():
            while not self._pause_event.is_set():
                await self._check_cancelled()
                pause_wait = asyncio.create_task(self._pause_event.wait())
                cancel_wait = asyncio.create_task(self._cancel_event.wait())
                try:
                    _done, _pending = await asyncio.wait(
                        {pause_wait, cancel_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for waiter in (pause_wait, cancel_wait):
                        if not waiter.done():
                            waiter.cancel()
                await self._check_cancelled()

    async def _set_status(
        self,
        run_id: str,
        status: RunStatus,
        handoff: HandoffInfo | None = None,
    ) -> None:
        if self._on_status is not None:
            res = self._on_status(status, handoff)
            if inspect.isawaitable(res):
                await res
        await self._forward_event(
            SSEEventMessage(
                event="run.status",
                run_id=run_id,
                data={"status": status.value, "handoff": handoff.model_dump(mode="json") if handoff else None},
            )
        )

    async def _forward_event(self, event: SSEEventMessage) -> None:
        self._event_count += 1
        if self._on_event is None:
            return
        safe_event = event.model_copy(update={"data": self._vault.redact_obj(event.data)})
        res = self._on_event(safe_event)
        if inspect.isawaitable(res):
            await res
