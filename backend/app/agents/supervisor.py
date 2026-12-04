"""Deterministic Supervisor state machine orchestrating Explore -> Compile -> Replay -> Repair."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from gemini_audio_pipeline import TTSEngine
from pydantic import BaseModel, Field

from app.agents.explorer import ExplorerAgent, HandoffRequiredError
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
from app.models.plan import Plan
from app.models.run import HandoffInfo, HandoffResumeRequest, RunStatus, SSEEventMessage
from app.models.storyboard import ExplorationTrace, Storyboard
from app.services.browser import BrowserService
from app.services.compiler import StoryboardCompiler
from app.services.decision_client import DecisionClient
from app.services.recorder import ReplayRecorder, ReplayResult
from app.services.secrets import SecretVault

logger = get_logger("supervisor")

EventSink = Callable[[SSEEventMessage], Awaitable[None] | None]
StatusSink = Callable[[RunStatus, HandoffInfo | None], Awaitable[None] | None]
HandoffWaiter = Callable[[HandoffInfo], Awaitable[HandoffResumeRequest | None]]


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
        fps: int = 30,
        convert_mp4: bool = False,
        narrate: bool = False,
        narration_engine: TTSEngine | None = None,
        narration_overrides: Mapping[str, str] | None = None,
        tts_voice: str | None = None,
        tts_style: str | None = None,
        on_event: EventSink | None = None,
        on_status: StatusSink | None = None,
        wait_for_handoff: HandoffWaiter | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        self._browser = browser
        self._decision_client = decision_client
        self._vault = vault
        self._thresholds = thresholds
        self._allowed_domains = list(allowed_domains)
        self._budgets_cfg = budgets or Budgets()
        self._fps = fps
        self._convert_mp4 = convert_mp4
        self._narrate = narrate
        self._narration_engine = narration_engine
        self._narration_overrides = dict(narration_overrides or {})
        self._tts_voice = tts_voice
        self._tts_style = tts_style
        self._on_event = on_event
        self._on_status = on_status
        self._wait_for_handoff = wait_for_handoff
        self._cancel_event = cancel_event or asyncio.Event()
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
            try:
                validate_url_allowed(plan.target_url, self._allowed_domains)
                await self._check_cancelled()

                # Pre-check irreversible steps before spending exploration budget
                plan = await self._ensure_irreversible_confirmations(run_id, plan)

                # Off-camera login if authentication is required and no storage_state supplied
                active_storage = storage_state
                if plan.requires_auth and active_storage is None and (self._vault.has("username") or self._vault.has("password")):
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
                    budgets=tracker,
                    artifact_dir=artifact_dir,
                    on_event=self._forward_event,
                )

                trace: ExplorationTrace | None = None
                storyboard = precompiled_storyboard

                if storyboard is None:
                    await self._set_status(run_id, RunStatus.EXPLORING)
                    trace = await self._run_explore_with_handoff(
                        run_id=run_id,
                        explorer=explorer,
                        plan=plan,
                        storage_state=active_storage,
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
                    on_event=self._forward_event,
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

            except RunCancelledError as exc:
                await self._set_status(run_id, RunStatus.CANCELLED)
                await self._forward_event(
                    SSEEventMessage(event="run.failed", run_id=run_id, data={"reason": str(exc), "cancelled": True})
                )
                return SupervisorOutcome(
                    run_id=run_id,
                    status=RunStatus.CANCELLED,
                    plan=plan,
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
    ) -> ExplorationTrace:
        collected_steps = []
        next_idx = 0
        while next_idx < len(plan.steps):
            await self._check_cancelled()
            try:
                partial = await explorer.explore_plan(
                    run_id=run_id,
                    plan=plan,
                    storage_state=storage_state,
                    start_step_index=next_idx,
                )
                collected_steps.extend(partial.steps)
                break
            except HandoffRequiredError as exc:
                if self._wait_for_handoff is None:
                    raise
                info = HandoffInfo(
                    reason=exc.reason,
                    step_id=exc.step_id,
                    screenshot_url=exc.screenshot_path,
                )
                await self._set_status(run_id, RunStatus.WAITING_HANDOFF, info)
                resume_req = await self._wait_for_handoff(info)
                await self._check_cancelled()
                if resume_req and resume_req.updated_credentials:
                    self._vault.register_many(resume_req.updated_credentials)
                await self._set_status(run_id, RunStatus.EXPLORING)
                # Advance past the handed-off step if user completed it manually, or retry it if confirm_step_ids empty
                if exc.step_id is not None:
                    for i, s in enumerate(plan.steps):
                        if s.id == exc.step_id:
                            next_idx = i + 1 if (resume_req and s.id in resume_req.confirm_step_ids) else i
                            break

        return ExplorationTrace(
            run_id=run_id,
            target_url=plan.target_url,
            requires_auth=plan.requires_auth,
            steps=collected_steps,
        )

    async def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise RunCancelledError("Run cancelled by user.")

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
