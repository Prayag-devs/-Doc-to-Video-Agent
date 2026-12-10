"""Unrecorded Explorer agent implementing Observe -> Decide -> Act -> Verify."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from playwright.async_api import Page

from app.agents.fallback import FallbackSuggestion, StubVisionFallback, VisionFallback
from app.agents.planner import _EMPTY_INPUT_VALUES, _generate_test_value_for_step
from app.core.allowlist import PolicyViolationError, validate_action_policy, validate_url_allowed
from app.core.budgets import BudgetTracker
from app.core.logging import get_logger, log_context
from app.core.thresholds import Thresholds
from app.models.decisions import (
    ChoiceQuestion,
    ChoiceResult,
    DecisionQuestion,
    NoulQuestion,
    NoulResult,
)
from app.models.plan import Plan, PlanBranch, PlanStep
from app.models.run import EventType, SSEEventMessage
from app.models.storyboard import ExplorationTrace, StoryboardActionType, StructuredLocator, TraceStep
from app.services.browser import (
    AriaNode,
    BrowserService,
    _has_open_dropdown_popup,
    build_ref_criteria,
    compact_aria_snapshot,
    extract_visible_page_alerts,
    find_playwright_locator,
    infer_input_value_from_dom,
    is_editable_locator,
    is_locator_outside_open_modal,
    normalize_ref_to_locator,
    read_control_value,
    resolve_locator,
    select_dropdown_option,
)
from app.services.decision_client import DecisionClient
from app.services.secrets import SecretVault
from app.services.telemetry import (
    PageConditionSummary,
    PageTelemetryCollector,
    PerformanceTier,
    wait_for_ui_ready,
)

logger = get_logger("explorer")

EventSink = Callable[[SSEEventMessage], Awaitable[None] | None]
ControlCheck = Callable[[], Awaitable[None]]

_FIXED_ACTION_CRITERIA: dict[str, str | None] = {
    "goto": "Navigate directly to a URL",
    "click": "Click an interactive element",
    "fill": "Type text into an input field",
    "select": "Choose an option in a select dropdown",
    "press": "Press a keyboard key",
    "scroll": "Scroll the page",
    "wait_for": "Wait for expected element or text",
    "assert": "Verify expected state without mutating",
}

_FIXED_ACTION_Q = "Select the next UI action to execute for the current plan step."
_FIXED_REF_Q = "Select the ARIA element ref that matches the current step target."
_FIXED_POPUP_Q = "Is an unexpected modal dialog, cookie banner, or overlay blocking interaction?"
_FIXED_PRESENT_Q = "Is the target element for the current step present on the screen?"
_FIXED_READY_Q = "Has the page finished loading and settled without blocking spinners?"
_FIXED_BRANCH_Q = "Which conditional branch best matches the current UI and performance state?"
_FIXED_DONE_Q = "Has the expected outcome for the current step occurred?"
_QUOTED_STR_RE = re.compile(r'["\']([^"\']+)["\']')


def _normalize_date_variants(val: str) -> tuple[str, str | None]:
    """Return `(iso_yyyy_mm_dd, us_mm_dd_yyyy)` variants when `val` looks like a calendar date."""
    clean = val.strip()
    iso_m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", clean)
    if iso_m:
        y, m, d = iso_m.groups()
        return clean, f"{m}/{d}/{y}"
    us_m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", clean)
    if us_m:
        m, d, y = us_m.groups()
        iso = f"{y}-{int(m):02d}-{int(d):02d}"
        return iso, f"{int(m):02d}/{int(d):02d}/{y}"
    return clean, None


def _is_close_picker_step(step: PlanStep) -> bool:
    """Return True when step intends to dismiss/close an open dropdown or picker popover."""
    text = f"{step.title} {step.intent} {step.target_description}".lower()
    has_close = any(k in text for k in ("close", "dismiss", "collapse", "hide"))
    has_picker = any(k in text for k in ("dropdown", "picker", "popover", "selector", "menu", "listbox"))
    return has_close and has_picker


def _is_open_picker_step(step: PlanStep) -> bool:
    """Return True when step intends to open or focus a dropdown/picker/combobox."""
    if _is_close_picker_step(step):
        return False
    text = f"{step.title} {step.intent} {step.target_description} {step.expected_outcome}".lower()
    has_open = any(k in text for k in ("open", "expand", "show", "trigger", "focus", "search"))
    has_picker = any(k in text for k in ("dropdown", "picker", "popover", "combobox", "suggestions", "listbox"))
    return has_open and has_picker


class ReplanRequiredError(RuntimeError):
    """Raised when live UI/performance conditions diverge and require adaptive re-planning."""

    def __init__(
        self,
        reason: str,
        *,
        step_id: str,
        failed_step: PlanStep,
        aria_snapshot: str,
        condition_summary: PageConditionSummary | None = None,
        screenshot_path: str | None = None,
        storage_state: dict[str, Any] | None = None,
        current_url: str | None = None,
        completed_steps: Sequence[TraceStep] = (),
    ) -> None:
        self.reason = reason
        self.step_id = step_id
        self.failed_step = failed_step
        self.aria_snapshot = aria_snapshot
        self.condition_summary = condition_summary
        self.screenshot_path = screenshot_path
        self.storage_state = storage_state
        self.current_url = current_url
        self.completed_steps = list(completed_steps)
        super().__init__(reason)


class HandoffRequiredError(RuntimeError):
    """Raised when exploration encounters CAPTCHA, 2FA, unconfirmed action, or low confidence."""

    def __init__(
        self,
        reason: str,
        *,
        step_id: str | None = None,
        screenshot_path: str | None = None,
        storage_state: dict[str, Any] | None = None,
        current_url: str | None = None,
        completed_steps: Sequence[TraceStep] = (),
    ) -> None:
        self.reason = reason
        self.step_id = step_id
        self.screenshot_path = screenshot_path
        self.storage_state = storage_state
        self.current_url = current_url
        self.completed_steps = list(completed_steps)
        super().__init__(reason)


class ExplorerAgent:
    """Executes an unrecorded exploration pass over a Plan to produce an ExplorationTrace."""

    def __init__(
        self,
        *,
        browser: BrowserService,
        decision_client: DecisionClient,
        thresholds: Thresholds,
        allowed_domains: Sequence[str],
        vault: SecretVault,
        fallback: VisionFallback | None = None,
        budgets: BudgetTracker | None = None,
        artifact_dir: Path | None = None,
        on_event: EventSink | None = None,
        capture_screenshots: bool = False,
        use_vision_fallback: bool = False,
        slow_threshold_ms: int = 1500,
        adaptive_replan: bool = False,
        check_control: ControlCheck | None = None,
    ) -> None:
        self._browser = browser
        self._decision_client = decision_client
        self._thresholds = thresholds
        self._allowed_domains = list(allowed_domains)
        self._vault = vault
        self._fallback = fallback or StubVisionFallback()
        self._budgets = budgets
        self._artifact_dir = artifact_dir
        self._on_event = on_event
        self._capture_screenshots = capture_screenshots
        self._use_vision_fallback = use_vision_fallback
        self._slow_threshold_ms = slow_threshold_ms
        self._adaptive_replan = adaptive_replan
        self._check_control_fn = check_control

    async def _check_control(self) -> None:
        if self._check_control_fn is not None:
            await self._check_control_fn()

    async def explore_plan(
        self,
        *,
        run_id: str,
        plan: Plan,
        storage_state: dict[str, Any] | None = None,
        start_step_index: int = 0,
        start_url: str | None = None,
        existing_page: Page | None = None,
    ) -> ExplorationTrace:
        """Explore `plan.steps` starting from `start_step_index` and return an ExplorationTrace."""
        entry_url = validate_url_allowed(start_url or plan.target_url, self._allowed_domains)
        owns_context = existing_page is None
        context = (
            await self._browser.new_context(
                storage_state=storage_state  # type: ignore[arg-type]
            )
            if existing_page is None
            else existing_page.context
        )
        trace_steps: list[TraceStep] = []

        try:
            if existing_page is None:
                page = await context.new_page()
                await self._browser.register_popup_handlers(page)
            else:
                page = existing_page
            collector = PageTelemetryCollector(page, slow_threshold_ms=self._slow_threshold_ms)
            collector.attach()
            if existing_page is None or page.url == "about:blank":
                await page.goto(entry_url, wait_until="domcontentloaded")
                await page.wait_for_timeout(150)

            skip_ids: set[str] = set()
            jump_target: str | None = None
            total_plan_steps = len(plan.steps)
            steps_slice = plan.steps[start_step_index:]
            idx = 0
            while idx < len(steps_slice):
                await self._check_control()
                step = steps_slice[idx]
                if jump_target is not None:
                    if step.id != jump_target:
                        idx += 1
                        continue
                    jump_target = None
                if step.id in skip_ids:
                    idx += 1
                    continue

                with log_context(run_id=run_id, step_id=step.id):
                    try:
                        trace_step, selected_branch = await self._explore_single_step_with_branch(
                            run_id,
                            page,
                            step,
                            collector=collector,
                            total_steps=total_plan_steps,
                            completed_steps=start_step_index + idx,
                        )
                    except (HandoffRequiredError, ReplanRequiredError) as exc:
                        with contextlib.suppress(Exception):
                            raw_state = await context.storage_state()
                            exc.storage_state = dict(raw_state)
                        with contextlib.suppress(Exception):
                            exc.current_url = page.url
                        exc.completed_steps = list(trace_steps)
                        if isinstance(exc, HandoffRequiredError) and "Missing credential" in exc.reason:
                            shot = await self._save_screenshot(page, step.id, "handoff_cred")
                            exc.screenshot_path = shot
                            await self._emit(
                                "step.failed",
                                run_id,
                                step.id,
                                {
                                    "order": step.order,
                                    "title": step.title,
                                    "phase": "explore",
                                    "error": exc.reason,
                                    "screenshot": shot,
                                    "total_steps": total_plan_steps,
                                },
                            )
                            await self._emit(
                                "handoff.required",
                                run_id,
                                step.id,
                                {"reason": exc.reason, "screenshot": shot},
                            )
                        raise
                    trace_steps.append(trace_step)
                    if selected_branch is not None:
                        skip_ids.update(selected_branch.skip_step_ids)
                        if selected_branch.next_step_id:
                            jump_target = selected_branch.next_step_id
                idx += 1
            collector.detach()
        finally:
            if owns_context:
                await context.close()

        return ExplorationTrace(
            run_id=run_id,
            target_url=plan.target_url,
            requires_auth=plan.requires_auth,
            steps=trace_steps,
        )

    async def explore_single_step_on_page(
        self,
        *,
        run_id: str,
        page: Page,
        step: PlanStep,
    ) -> TraceStep:
        """Explore a single step on an existing Playwright Page (used by repair service)."""
        with log_context(run_id=run_id, step_id=step.id):
            collector = PageTelemetryCollector(page, slow_threshold_ms=self._slow_threshold_ms)
            collector.attach()
            try:
                trace_step, _ = await self._explore_single_step_with_branch(
                    run_id, page, step, collector=collector
                )
                return trace_step
            finally:
                collector.detach()

    async def _explore_single_step(
        self, run_id: str, page: Page, step: PlanStep
    ) -> TraceStep:
        trace_step, _ = await self._explore_single_step_with_branch(run_id, page, step, collector=None)
        return trace_step

    async def _explore_single_step_with_branch(
        self,
        run_id: str,
        page: Page,
        step: PlanStep,
        *,
        collector: PageTelemetryCollector | None,
        total_steps: int | None = None,
        completed_steps: int | None = None,
    ) -> tuple[TraceStep, PlanBranch | None]:
        if self._budgets is not None:
            self._budgets.record_step()

        if collector is not None:
            collector.reset_step_window()

        await self._emit(
            "step.started",
            run_id,
            step.id,
            {
                "order": step.order,
                "title": step.title,
                "phase": "explore",
                "chapter_id": step.chapter_id,
                "input_mode": step.input_mode,
                "total_steps": total_steps,
                "completed_steps": completed_steps,
            },
        )

        # Enforce domain + irreversible confirmation policy before acting
        validate_action_policy(
            step.action_hint,
            description=f"{step.title} {step.intent} {step.target_description}",
            confirmed=step.confirmed,
        )

        # Direct goto/wait_for/scroll/press handling when no element target is needed
        if step.action_hint == "goto":
            target_url = validate_url_allowed(step.input_value or step.target_description, self._allowed_domains)
            url_before = page.url
            await page.goto(target_url, wait_until="domcontentloaded")
            cond_after = (
                await collector.wait_for_stable_state(max_wait_ms=3_000)
                if collector is not None
                else PageConditionSummary(url=page.url)
            )
            if collector is not None:
                await self._emit(
                    "perf.metric",
                    run_id,
                    step.id,
                    cond_after.model_dump(mode="json"),
                )
            shot_path = await self._save_screenshot(page, step.id, "explore")
            await self._emit(
            "step.verified",
            run_id,
            step.id,
            {
                "phase": "explore",
                "order": step.order,
                "title": step.title,
                "action": "goto",
                "url": page.url,
                "total_steps": total_steps,
                "completed_steps": (completed_steps + 1) if completed_steps is not None else None,
            },
        )
            return (
                TraceStep(
                    plan_step_id=step.id,
                    order=step.order,
                    title=step.title,
                    action="goto",
                    url_before=url_before,
                    url_after=page.url,
                    input_value=target_url,
                    input_mode=step.input_mode,
                    chapter_id=step.chapter_id,
                    expected_url_contains=target_url,
                    confidence=1.0,
                    verified=True,
                    verification_score=1.0,
                    measured_settle_ms=max(cond_after.load_ms, cond_after.dom_settled_ms),
                    network_latency_ms=cond_after.max_api_ms,
                    performance_tier=cond_after.performance_tier,
                    screenshot_path=shot_path,
                    critical=step.critical,
                    confirmed=step.confirmed,
                ),
                None,
            )

        # Screen-level wait_for / assert steps can verify visible text/URL state directly without requiring a click ref
        if step.action_hint in {"wait_for", "assert"}:
            with contextlib.suppress(Exception):
                await page.wait_for_load_state("domcontentloaded", timeout=3_000)
            cond_wait = (
                await collector.wait_for_stable_state(max_wait_ms=5_000)
                if collector is not None
                else PageConditionSummary(url=page.url)
            )
            await wait_for_ui_ready(page, max_wait_ms=3_000)
            await page.wait_for_timeout(max(400, min(1_500, cond_wait.recommended_wait_ms)))
            url_before = page.url
            page_verified, page_score = await self._verify_step(
                page, step, step.action_hint, None, url_before=url_before
            )
            if page_verified:
                shot_path = await self._save_screenshot(page, step.id, "explore_ok")
                await self._emit(
                    "step.verified",
                    run_id,
                    step.id,
                    {
                        "phase": "explore",
                        "order": step.order,
                        "title": step.title,
                        "action": step.action_hint,
                        "score": round(page_score, 3),
                        "screenshot": shot_path,
                        "total_steps": total_steps,
                        "completed_steps": (completed_steps + 1) if completed_steps is not None else None,
                    },
                )
                return (
                    _build_trace_step(
                        step=step,
                        action=step.action_hint,
                        url_before=url_before,
                        url_after=page.url,
                        chosen_ref=None,
                        locator=None,
                        confidence=max(page_score, self._thresholds.act),
                        used_fallback=False,
                        verified=True,
                        verify_score=page_score,
                        screenshot_path=shot_path,
                        measured_settle_ms=cond_wait.dom_settled_ms,
                        network_latency_ms=cond_wait.max_api_ms,
                        performance_tier=cond_wait.performance_tier,
                    ),
                    None,
                )

        last_error: str | None = None
        used_fallback = False
        chosen_ref: str | None = None
        structured_locator: StructuredLocator | None = None
        decided_action: StoryboardActionType = step.action_hint
        confidence = 0.0
        verify_score = 0.0
        shot_path = None
        url_before = page.url
        active_step = step
        matched_branch: PlanBranch | None = None
        latest_cond = PageConditionSummary(url=page.url)

        # Attempt 1 + 1 retry before Playwright/Vision fallback
        for attempt_idx in range(2):
            await self._check_control()
            if self._budgets is not None:
                self._budgets.record_attempt(step.id)

            if collector is not None:
                latest_cond = await collector.wait_for_stable_state(max_wait_ms=5_000)
                await self._emit(
                    "perf.metric",
                    run_id,
                    step.id,
                    latest_cond.model_dump(mode="json"),
                )

            snapshot_text, nodes = await self._browser.get_aria_snapshot(page)
            auth_gate = await self._browser.detect_auth_gate(page, snapshot_text)
            if auth_gate is not None:
                shot_path = await self._save_screenshot(page, step.id, f"handoff_{auth_gate}")
                await self._emit(
                    "handoff.required",
                    run_id,
                    step.id,
                    {"reason": f"Detected {auth_gate} gate", "screenshot": shot_path},
                )
                raise HandoffRequiredError(
                    f"Human intervention required: {auth_gate} detected on {page.url}",
                    step_id=step.id,
                    screenshot_path=shot_path,
                )

            ref_criteria = build_ref_criteria(nodes, action_hint=active_step.action_hint)
            state_payload: dict[str, Any] = {
                "url": page.url,
                "step_title": active_step.title,
                "step_intent": active_step.intent,
                "target_description": active_step.target_description,
                "action_hint": active_step.action_hint,
                "expected_outcome": active_step.expected_outcome,
                "conditions": latest_cond.to_decision_context(),
                "aria_snapshot": compact_aria_snapshot(snapshot_text, 16_000),
            }
            questions: dict[str, DecisionQuestion] = {
                "action": ChoiceQuestion(instructions=_FIXED_ACTION_Q, criteria=_FIXED_ACTION_CRITERIA),
                "popup_present": NoulQuestion(instructions=_FIXED_POPUP_Q),
                "target_present": NoulQuestion(instructions=_FIXED_PRESENT_Q),
                "page_ready": NoulQuestion(instructions=_FIXED_READY_Q),
                "step_done": NoulQuestion(instructions=_FIXED_DONE_Q),
            }
            if ref_criteria:
                questions["ref"] = ChoiceQuestion(instructions=_FIXED_REF_Q, criteria=ref_criteria)
            if active_step.branches:
                branch_criteria: dict[str, str | None] = {"default": "Proceed with default step target"}
                for br in active_step.branches:
                    branch_criteria[br.condition] = br.description or br.condition
                questions["condition_branch"] = ChoiceQuestion(
                    instructions=_FIXED_BRANCH_Q,
                    criteria=branch_criteria,
                )

            batch = await self._decision_client.decide(state_payload, questions)
            if self._budgets is not None:
                self._budgets.record_cost(0.002)

            # Evaluate conditional branch decision from Jev if branches were provided
            branch_ans = batch.answers.get("condition_branch")
            if isinstance(branch_ans, ChoiceResult) and branch_ans.choice != "default":
                for br in active_step.branches:
                    if br.condition == branch_ans.choice:
                        matched_branch = br
                        updates: dict[str, Any] = {}
                        if br.override_action is not None:
                            updates["action_hint"] = br.override_action
                        if br.override_target is not None:
                            updates["target_description"] = br.override_target
                        if br.override_input is not None:
                            updates["input_value"] = br.override_input
                        if updates:
                            active_step = active_step.model_copy(update=updates)
                            state_payload["target_description"] = active_step.target_description
                            state_payload["action_hint"] = active_step.action_hint
                        break

            # If Jev detects the page isn't ready yet or spinner is active, wait cleanly and re-snapshot
            ready_ans = batch.answers.get("page_ready")
            if (
                isinstance(ready_ans, NoulResult)
                and ready_ans.noul < 0.5
                and attempt_idx == 0
                and latest_cond.recommended_wait_ms > 400
            ):
                await page.wait_for_timeout(min(2_000, latest_cond.recommended_wait_ms))
                snapshot_text, nodes = await self._browser.get_aria_snapshot(page)
                ref_criteria = build_ref_criteria(nodes, action_hint=active_step.action_hint)
                state_payload["aria_snapshot"] = compact_aria_snapshot(snapshot_text, 16_000)
                if ref_criteria:
                    questions["ref"] = ChoiceQuestion(instructions=_FIXED_REF_Q, criteria=ref_criteria)
                batch = await self._decision_client.decide(state_payload, questions)

            popup_ans = batch.answers.get("popup_present")
            if isinstance(popup_ans, NoulResult) and popup_ans.noul >= self._thresholds.popup:
                dismissed = await self._dismiss_popup(page, nodes)
                if dismissed:
                    snapshot_text, nodes = await self._browser.get_aria_snapshot(page)
                    ref_criteria = build_ref_criteria(nodes, action_hint=active_step.action_hint)
                    state_payload["aria_snapshot"] = compact_aria_snapshot(snapshot_text, 16_000)
                    if ref_criteria:
                        questions["ref"] = ChoiceQuestion(instructions=_FIXED_REF_Q, criteria=ref_criteria)
                    batch = await self._decision_client.decide(state_payload, questions)

            action_ans = batch.answers.get("action")
            ref_ans = batch.answers.get("ref")
            present_ans = batch.answers.get("target_present")

            action_conf = action_ans.confidence if isinstance(action_ans, ChoiceResult) else 0.0
            ref_conf = ref_ans.confidence if isinstance(ref_ans, ChoiceResult) else 0.0
            present_prob = present_ans.noul if isinstance(present_ans, NoulResult) else 0.0

            decided_action = (
                action_ans.choice  # type: ignore[assignment]
                if isinstance(action_ans, ChoiceResult) and action_ans.choice in _FIXED_ACTION_CRITERIA
                else active_step.action_hint
            )
            mutating_hints = {"click", "fill", "select", "press"}
            passive_downgrade = (
                active_step.action_hint in mutating_hints
                and decided_action in {"assert", "wait_for"}
            )
            if (
                active_step.action_hint in _FIXED_ACTION_CRITERIA
                and isinstance(action_ans, ChoiceResult)
                and (
                    passive_downgrade
                    or (
                        ref_conf >= self._thresholds.act
                        and (decided_action != active_step.action_hint or action_conf < self._thresholds.act)
                        and action_ans.probabilities.get(active_step.action_hint, 0.0) >= 0.25
                    )
                )
            ):
                decided_action = active_step.action_hint
                action_conf = max(action_conf, ref_conf) if passive_downgrade else ref_conf

            confidence = min(action_conf, ref_conf) if ref_ans is not None else action_conf

            await self._emit(
                "step.decision",
                run_id,
                step.id,
                {
                    "attempt": attempt_idx + 1,
                    "confidence": round(confidence, 3),
                    "presence": round(present_prob, 3),
                    "ref": ref_ans.choice if isinstance(ref_ans, ChoiceResult) else None,
                    "performance_tier": latest_cond.performance_tier,
                    "condition_matched": matched_branch.condition if matched_branch else None,
                },
            )

            validate_action_policy(
                decided_action,
                description=f"{active_step.title} {active_step.intent} {active_step.target_description}",
                confirmed=active_step.confirmed,
            )

            chosen_ref = ref_ans.choice if isinstance(ref_ans, ChoiceResult) else None
            target_is_present = present_prob >= self._thresholds.presence
            chosen_locator: StructuredLocator | None = None
            if chosen_ref and confidence >= self._thresholds.act:
                with contextlib.suppress(Exception):
                    cand_loc = await normalize_ref_to_locator(page, chosen_ref)
                    if target_is_present or await resolve_locator(page, cand_loc).is_visible():
                        chosen_locator = cand_loc
                        target_is_present = True

            if chosen_locator is not None and confidence >= self._thresholds.act and target_is_present:
                try:
                    structured_locator = chosen_locator
                    step_ctx_guard = f"{active_step.title} {active_step.target_description} {active_step.intent}"
                    if await is_locator_outside_open_modal(page, structured_locator, step_ctx_guard):
                        pw_modal = await self._try_playwright_rescue(
                            page, active_step, decided_action=decided_action, nodes=nodes
                        )
                        if pw_modal is not None:
                            structured_locator = pw_modal
                    elif decided_action == "fill" and not await is_editable_locator(
                        resolve_locator(page, structured_locator)
                    ):
                        pw_swap = await self._try_playwright_rescue(
                            page, active_step, decided_action=decided_action, nodes=nodes
                        )
                        if pw_swap is not None:
                            structured_locator = pw_swap
                    selected_val: str | None = None
                    try:
                        selected_val = await self._execute_on_locator(
                            page, decided_action, structured_locator, active_step
                        )
                    except Exception:
                        pw_swap = await self._try_playwright_rescue(
                            page, active_step, decided_action=decided_action, nodes=nodes
                        )
                        if pw_swap is None or pw_swap == structured_locator:
                            raise
                        structured_locator = pw_swap
                        selected_val = await self._execute_on_locator(
                            page, decided_action, structured_locator, active_step
                        )
                    recorded_step = (
                        active_step.model_copy(update={"input_value": selected_val})
                        if selected_val
                        else active_step
                    )
                    await self._emit(
                        "step.action",
                        run_id,
                        step.id,
                        {"action": decided_action, "locator": structured_locator.model_dump(mode="json")},
                    )
                    post_cond = (
                        await collector.wait_for_stable_state(max_wait_ms=5_000)
                        if collector is not None
                        else PageConditionSummary(url=page.url)
                    )
                    verified, verify_score = await self._verify_step(
                        page, active_step, decided_action, structured_locator, url_before=url_before
                    )
                    if verified:
                        shot_path = await self._save_screenshot(page, step.id, "explore_ok")
                        await self._emit(
                            "step.verified",
                            run_id,
                            step.id,
                            {
                                "phase": "explore",
                                "order": step.order,
                                "title": active_step.title,
                                "action": decided_action,
                                "score": round(verify_score, 3),
                                "screenshot": shot_path,
                                "total_steps": total_steps,
                                "completed_steps": (completed_steps + 1) if completed_steps is not None else None,
                            },
                        )
                        return (
                            _build_trace_step(
                                step=recorded_step,
                                action=decided_action,
                                url_before=url_before,
                                url_after=page.url,
                                chosen_ref=chosen_ref,
                                locator=structured_locator,
                                confidence=confidence,
                                used_fallback=False,
                                verified=True,
                                verify_score=verify_score,
                                screenshot_path=shot_path,
                                measured_settle_ms=max(latest_cond.dom_settled_ms, post_cond.dom_settled_ms),
                                network_latency_ms=max(latest_cond.max_api_ms, post_cond.max_api_ms),
                                condition_matched=matched_branch.condition if matched_branch else None,
                                performance_tier=post_cond.performance_tier,
                            ),
                            matched_branch,
                        )
                    last_error = await self._format_verify_failure(page, verify_score, active_step)
                except (PolicyViolationError, HandoffRequiredError):
                    raise
                except Exception as exc:
                    last_error = self._vault.redact(str(exc))
            else:
                rescue_action: StoryboardActionType = (
                    active_step.action_hint if active_step.action_hint in _FIXED_ACTION_CRITERIA else decided_action
                )
                pw_locator = await self._try_playwright_rescue(
                    page,
                    active_step,
                    decided_action=rescue_action,
                    nodes=nodes,
                )
                if pw_locator is not None:
                    try:
                        selected_val = await self._execute_on_locator(page, rescue_action, pw_locator, active_step)
                        recorded_step = (
                            active_step.model_copy(update={"input_value": selected_val})
                            if selected_val
                            else active_step
                        )
                        await self._emit(
                            "step.action",
                            run_id,
                            step.id,
                            {"action": rescue_action, "locator": pw_locator.model_dump(mode="json")},
                        )
                        post_cond = (
                            await collector.wait_for_stable_state(max_wait_ms=5_000)
                            if collector is not None
                            else PageConditionSummary(url=page.url)
                        )
                        verified, verify_score = await self._verify_step(
                            page, active_step, rescue_action, pw_locator, url_before=url_before
                        )
                        if verified:
                            shot_path = await self._save_screenshot(page, step.id, "explore_ok")
                            await self._emit(
                                "step.verified",
                                run_id,
                                step.id,
                                {
                                    "phase": "explore",
                                    "order": step.order,
                                    "title": active_step.title,
                                    "action": rescue_action,
                                    "score": round(verify_score, 3),
                                    "screenshot": shot_path,
                                    "total_steps": total_steps,
                                    "completed_steps": (completed_steps + 1) if completed_steps is not None else None,
                                },
                            )
                            return (
                                _build_trace_step(
                                    step=recorded_step,
                                    action=rescue_action,
                                    url_before=url_before,
                                    url_after=page.url,
                                    chosen_ref=None,
                                    locator=pw_locator,
                                    confidence=max(confidence, 0.90),
                                    used_fallback=True,
                                    verified=True,
                                    verify_score=verify_score,
                                    screenshot_path=shot_path,
                                    measured_settle_ms=max(latest_cond.dom_settled_ms, post_cond.dom_settled_ms),
                                    network_latency_ms=max(latest_cond.max_api_ms, post_cond.max_api_ms),
                                    condition_matched=matched_branch.condition if matched_branch else None,
                                    performance_tier=post_cond.performance_tier,
                                ),
                                matched_branch,
                            )
                        last_error = await self._format_verify_failure(page, verify_score, active_step)
                    except PolicyViolationError:
                        raise
                    except Exception as exc:
                        last_error = self._vault.redact(str(exc))
                if not last_error:
                    alert_hint = await extract_visible_page_alerts(page)
                    last_error = (
                        f'Could not locate or interact with "{active_step.target_description}" at {page.url} '
                        f"(Low decision confidence conf={confidence:.2f}, presence={present_prob:.2f}"
                        + (f"; page alert: {self._vault.redact(alert_hint)}" if alert_hint else "")
                        + ")"
                    )

            await page.wait_for_timeout(max(250, min(1_200, latest_cond.recommended_wait_ms)))

        # Retry exhausted -> try final Playwright scroll/DOM scan without consuming extra step budget
        await self._check_control()

        suggestion = FallbackSuggestion(found=False)
        snapshot_text, nodes = await self._browser.get_aria_snapshot(page)
        pw_final = await self._try_playwright_rescue(
            page, active_step, decided_action=active_step.action_hint, nodes=nodes
        )
        if pw_final is not None:
            suggestion = FallbackSuggestion(
                found=True,
                action=active_step.action_hint,
                locator=pw_final,
                confidence=0.88,
                reasoning="Playwright DOM semantic match resolved target without screenshots.",
            )
        elif self._use_vision_fallback:
            masked_bytes = await self._browser.capture_masked_screenshot(page)
            suggestion = await self._fallback.suggest(
                step=active_step,
                snapshot_text=snapshot_text,
                nodes=nodes,
                masked_png=masked_bytes,
                url=page.url,
            )
            if self._budgets is not None:
                self._budgets.record_cost(0.005)
        used_fallback = True

        if suggestion.found:
            try:
                validate_action_policy(
                    suggestion.action,
                    description=f"{active_step.title} {active_step.intent} {active_step.target_description}",
                    confirmed=active_step.confirmed,
                )
                selected_val = None
                if suggestion.ref:
                    structured_locator = await normalize_ref_to_locator(page, suggestion.ref)
                    selected_val = await self._execute_on_locator(
                        page, suggestion.action, structured_locator, active_step, suggestion.input_value
                    )
                elif suggestion.locator is not None:
                    structured_locator = suggestion.locator
                    selected_val = await self._execute_on_locator(
                        page, suggestion.action, structured_locator, active_step, suggestion.input_value
                    )
                elif suggestion.click_x_norm is not None and suggestion.click_y_norm is not None:
                    x = suggestion.click_x_norm * self._browser.viewport_width
                    y = suggestion.click_y_norm * self._browser.viewport_height
                    await page.mouse.click(x, y)
                recorded_step = (
                    active_step.model_copy(update={"input_value": selected_val})
                    if selected_val
                    else active_step
                )

                post_cond = (
                    await collector.wait_for_stable_state(max_wait_ms=5_000)
                    if collector is not None
                    else PageConditionSummary(url=page.url)
                )
                verified, verify_score = await self._verify_step(
                    page, active_step, suggestion.action, structured_locator, url_before=url_before
                )
                if verified:
                    shot_path = await self._save_screenshot(page, step.id, "explore_fallback")
                    await self._emit(
                        "step.verified",
                        run_id,
                        step.id,
                        {
                            "phase": "explore",
                            "order": step.order,
                            "title": active_step.title,
                            "action": suggestion.action,
                            "used_fallback": True,
                            "score": round(verify_score, 3),
                            "screenshot": shot_path,
                            "total_steps": total_steps,
                            "completed_steps": (completed_steps + 1) if completed_steps is not None else None,
                        },
                    )
                    return (
                        _build_trace_step(
                            step=recorded_step,
                            action=suggestion.action,
                            url_before=url_before,
                            url_after=page.url,
                            chosen_ref=suggestion.ref,
                            locator=structured_locator,
                            confidence=suggestion.confidence,
                            used_fallback=True,
                            verified=True,
                            verify_score=verify_score,
                            screenshot_path=shot_path,
                            measured_settle_ms=max(latest_cond.dom_settled_ms, post_cond.dom_settled_ms),
                            network_latency_ms=max(latest_cond.max_api_ms, post_cond.max_api_ms),
                            condition_matched=matched_branch.condition if matched_branch else None,
                            performance_tier=post_cond.performance_tier,
                        ),
                        matched_branch,
                    )
                last_error = await self._format_verify_failure(page, verify_score, active_step)
            except (PolicyViolationError, HandoffRequiredError):
                raise
            except Exception as exc:
                last_error = self._vault.redact(str(exc))

        # Adaptive re-planning when enabled before escalating to human handoff
        err_msg = last_error or "Unable to locate or verify step target"
        shot_path = await self._save_screenshot(page, step.id, "explore_failed")
        await self._emit(
            "step.failed",
            run_id,
            step.id,
            {
                "order": step.order,
                "title": active_step.title,
                "phase": "explore",
                "error": err_msg,
                "screenshot": shot_path,
                "total_steps": total_steps,
            },
        )
        if self._adaptive_replan and active_step.critical:
            raise ReplanRequiredError(
                err_msg,
                step_id=step.id,
                failed_step=active_step,
                aria_snapshot=snapshot_text,
                condition_summary=latest_cond,
                screenshot_path=shot_path,
            )

        # Fallback exhausted -> human handoff for critical steps, or record failure for non-critical
        if active_step.critical:
            await self._emit(
                "handoff.required",
                run_id,
                step.id,
                {"reason": err_msg, "screenshot": shot_path},
            )
            raise HandoffRequiredError(
                f"Step {step.id!r} requires human handoff: {err_msg}",
                step_id=step.id,
                screenshot_path=shot_path,
            )

        return (
            TraceStep(
                plan_step_id=step.id,
                order=step.order,
                title=active_step.title,
                action=decided_action,
                url_before=url_before,
                url_after=page.url,
                chosen_ref=chosen_ref,
                locator=structured_locator,
                input_value=active_step.input_value,
                input_mode=active_step.input_mode,
                chapter_id=active_step.chapter_id,
                confidence=confidence,
                used_fallback=used_fallback,
                verified=False,
                verification_score=verify_score,
                measured_settle_ms=latest_cond.dom_settled_ms,
                network_latency_ms=latest_cond.max_api_ms,
                condition_matched=matched_branch.condition if matched_branch else None,
                performance_tier=latest_cond.performance_tier,
                screenshot_path=shot_path,
                error=err_msg,
                critical=active_step.critical,
                confirmed=active_step.confirmed,
            ),
            matched_branch,
        )

    async def _try_playwright_rescue(
        self,
        page: Page,
        step: PlanStep,
        *,
        decided_action: StoryboardActionType,
        nodes: list[AriaNode],
    ) -> StructuredLocator | None:
        """Resolve an interactive Playwright locator using ARIA/DOM semantics with zero screenshots."""
        action = step.action_hint if step.action_hint in {"fill", "click", "select"} else decided_action
        if action == "press":
            hint_txt = f"{step.title} {step.target_description}".lower()
            non_editable = any(
                phrase in hint_txt
                for phrase in ("not an editable", "not editable", "scroll container", "scrollable", "sidebar", "nav")
            )
            if not non_editable and any(k in hint_txt for k in ("search", "input", "field", "box", "filter", "textbox")):
                action = "fill"
        return await find_playwright_locator(
            page,
            action=action,
            target_description=step.target_description,
            title=step.title,
            nodes=nodes,
        )

    async def _format_verify_failure(
        self, page: Page, verify_score: float, step: PlanStep | None = None
    ) -> str:
        alert_hint = await extract_visible_page_alerts(page)
        step_desc = ""
        if step is not None:
            expected_clean = (step.expected_outcome or "").replace(")", "").replace("(", "").strip()
            step_desc = f' for "{step.title}"' + (f" — expected: {expected_clean}" if expected_clean else "")
        return (
            f"Verification failed{step_desc} at {page.url} (score={verify_score:.2f}"
            + (f"; page alert: {self._vault.redact(alert_hint)}" if alert_hint else "")
            + ")"
        )

    async def _dismiss_popup(self, page: Page, nodes: list[AriaNode]) -> bool:
        for node in nodes:
            if node.ref and node.role == "button" and any(
                k in node.name.lower() for k in ("accept", "dismiss", "close", "got it")
            ):
                try:
                    await page.get_by_ref(node.ref).click(timeout=2_000)
                    await page.wait_for_timeout(150)
                    return True
                except Exception:
                    continue
        return False

    async def _execute_on_locator(
        self,
        page: Page,
        action: StoryboardActionType,
        structured: StructuredLocator,
        step: PlanStep,
        override_value: str | None = None,
    ) -> str | None:
        loc = resolve_locator(page, structured)
        raw_input = override_value if override_value is not None else step.input_value
        selected_value: str | None = None

        await wait_for_ui_ready(page, max_wait_ms=2_500)

        if action == "click":
            already_open_picker = False
            if _is_open_picker_step(step):
                with contextlib.suppress(Exception):
                    expanded = await loc.first.evaluate(
                        """el => el ? (el.getAttribute('aria-expanded') === 'true' || el.getAttribute('data-state') === 'open') : false"""
                    )
                    already_open_picker = bool(expanded) or await _has_open_dropdown_popup(page)
            if not already_open_picker:
                with contextlib.suppress(Exception):
                    await loc.scroll_into_view_if_needed(timeout=1_500)
                await loc.click(timeout=8_000)
                if _is_close_picker_step(step) and await _has_open_dropdown_popup(page):
                    with contextlib.suppress(Exception):
                        await page.keyboard.press("Escape")
        elif action == "fill":
            cur_val, is_disabled = await read_control_value(loc)
            raw_clean = (raw_input or "").strip()
            if raw_clean and self._vault.contains_placeholder(raw_clean):
                try:
                    resolved = self._vault.resolve_text(raw_clean)
                except KeyError as exc:
                    raise HandoffRequiredError(
                        f"Missing credential in Credentials Vault: {exc.args[0]}",
                        step_id=step.id,
                    ) from exc
            elif not raw_clean or raw_clean.lower() in _EMPTY_INPUT_VALUES or raw_clean.lower() == "preloaded":
                if cur_val:
                    return cur_val
                dom_inferred = await infer_input_value_from_dom(
                    loc,
                    step_title=step.title,
                    target_description=step.target_description,
                    target_url=page.url,
                )
                resolved = dom_inferred or _generate_test_value_for_step(step, page.url)
                selected_value = resolved
            else:
                resolved = raw_input or ""

            if is_disabled and cur_val:
                return cur_val

            input_type = ""
            with contextlib.suppress(Exception):
                input_type = str(await loc.first.get_attribute("type") or "").strip().lower()

            iso_date, us_date = _normalize_date_variants(resolved)
            target_fill = resolved
            if us_date is not None:
                if input_type == "date":
                    target_fill = iso_date
                if cur_val and cur_val.strip() in {resolved.strip(), iso_date, us_date}:
                    return cur_val
            elif cur_val and cur_val.strip() == resolved.strip():
                return cur_val

            with contextlib.suppress(Exception):
                await loc.scroll_into_view_if_needed(timeout=1_500)
            with contextlib.suppress(Exception):
                await loc.fill("", timeout=3_000)

            try:
                await loc.fill(target_fill, timeout=8_000)
            except Exception:
                if us_date is not None and target_fill != us_date:
                    await loc.fill(us_date, timeout=8_000)
                    target_fill = us_date
                else:
                    raise

            if target_fill:
                actual_now = ""
                with contextlib.suppress(Exception):
                    actual_now = await loc.input_value(timeout=1_000)
                if us_date is not None and not actual_now and target_fill != us_date:
                    with contextlib.suppress(Exception):
                        await loc.fill(us_date, timeout=5_000)
                        actual_now = await loc.input_value(timeout=1_000)
                if actual_now != target_fill:
                    with contextlib.suppress(Exception):
                        await loc.evaluate(
                            """(el, val) => {
                                const proto = el.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
                                const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
                                if (setter) setter.call(el, val); else el.value = val;
                                if (el._valueTracker) el._valueTracker.setValue('');
                                el.dispatchEvent(new Event('input', {bubbles: true, composed: true}));
                                el.dispatchEvent(new Event('change', {bubbles: true, composed: true}));
                            }""",
                            target_fill,
                        )
        elif action == "select":
            selected_value = await select_dropdown_option(loc, raw_input or "", timeout_ms=8_000)
        elif action == "press":
            key_to_press = raw_input or "Enter"
            if _is_close_picker_step(step) and key_to_press.lower() in {"escape", "esc"}:
                if await _has_open_dropdown_popup(page):
                    await page.keyboard.press("Escape")
            else:
                with contextlib.suppress(Exception):
                    await loc.scroll_into_view_if_needed(timeout=1_500)
                await loc.press(key_to_press, timeout=5_000)
                scroll_key = key_to_press.lower()
                if scroll_key in {"end", "home", "pagedown", "pageup", "arrowdown", "arrowup"}:
                    with contextlib.suppress(Exception):
                        await loc.first.evaluate(
                            """(el, key) => {
                                const findScrollable = (start) => {
                                    let cur = start;
                                    while (cur && cur !== document.body) {
                                        const st = window.getComputedStyle(cur);
                                        const oy = st.overflowY || '';
                                        if ((oy === 'auto' || oy === 'scroll' || oy === 'overlay') && cur.scrollHeight > cur.clientHeight + 4) {
                                            return cur;
                                        }
                                        cur = cur.parentElement;
                                    }
                                    const scope = start.closest('[role="dialog"], [role="alertdialog"], aside, nav, [data-sidebar="content"]') || document;
                                    const cands = [...scope.querySelectorAll('*')].filter(n => {
                                        const st = window.getComputedStyle(n);
                                        const oy = st.overflowY || '';
                                        return (oy === 'auto' || oy === 'scroll' || oy === 'overlay') && n.scrollHeight > n.clientHeight + 4;
                                    });
                                    return cands[0] || document.scrollingElement || document.documentElement;
                                };
                                const sc = findScrollable(el);
                                if (!sc) return;
                                if (key === 'end') sc.scrollTop = sc.scrollHeight;
                                else if (key === 'home') sc.scrollTop = 0;
                                else if (key === 'pagedown') sc.scrollTop += Math.max(240, Math.round(sc.clientHeight * 0.8));
                                else if (key === 'pageup') sc.scrollTop -= Math.max(240, Math.round(sc.clientHeight * 0.8));
                                else if (key === 'arrowdown') sc.scrollTop += 80;
                                else if (key === 'arrowup') sc.scrollTop -= 80;
                            }""",
                            scroll_key,
                        )
        elif action == "scroll":
            await loc.scroll_into_view_if_needed(timeout=5_000)
        elif action in {"wait_for", "assert"}:
            await loc.wait_for(state="visible", timeout=8_000)
        else:
            await loc.click(timeout=8_000)

        await page.wait_for_timeout(200)
        return selected_value

    async def _verify_step(
        self,
        page: Page,
        step: PlanStep,
        action: StoryboardActionType,
        structured: StructuredLocator | None,
        *,
        url_before: str | None = None,
    ) -> tuple[bool, float]:
        # 1. Deterministic checks first
        await wait_for_ui_ready(page, max_wait_ms=4_500)

        dialog_expected_closed = any(
            k in f"{step.target_description} {step.expected_outcome}".lower()
            for k in (
                "dialog closes",
                "dialog is closed",
                "form closes",
                "modal closes",
                "dialog disappears",
                "modal disappears",
            )
        )
        if dialog_expected_closed:
            has_open_modal = await page.evaluate(
                """() => [...document.querySelectorAll('[role="dialog"], [role="alertdialog"], [aria-modal="true"]')].some(el => {
                    const st = window.getComputedStyle(el);
                    const r = el.getBoundingClientRect();
                    return st.display !== 'none' && st.visibility !== 'hidden' && r.width > 10 && r.height > 10;
                })"""
            )
            if has_open_modal:
                return False, 0.08
            alert_after_close = await extract_visible_page_alerts(page)
            has_err_alert = bool(
                alert_after_close
                and any(
                    e in alert_after_close.lower()
                    for e in ("invalid", "incorrect", "failed", "required", "error", "unauthorized")
                )
            )
            if not has_err_alert:
                return True, 0.96

        if action == "fill" and structured is not None:
            try:
                val = await resolve_locator(page, structured).input_value(timeout=2_000)
                if val:
                    return True, 0.98
            except Exception:
                pass

        if action == "select" and structured is not None:
            try:
                sel_text, _ = await read_control_value(resolve_locator(page, structured))
                if sel_text and not await _has_open_dropdown_popup(page):
                    return True, 0.97
            except Exception:
                pass

        if action == "click" and structured is not None:
            try:
                checked_selected = await resolve_locator(page, structured).first.evaluate(
                    """el => {
                        if (!el) return false;
                        const role = (el.getAttribute('role') || '').toLowerCase();
                        const chk = el.type === 'checkbox' ? Boolean(el.checked) : false;
                        const ariaChk = el.getAttribute('aria-checked') === 'true' || el.getAttribute('data-state') === 'checked';
                        const ariaSel = el.getAttribute('aria-selected') === 'true';
                        if (chk || ariaChk || ariaSel) return true;
                        const innerInp = el.querySelector && el.querySelector('input[type="checkbox"]:checked, [aria-checked="true"], [data-state="checked"]');
                        return Boolean(innerInp) || (['option', 'menuitemcheckbox', 'checkbox'].includes(role) && Boolean(el.getAttribute('data-selected') === 'true'));
                    }"""
                )
                if checked_selected:
                    return True, 0.96
            except Exception:
                pass

        if _is_open_picker_step(step):
            has_popup = await _has_open_dropdown_popup(page)
            has_expanded = False
            if structured is not None:
                with contextlib.suppress(Exception):
                    has_expanded = bool(
                        await resolve_locator(page, structured).first.evaluate(
                            "el => el ? (el.getAttribute('aria-expanded') === 'true' || el.getAttribute('data-state') === 'open') : false"
                        )
                    )
            if has_popup or has_expanded:
                return True, 0.96

        if action in {"press", "scroll"}:
            vis_match = re.search(
                r"^\s*([A-Z][A-Za-z0-9 _/-]{1,32}?)(?:\s+under\s+[A-Z][A-Za-z0-9 _/-]+)?\s+is\s+(?:visible|shown|in view|displayed)",
                step.expected_outcome.strip(),
            )
            if vis_match:
                target_lbl = vis_match.group(1).strip()
                with contextlib.suppress(Exception):
                    scope = page.locator("[role='dialog'], [role='alertdialog']").last
                    if await scope.count() == 0:
                        scope = page.locator("body")
                    cand = scope.get_by_role("button", name=target_lbl).or_(
                        scope.get_by_role("link", name=target_lbl)
                    ).or_(scope.get_by_text(target_lbl, exact=False)).first
                    if await cand.count() > 0:
                        with contextlib.suppress(Exception):
                            await cand.scroll_into_view_if_needed(timeout=1_200)
                        if await cand.is_visible():
                            return True, 0.94

        quoted = _QUOTED_STR_RE.findall(step.expected_outcome)
        for q_text in quoted:
            try:
                await page.get_by_text(q_text).first.wait_for(state="visible", timeout=4_500)
                return True, 0.99
            except Exception:
                pass

        if step.action_hint in {"wait_for", "assert"} and any(
            k in f"{step.title} {step.target_description} {step.expected_outcome}".lower()
            for k in ("row", "table", "record", "result", "list")
        ):
            row_search_text = f"{step.title} {step.target_description} {step.expected_outcome}"
            code_tokens = re.findall(
                r"\b[A-Za-z]+[-_]?\d+[A-Za-z0-9-]*\b",
                row_search_text,
            )
            proper_phrases = re.findall(
                r"\b[A-Z][a-zA-Z0-9]{2,}(?:\s+[A-Z][a-zA-Z0-9]{2,}){1,3}\b",
                row_search_text,
            )
            skip_phrases = {"Customer Name", "Customer Code", "Customers List", "Saved Customer", "Show Saved"}
            entity_candidates = [*code_tokens[:2], *[p for p in proper_phrases if p not in skip_phrases][:2]]
            for tok in entity_candidates:
                try:
                    row_loc = page.locator("tr, [role='row']").filter(has_text=tok).first
                    if await row_loc.is_visible():
                        return True, 0.96
                except Exception:
                    continue

        # Wait briefly for slow UI updates or SPA redirects before Noul verification
        if step.action_hint in {"wait_for", "assert", "click", "press"} or action in {"wait_for", "assert", "click", "press"}:
            with contextlib.suppress(Exception):
                await page.wait_for_load_state("domcontentloaded", timeout=2_500)
            step_ctx = f"{step.title} {step.intent} {step.target_description} {step.expected_outcome}".lower()
            expects_transition = action == "click" and any(
                k in step_ctx
                for k in ("sign in", "log in", "login", "submit", "save", "create", "confirm", "continue", "dashboard")
            )
            if expects_transition and url_before is not None:
                for _ in range(14):
                    await asyncio.sleep(0.25)
                    if page.url != url_before:
                        return True, 0.94
                    alert_now = await extract_visible_page_alerts(page)
                    if alert_now and any(
                        e in alert_now.lower() for e in ("invalid", "incorrect", "failed", "required", "error", "unauthorized")
                    ):
                        break
            else:
                await asyncio.sleep(0.5)

        if action == "click" and url_before is not None and page.url != url_before:
            return True, 0.92
        if _is_close_picker_step(step) and not await _has_open_dropdown_popup(page):
            return True, 0.92

        # 2. Noul verification check
        snap, _ = await self._browser.get_aria_snapshot(page)
        try:
            body_text = await page.locator("body").inner_text(timeout=2_000)
        except Exception:
            body_text = ""

        res = await self._decision_client.decide(
            {
                "url": page.url,
                "step_title": step.title,
                "expected_outcome": step.expected_outcome,
                "aria_snapshot": compact_aria_snapshot(snap, 16_000),
                "page_text": body_text[:4000],
            },
            {"step_done": NoulQuestion(instructions=_FIXED_DONE_Q)},
        )
        ans = res.answers.get("step_done")
        score = ans.noul if isinstance(ans, NoulResult) else 0.0
        passive_view = (
            step.action_hint in {"scroll", "wait_for"}
            or (
                step.action_hint == "assert"
                and step.title.lower().strip().startswith(
                    ("review ", "view ", "observe ", "inspect ", "verify ", "confirm ", "check ")
                )
            )
        )
        if action == "press":
            alert_after = await extract_visible_page_alerts(page)
            has_press_err = bool(
                alert_after
                and any(e in alert_after.lower() for e in ("invalid", "incorrect", "failed", "required", "error", "unauthorized"))
            )
            if not quoted and not has_press_err and len(body_text.strip()) > 20 and score >= 0.30:
                return True, max(score, self._thresholds.verify)
        if passive_view and not quoted and len(body_text.strip()) > 20 and score >= 0.30:
            if step.action_hint == "assert":
                alert_after = await extract_visible_page_alerts(page)
                has_assert_err = bool(
                    alert_after
                    and any(
                        e in alert_after.lower()
                        for e in ("invalid", "incorrect", "failed", "required", "error", "unauthorized")
                    )
                )
                if not has_assert_err:
                    return True, max(score, self._thresholds.verify)
            else:
                return True, max(score, self._thresholds.verify)
        return score >= self._thresholds.verify, score

    async def _save_screenshot(self, page: Page, step_id: str, tag: str) -> str | None:
        if not self._capture_screenshots or self._artifact_dir is None:
            return None
        path = self._artifact_dir / "screenshots" / f"{step_id}_{tag}.png"
        await self._browser.capture_masked_screenshot(page, path=path)
        return str(path)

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


def _build_trace_step(
    *,
    step: PlanStep,
    action: StoryboardActionType,
    url_before: str,
    url_after: str,
    chosen_ref: str | None,
    locator: StructuredLocator | None,
    confidence: float,
    used_fallback: bool,
    verified: bool,
    verify_score: float,
    screenshot_path: str | None,
    measured_settle_ms: int | None = None,
    network_latency_ms: int | None = None,
    condition_matched: str | None = None,
    performance_tier: PerformanceTier | None = None,
) -> TraceStep:
    quoted = _QUOTED_STR_RE.findall(step.expected_outcome)
    return TraceStep(
        plan_step_id=step.id,
        order=step.order,
        title=step.title,
        action=action,
        url_before=url_before,
        url_after=url_after,
        chosen_ref=chosen_ref,
        locator=locator,
        input_value=step.input_value,
        input_mode=step.input_mode,
        chapter_id=step.chapter_id,
        expected_text=quoted[0] if quoted else None,
        confidence=confidence,
        used_fallback=used_fallback,
        verified=verified,
        verification_score=verify_score,
        measured_settle_ms=measured_settle_ms,
        network_latency_ms=network_latency_ms,
        condition_matched=condition_matched,
        performance_tier=performance_tier,
        screenshot_path=screenshot_path,
        critical=step.critical,
        confirmed=step.confirmed,
    )
