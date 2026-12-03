"""Unrecorded Explorer agent implementing Observe -> Decide -> Act -> Verify."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from playwright.async_api import Page

from app.agents.fallback import FallbackSuggestion, StubVisionFallback, VisionFallback
from app.core.allowlist import PolicyViolationError, validate_action_policy, validate_url_allowed
from app.core.budgets import BudgetTracker
from app.core.logging import get_logger, log_context
from app.core.thresholds import Thresholds
from app.models.decisions import (
    BoxQuestion,
    BoxResult,
    ChoiceQuestion,
    ChoiceResult,
    DecisionImage,
    DecisionQuestion,
    NoulQuestion,
    NoulResult,
)
from app.models.plan import Plan, PlanStep
from app.models.run import EventType, SSEEventMessage
from app.models.storyboard import ExplorationTrace, StoryboardActionType, StructuredLocator, TraceStep
from app.services.browser import (
    AriaNode,
    BrowserService,
    build_ref_criteria,
    normalize_ref_to_locator,
    resolve_locator,
)
from app.services.decision_client import DecisionClient, validate_decision_image
from app.services.secrets import SecretVault

logger = get_logger("explorer")

EventSink = Callable[[SSEEventMessage], Awaitable[None] | None]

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
_FIXED_DONE_Q = "Has the expected outcome for the current step occurred?"
_FIXED_BOX_Q = "Locate the target UI element described in the current step state."
_QUOTED_STR_RE = re.compile(r'["\']([^"\']+)["\']')


class HandoffRequiredError(RuntimeError):
    """Raised when exploration encounters CAPTCHA, 2FA, unconfirmed action, or low confidence."""

    def __init__(self, reason: str, *, step_id: str | None = None, screenshot_path: str | None = None) -> None:
        self.reason = reason
        self.step_id = step_id
        self.screenshot_path = screenshot_path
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

    async def explore_plan(
        self,
        *,
        run_id: str,
        plan: Plan,
        storage_state: dict[str, Any] | None = None,
        start_step_index: int = 0,
        start_url: str | None = None,
    ) -> ExplorationTrace:
        """Explore `plan.steps` starting from `start_step_index` and return an ExplorationTrace."""
        entry_url = validate_url_allowed(start_url or plan.target_url, self._allowed_domains)
        context = await self._browser.new_context(
            storage_state=storage_state  # type: ignore[arg-type]
        )
        trace_steps: list[TraceStep] = []

        try:
            page = await context.new_page()
            await self._browser.register_popup_handlers(page)
            await page.goto(entry_url, wait_until="domcontentloaded")
            await page.wait_for_timeout(150)

            for step in plan.steps[start_step_index:]:
                with log_context(run_id=run_id, step_id=step.id):
                    trace_step = await self._explore_single_step(run_id, page, step)
                    trace_steps.append(trace_step)
        finally:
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
            return await self._explore_single_step(run_id, page, step)

    async def _explore_single_step(self, run_id: str, page: Page, step: PlanStep) -> TraceStep:
        if self._budgets is not None:
            self._budgets.record_step()

        await self._emit(
            "step.started",
            run_id,
            step.id,
            {"order": step.order, "title": step.title, "phase": "explore"},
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
            shot_path = await self._save_screenshot(page, step.id, "explore")
            await self._emit("step.verified", run_id, step.id, {"action": "goto", "url": page.url})
            return TraceStep(
                plan_step_id=step.id,
                order=step.order,
                title=step.title,
                action="goto",
                url_before=url_before,
                url_after=page.url,
                input_value=target_url,
                expected_url_contains=target_url,
                confidence=1.0,
                verified=True,
                verification_score=1.0,
                screenshot_path=shot_path,
                critical=step.critical,
                confirmed=step.confirmed,
            )

        last_error: str | None = None
        used_fallback = False
        chosen_ref: str | None = None
        structured_locator: StructuredLocator | None = None
        decided_action: StoryboardActionType = step.action_hint
        confidence = 0.0
        verified = False
        verify_score = 0.0
        shot_path = None
        url_before = page.url

        # Attempt 1 + 1 retry before VisionFallback
        for attempt_idx in range(2):
            if self._budgets is not None:
                self._budgets.record_attempt(step.id)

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

            ref_criteria = build_ref_criteria(nodes)
            state_payload: dict[str, Any] = {
                "url": page.url,
                "step_title": step.title,
                "step_intent": step.intent,
                "target_description": step.target_description,
                "action_hint": step.action_hint,
                "expected_outcome": step.expected_outcome,
                "aria_snapshot": snapshot_text[:12000],
            }
            questions: dict[str, DecisionQuestion] = {
                "action": ChoiceQuestion(instructions=_FIXED_ACTION_Q, criteria=_FIXED_ACTION_CRITERIA),
                "popup_present": NoulQuestion(instructions=_FIXED_POPUP_Q),
                "target_present": NoulQuestion(instructions=_FIXED_PRESENT_Q),
                "step_done": NoulQuestion(instructions=_FIXED_DONE_Q),
            }
            if ref_criteria:
                questions["ref"] = ChoiceQuestion(instructions=_FIXED_REF_Q, criteria=ref_criteria)

            batch = await self._decision_client.decide(state_payload, questions)
            if self._budgets is not None:
                self._budgets.record_cost(0.002)

            popup_ans = batch.answers.get("popup_present")
            if isinstance(popup_ans, NoulResult) and popup_ans.noul >= self._thresholds.popup:
                dismissed = await self._dismiss_popup(page, nodes)
                if dismissed:
                    snapshot_text, nodes = await self._browser.get_aria_snapshot(page)
                    ref_criteria = build_ref_criteria(nodes)
                    state_payload["aria_snapshot"] = snapshot_text[:12000]
                    if ref_criteria:
                        questions["ref"] = ChoiceQuestion(instructions=_FIXED_REF_Q, criteria=ref_criteria)
                    batch = await self._decision_client.decide(state_payload, questions)

            action_ans = batch.answers.get("action")
            ref_ans = batch.answers.get("ref")
            present_ans = batch.answers.get("target_present")

            action_conf = action_ans.confidence if isinstance(action_ans, ChoiceResult) else 0.0
            ref_conf = ref_ans.confidence if isinstance(ref_ans, ChoiceResult) else 0.0
            present_prob = present_ans.noul if isinstance(present_ans, NoulResult) else 0.0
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
                },
            )

            decided_action = (
                action_ans.choice  # type: ignore[assignment]
                if isinstance(action_ans, ChoiceResult) and action_ans.choice in _FIXED_ACTION_CRITERIA
                else step.action_hint
            )
            validate_action_policy(
                decided_action,
                description=f"{step.title} {step.intent} {step.target_description}",
                confirmed=step.confirmed,
            )

            chosen_ref = ref_ans.choice if isinstance(ref_ans, ChoiceResult) else None
            if (
                chosen_ref
                and confidence >= self._thresholds.act
                and present_prob >= self._thresholds.presence
            ):
                try:
                    structured_locator = await normalize_ref_to_locator(page, chosen_ref)
                    await self._execute_on_locator(page, decided_action, structured_locator, step)
                    await self._emit(
                        "step.action",
                        run_id,
                        step.id,
                        {"action": decided_action, "locator": structured_locator.model_dump(mode="json")},
                    )
                    verified, verify_score = await self._verify_step(page, step, decided_action, structured_locator)
                    if verified:
                        shot_path = await self._save_screenshot(page, step.id, "explore_ok")
                        await self._emit(
                            "step.verified",
                            run_id,
                            step.id,
                            {"score": round(verify_score, 3), "screenshot": shot_path},
                        )
                        return _build_trace_step(
                            step=step,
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
                        )
                    last_error = f"Verification failed (score={verify_score:.2f})"
                except PolicyViolationError:
                    raise
                except Exception as exc:
                    last_error = self._vault.redact(str(exc))
            else:
                # Rescue check via Box + paired Noul presence when confidence/presence is marginal
                box_ok = await self._try_box_rescue(page, step, state_payload)
                if box_ok is not None:
                    verified, verify_score = await self._verify_step(page, step, decided_action, None)
                    if verified:
                        shot_path = await self._save_screenshot(page, step.id, "explore_box")
                        await self._emit("step.verified", run_id, step.id, {"score": round(verify_score, 3)})
                        return _build_trace_step(
                            step=step,
                            action=decided_action,
                            url_before=url_before,
                            url_after=page.url,
                            chosen_ref=None,
                            locator=box_ok,
                            confidence=confidence,
                            used_fallback=False,
                            verified=True,
                            verify_score=verify_score,
                            screenshot_path=shot_path,
                        )
                last_error = f"Low decision confidence (conf={confidence:.2f}, presence={present_prob:.2f})"

            await page.wait_for_timeout(250)

        # Retry exhausted -> invoke VisionFallback (gpt-6.1-terra with masked screenshot)
        if self._budgets is not None:
            self._budgets.record_attempt(step.id)

        masked_bytes = await self._browser.capture_masked_screenshot(page)
        snapshot_text, nodes = await self._browser.get_aria_snapshot(page)
        suggestion: FallbackSuggestion = await self._fallback.suggest(
            step=step,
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
                    description=f"{step.title} {step.intent} {step.target_description}",
                    confirmed=step.confirmed,
                )
                if suggestion.ref:
                    structured_locator = await normalize_ref_to_locator(page, suggestion.ref)
                    await self._execute_on_locator(page, suggestion.action, structured_locator, step, suggestion.input_value)
                elif suggestion.locator is not None:
                    structured_locator = suggestion.locator
                    await self._execute_on_locator(page, suggestion.action, structured_locator, step, suggestion.input_value)
                elif suggestion.click_x_norm is not None and suggestion.click_y_norm is not None:
                    x = suggestion.click_x_norm * self._browser.viewport_width
                    y = suggestion.click_y_norm * self._browser.viewport_height
                    await page.mouse.click(x, y)

                verified, verify_score = await self._verify_step(
                    page, step, suggestion.action, structured_locator
                )
                if verified:
                    shot_path = await self._save_screenshot(page, step.id, "explore_fallback")
                    await self._emit(
                        "step.verified",
                        run_id,
                        step.id,
                        {"used_fallback": True, "score": round(verify_score, 3), "screenshot": shot_path},
                    )
                    return _build_trace_step(
                        step=step,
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
                    )
            except PolicyViolationError:
                raise
            except Exception as exc:
                last_error = self._vault.redact(str(exc))

        # Vision fallback also failed -> human handoff for critical steps, or record failure for non-critical
        shot_path = await self._save_screenshot(page, step.id, "explore_failed")
        err_msg = last_error or "Unable to locate or verify step target"
        await self._emit("step.failed", run_id, step.id, {"error": err_msg, "screenshot": shot_path})
        if step.critical:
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

        return TraceStep(
            plan_step_id=step.id,
            order=step.order,
            title=step.title,
            action=decided_action,
            url_before=url_before,
            url_after=page.url,
            chosen_ref=chosen_ref,
            locator=structured_locator,
            input_value=step.input_value,
            confidence=confidence,
            used_fallback=used_fallback,
            verified=False,
            verification_score=verify_score,
            screenshot_path=shot_path,
            error=err_msg,
            critical=step.critical,
            confirmed=step.confirmed,
        )

    async def _try_box_rescue(
        self,
        page: Page,
        step: PlanStep,
        state_payload: dict[str, Any],
    ) -> StructuredLocator | None:
        """Box rescue MUST always be paired with a Noul presence question."""
        raw_png = await self._browser.capture_masked_screenshot(page)
        img: DecisionImage = validate_decision_image("viewport", raw_png)
        box_batch = await self._decision_client.decide(
            {**state_payload, "image": img.name},
            {
                "target_present": NoulQuestion(instructions=_FIXED_PRESENT_Q),
                "target_box": BoxQuestion(instructions=_FIXED_BOX_Q, image_name=img.name),
            },
            images=[img],
        )
        pres = box_batch.answers.get("target_present")
        box_ans = box_batch.answers.get("target_box")
        if not (isinstance(pres, NoulResult) and pres.noul >= self._thresholds.presence):
            return None
        if not isinstance(box_ans, BoxResult):
            return None
        if box_ans.confidence is not None and box_ans.confidence < self._thresholds.presence:
            return None
        cx = ((box_ans.box.left + box_ans.box.right) / 2.0) * self._browser.viewport_width
        cy = ((box_ans.box.top + box_ans.box.bottom) / 2.0) * self._browser.viewport_height
        await page.mouse.click(cx, cy)
        return None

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
    ) -> None:
        loc = resolve_locator(page, structured)
        raw_input = override_value if override_value is not None else step.input_value

        if action == "click":
            await loc.click(timeout=8_000)
        elif action == "fill":
            if raw_input is None:
                raise ValueError("fill action requires input_value")
            # Resolve secret placeholder strictly at fill time, never store resolved text
            resolved = self._vault.resolve_text(raw_input) if self._vault.contains_placeholder(raw_input) else raw_input
            await loc.fill(resolved, timeout=8_000)
        elif action == "select":
            if raw_input is None:
                raise ValueError("select action requires option value")
            try:
                await loc.select_option(label=raw_input, timeout=5_000)
            except Exception:
                await loc.select_option(value=raw_input, timeout=5_000)
        elif action == "press":
            await loc.press(raw_input or "Enter", timeout=5_000)
        elif action == "scroll":
            await loc.scroll_into_view_if_needed(timeout=5_000)
        elif action in {"wait_for", "assert"}:
            await loc.wait_for(state="visible", timeout=8_000)
        else:
            await loc.click(timeout=8_000)

        await page.wait_for_timeout(200)

    async def _verify_step(
        self,
        page: Page,
        step: PlanStep,
        action: StoryboardActionType,
        structured: StructuredLocator | None,
    ) -> tuple[bool, float]:
        # 1. Deterministic checks first
        if action == "fill" and structured is not None:
            try:
                val = await resolve_locator(page, structured).input_value(timeout=2_000)
                if val:
                    return True, 0.98
            except Exception:
                pass

        quoted = _QUOTED_STR_RE.findall(step.expected_outcome)
        for q_text in quoted:
            try:
                await page.get_by_text(q_text).first.wait_for(state="visible", timeout=2_500)
                return True, 0.99
            except Exception:
                pass

        # Wait briefly for slow UI updates (e.g., async buttons) before Noul verification
        if step.action_hint in {"wait_for", "assert", "click"}:
            await asyncio.sleep(0.45)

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
                "aria_snapshot": snap[:12000],
                "page_text": body_text[:4000],
            },
            {"step_done": NoulQuestion(instructions=_FIXED_DONE_Q)},
        )
        ans = res.answers.get("step_done")
        score = ans.noul if isinstance(ans, NoulResult) else 0.0
        return score >= self._thresholds.verify, score

    async def _save_screenshot(self, page: Page, step_id: str, tag: str) -> str | None:
        if self._artifact_dir is None:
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
        expected_text=quoted[0] if quoted else None,
        confidence=confidence,
        used_fallback=used_fallback,
        verified=verified,
        verification_score=verify_score,
        screenshot_path=screenshot_path,
        critical=step.critical,
        confirmed=step.confirmed,
    )
