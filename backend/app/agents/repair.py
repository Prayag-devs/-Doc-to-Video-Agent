"""Repair service: re-explores a failed replay step and patches the Storyboard for retake."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any

from app.agents.explorer import ExplorerAgent
from app.core.allowlist import validate_url_allowed
from app.core.logging import get_logger
from app.models.plan import Plan, PlanStep
from app.models.storyboard import Storyboard, StoryboardStep
from app.services.browser import BrowserService, resolve_locator, select_dropdown_option
from app.services.compiler import StoryboardCompilationError, patch_storyboard_step
from app.services.recorder import _is_open_toggle_step, _wait_visible_or_retoggle_parent
from app.services.secrets import SecretVault
from app.services.telemetry import wait_for_ui_ready

logger = get_logger("repair")


class RepairError(RuntimeError):
    """Raised when a failed replay step cannot be repaired."""


class RepairService:
    """Repairs a failed StoryboardStep via ExplorerAgent and patches the Storyboard."""

    def __init__(
        self,
        *,
        browser: BrowserService,
        explorer: ExplorerAgent,
        vault: SecretVault,
        allowed_domains: Sequence[str],
    ) -> None:
        self._browser = browser
        self._explorer = explorer
        self._vault = vault
        self._allowed_domains = list(allowed_domains)

    async def repair_failed_step(
        self,
        *,
        run_id: str,
        plan: Plan,
        storyboard: Storyboard,
        failed_step: StoryboardStep,
        storage_state: dict[str, Any] | None = None,
    ) -> Storyboard:
        """Replay preceding steps off-camera, re-explore `failed_step`, and patch `storyboard`."""
        plan_step = _find_plan_step(plan, failed_step)
        if plan_step is None:
            raise RepairError(
                f"Cannot repair storyboard step {failed_step.id!r}: no matching PlanStep found."
            )

        context = await self._browser.new_context(
            storage_state=storage_state  # type: ignore[arg-type]
        )
        try:
            page = await context.new_page()
            await self._browser.register_popup_handlers(page)

            ordered = sorted(storyboard.steps, key=lambda s: s.order)
            initial_url = validate_url_allowed(storyboard.target_url, self._allowed_domains)
            await page.goto(initial_url, wait_until="domcontentloaded")

            prev_sb: StoryboardStep | None = None
            for sb_step in ordered:
                if sb_step.id == failed_step.id:
                    break
                if sb_step.action in {"chapter", "pause"}:
                    continue
                if not sb_step.critical:
                    with contextlib.suppress(Exception):
                        await _replay_prefix_step(page, sb_step, self._vault, self._allowed_domains, prev_step=prev_sb)
                else:
                    await _replay_prefix_step(page, sb_step, self._vault, self._allowed_domains, prev_step=prev_sb)
                prev_sb = sb_step

            repaired_trace = await self._explorer.explore_single_step_on_page(
                run_id=run_id,
                page=page,
                step=plan_step,
            )
            if not repaired_trace.verified or repaired_trace.locator is None:
                raise RepairError(
                    f"Repair exploration did not produce a verified locator for step {plan_step.id!r}."
                )

            try:
                return patch_storyboard_step(
                    storyboard,
                    plan_step_id=plan_step.id,
                    new_locator=repaired_trace.locator,
                    new_action=repaired_trace.action,
                    new_value=repaired_trace.input_value,
                )
            except StoryboardCompilationError as exc:
                raise RepairError(str(exc)) from exc
        finally:
            await context.close()


def _find_plan_step(plan: Plan, sb_step: StoryboardStep) -> PlanStep | None:
    if sb_step.plan_step_id is not None:
        for step in plan.steps:
            if step.id == sb_step.plan_step_id:
                return step
    return None


async def _replay_prefix_step(
    page: Any,
    step: StoryboardStep,
    vault: SecretVault,
    allowed_domains: Sequence[str],
    *,
    prev_step: StoryboardStep | None = None,
) -> None:
    if step.action == "goto":
        url = validate_url_allowed(step.url or step.value or "", allowed_domains)
        await page.goto(url, wait_until="domcontentloaded", timeout=step.timeout_ms)
        return
    if step.action == "assert":
        if step.expected_text:
            await page.get_by_text(step.expected_text).first.wait_for(state="visible", timeout=4_000)
        return
    if step.locator is None:
        return
    await wait_for_ui_ready(page, max_wait_ms=2_500)
    loc = resolve_locator(page, step.locator)
    with contextlib.suppress(Exception):
        await loc.scroll_into_view_if_needed(timeout=1_500)
    if step.action == "click":
        await _wait_visible_or_retoggle_parent(page, loc, timeout_ms=min(step.timeout_ms, 5_000), prev_step=prev_step)
        already_expanded = False
        if _is_open_toggle_step(step):
            with contextlib.suppress(Exception):
                already_expanded = (await loc.first.get_attribute("aria-expanded")) == "true"
        if not already_expanded:
            await loc.click(timeout=min(step.timeout_ms, 5_000))
    elif step.action == "fill":
        raw = step.value or ""
        val = vault.resolve_text(raw) if vault.contains_placeholder(raw) else raw
        await loc.fill(val, timeout=min(step.timeout_ms, 5_000))
    elif step.action == "select":
        opt = step.value or ""
        await select_dropdown_option(loc, opt, timeout_ms=step.timeout_ms)
    elif step.action == "press":
        press_key = step.value or "Enter"
        if press_key.lower() in {"escape", "esc"} or any(
            kw in (step.description or "").lower()
            for kw in ("close", "dismiss", "picker", "dropdown", "popover")
        ):
            await page.keyboard.press(press_key)
        else:
            await loc.press(press_key, timeout=step.timeout_ms)
    elif step.action == "wait_for":
        await loc.wait_for(state="visible", timeout=step.timeout_ms)
    elif step.action == "scroll":
        await loc.scroll_into_view_if_needed(timeout=step.timeout_ms)
