"""Repair service: re-explores a failed replay step and patches the Storyboard for retake."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.agents.explorer import ExplorerAgent
from app.core.allowlist import validate_url_allowed
from app.core.logging import get_logger
from app.models.plan import Plan, PlanStep
from app.models.storyboard import Storyboard, StoryboardStep
from app.services.browser import BrowserService, resolve_locator
from app.services.compiler import StoryboardCompilationError, patch_storyboard_step
from app.services.secrets import SecretVault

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

            for sb_step in ordered:
                if sb_step.id == failed_step.id:
                    break
                if sb_step.action in {"chapter", "pause"}:
                    continue
                await _replay_prefix_step(page, sb_step, self._vault, self._allowed_domains)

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
    loc = resolve_locator(page, step.locator)
    if step.action == "click":
        await loc.click(timeout=step.timeout_ms)
    elif step.action == "fill":
        raw = step.value or ""
        val = vault.resolve_text(raw) if vault.contains_placeholder(raw) else raw
        await loc.fill(val, timeout=step.timeout_ms)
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
    elif step.action == "scroll":
        await loc.scroll_into_view_if_needed(timeout=step.timeout_ms)
