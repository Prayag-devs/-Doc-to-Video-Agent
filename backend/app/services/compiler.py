"""Compiler turning an ExplorationTrace and Plan into a deterministic Storyboard."""

from __future__ import annotations

from app.core.allowlist import validate_action_policy
from app.models.plan import Plan, PlanStep
from app.models.storyboard import ExplorationTrace, Storyboard, StoryboardStep, StructuredLocator
from app.services.secrets import SecretVault
from app.services.telemetry import recommend_timings


class StoryboardCompilationError(ValueError):
    """Raised when an exploration trace cannot be safely compiled into a Storyboard."""


class StoryboardCompiler:
    """Compiles an ExplorationTrace into a zero-model deterministic Storyboard."""

    def __init__(
        self,
        *,
        viewport_width: int = 1920,
        viewport_height: int = 1080,
    ) -> None:
        self._viewport_width = viewport_width
        self._viewport_height = viewport_height

    def compile(
        self,
        *,
        trace: ExplorationTrace,
        plan: Plan,
        vault: SecretVault | None = None,
    ) -> Storyboard:
        """Compile verified trace steps into ordered deterministic StoryboardSteps."""
        plan_by_id: dict[str, PlanStep] = {s.id: s for s in plan.steps}
        sb_steps: list[StoryboardStep] = []
        order_counter = 1

        # Ensure the first deterministic step opens the target URL so screencast starts after first load
        first_is_goto = bool(trace.steps) and trace.steps[0].action == "goto"
        if not first_is_goto:
            sb_steps.append(
                StoryboardStep(
                    id=f"sb-{order_counter}",
                    plan_step_id=None,
                    order=order_counter,
                    action="goto",
                    description=f"Open {plan.target_url}",
                    url=plan.target_url,
                    wait_after_ms=350,
                    critical=True,
                    confirmed=True,
                )
            )
            order_counter += 1

        last_chapter_id: str | None = None
        for t_step in trace.steps:
            # Skip non-critical steps that failed during exploration so replay never stalls on known broken targets
            if not t_step.verified and not t_step.critical:
                continue
            p_step = plan_by_id.get(t_step.plan_step_id)
            chapter_id = (p_step.chapter_id if p_step else None) or t_step.chapter_id
            chapter_title = (p_step.chapter_title if p_step else None) or t_step.title
            chapter_desc = p_step.intent if p_step else t_step.title
            input_mode = p_step.input_mode if p_step else t_step.input_mode
            raw_narration = p_step.narration_text if p_step else None
            narration_text = (
                vault.redact(raw_narration)
                if (vault is not None and raw_narration is not None)
                else raw_narration
            )

            emit_chapter = chapter_id is None or chapter_id != last_chapter_id
            if emit_chapter:
                sb_steps.append(
                    StoryboardStep(
                        id=f"sb-{order_counter}",
                        plan_step_id=t_step.plan_step_id,
                        order=order_counter,
                        action="chapter",
                        description=f"Chapter: {chapter_title}",
                        chapter_title=chapter_title,
                        chapter_id=chapter_id,
                        chapter_description=chapter_desc,
                        narration_text=narration_text,
                        wait_after_ms=400,
                        critical=False,
                        confirmed=True,
                    )
                )
                order_counter += 1
                if chapter_id is not None:
                    last_chapter_id = chapter_id

            validate_action_policy(
                t_step.action,
                description=f"{t_step.title} {chapter_desc}",
                confirmed=t_step.confirmed,
            )

            sanitized_value = (
                vault.redact(t_step.input_value)
                if (vault is not None and t_step.input_value is not None and not SecretVault.contains_placeholder(t_step.input_value))
                else t_step.input_value
            )

            wait_after_ms = 350
            timeout_ms = 10_000
            if t_step.performance_tier is not None or t_step.measured_settle_ms is not None:
                wait_after_ms, timeout_ms = recommend_timings(
                    t_step.performance_tier or "normal",
                    measured_settle_ms=t_step.measured_settle_ms or 0,
                    max_api_ms=t_step.network_latency_ms or 0,
                    base_wait_ms=350,
                    base_timeout_ms=10_000,
                )

            sb_steps.append(
                StoryboardStep(
                    id=f"sb-{order_counter}",
                    plan_step_id=t_step.plan_step_id,
                    order=order_counter,
                    action=t_step.action,
                    description=t_step.title,
                    chapter_id=chapter_id,
                    locator=t_step.locator,
                    value=sanitized_value,
                    input_mode=input_mode,
                    url=sanitized_value if t_step.action == "goto" else None,
                    timeout_ms=timeout_ms,
                    wait_after_ms=wait_after_ms,
                    expected_text=t_step.expected_text,
                    expected_url_contains=t_step.expected_url_contains,
                    critical=t_step.critical,
                    confirmed=t_step.confirmed,
                )
            )
            order_counter += 1

            if t_step.expected_text or t_step.expected_url_contains:
                sb_steps.append(
                    StoryboardStep(
                        id=f"sb-{order_counter}",
                        plan_step_id=t_step.plan_step_id,
                        order=order_counter,
                        action="assert",
                        description=f"Verify {t_step.title}",
                        chapter_id=chapter_id,
                        expected_text=t_step.expected_text,
                        expected_url_contains=t_step.expected_url_contains,
                        timeout_ms=max(6_000, timeout_ms),
                        wait_after_ms=250,
                        critical=t_step.critical,
                        confirmed=True,
                    )
                )
                order_counter += 1

        storyboard = Storyboard(
            run_id=trace.run_id,
            target_url=trace.target_url,
            requires_auth=trace.requires_auth,
            viewport_width=self._viewport_width,
            viewport_height=self._viewport_height,
            steps=sb_steps,
        )

        if vault is not None:
            serialized = storyboard.model_dump_json()
            if vault.redact(serialized) != serialized:
                raise StoryboardCompilationError(
                    "Compiled storyboard contained an unredacted secret value; aborting compilation."
                )

        return storyboard


def patch_storyboard_step(
    storyboard: Storyboard,
    *,
    plan_step_id: str,
    new_locator: StructuredLocator | None,
    new_action: str | None = None,
    new_value: str | None = None,
) -> Storyboard:
    """Patch the action/locator of the storyboard step matching `plan_step_id` after repair."""
    updated_steps: list[StoryboardStep] = []
    patched = False
    for sb_step in storyboard.steps:
        if (
            sb_step.plan_step_id == plan_step_id
            and sb_step.action not in {"chapter", "assert", "pause"}
        ):
            updates: dict[str, object] = {}
            if new_locator is not None:
                updates["locator"] = new_locator
            if new_action is not None:
                updates["action"] = new_action
            if new_value is not None:
                updates["value"] = new_value
            updated_steps.append(sb_step.model_copy(update=updates))
            patched = True
        else:
            updated_steps.append(sb_step)

    if not patched:
        raise StoryboardCompilationError(
            f"Could not find patchable storyboard step for plan_step_id={plan_step_id!r}."
        )
    return storyboard.model_copy(update={"steps": updated_steps})
