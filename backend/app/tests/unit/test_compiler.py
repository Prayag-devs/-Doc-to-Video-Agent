"""Unit tests for Module 6: StoryboardCompiler and storyboard patching."""

from __future__ import annotations

import pytest

from app.models.plan import Plan, PlanStep
from app.models.storyboard import ExplorationTrace, Storyboard, StructuredLocator, TraceStep
from app.services.compiler import StoryboardCompilationError, StoryboardCompiler, patch_storyboard_step
from app.services.secrets import SecretVault


def test_compiler_builds_valid_roundtrip_storyboard_with_placeholders_only() -> None:
    vault = SecretVault({"password": "MyVerySecretPassword#99"})
    plan = Plan(
        id="plan-c1",
        target_url="http://127.0.0.1:8000/settings",
        requires_auth=True,
        steps=[
            PlanStep(
                id="s1",
                order=1,
                title="Enter Secret",
                intent="Fill API secret field",
                target_description="Password input",
                action_hint="fill",
                input_value="{{secret:password}}",
                expected_outcome="Secret filled",
                chapter_title="Configure Secret",
            ),
            PlanStep(
                id="s2",
                order=2,
                title="Save Settings",
                intent="Click Save Settings",
                target_description="Save Settings button",
                action_hint="click",
                expected_outcome='Shows "Settings saved"',
                chapter_title="Save Configuration",
            ),
        ],
    )
    trace = ExplorationTrace(
        run_id="run-c1",
        target_url="http://127.0.0.1:8000/settings",
        requires_auth=True,
        steps=[
            TraceStep(
                plan_step_id="s1",
                order=1,
                title="Enter Secret",
                action="fill",
                url_before="http://127.0.0.1:8000/settings",
                url_after="http://127.0.0.1:8000/settings",
                locator=StructuredLocator(strategy="get_by_label", value="Password"),
                input_value="{{secret:password}}",
                verified=True,
            ),
            TraceStep(
                plan_step_id="s2",
                order=2,
                title="Save Settings",
                action="click",
                url_before="http://127.0.0.1:8000/settings",
                url_after="http://127.0.0.1:8000/settings",
                locator=StructuredLocator(strategy="get_by_role", value="button", name="Save Settings"),
                expected_text="Settings saved",
                verified=True,
            ),
        ],
    )

    compiler = StoryboardCompiler(viewport_width=1920, viewport_height=1080)
    sb = compiler.compile(trace=trace, plan=plan, vault=vault)

    # Round-trip validation
    raw_json = sb.model_dump_json()
    assert "MyVerySecretPassword#99" not in raw_json
    assert "{{secret:password}}" in raw_json
    assert Storyboard.model_validate_json(raw_json) == sb

    # Verify chapters, goto, fill, click, assert ordering
    actions = [s.action for s in sb.steps]
    assert actions == ["goto", "chapter", "fill", "chapter", "click", "assert"]

    # Patch locator after simulated repair
    patched = patch_storyboard_step(
        sb,
        plan_step_id="s2",
        new_locator=StructuredLocator(strategy="get_by_role", value="button", name="Apply Preferences"),
    )
    click_step = next(s for s in patched.steps if s.plan_step_id == "s2" and s.action == "click")
    assert click_step.locator is not None
    assert click_step.locator.name == "Apply Preferences"

    with pytest.raises(StoryboardCompilationError):
        patch_storyboard_step(sb, plan_step_id="missing", new_locator=None)
