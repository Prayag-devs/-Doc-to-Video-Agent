"""Unit tests for telemetry tier classification and performance-calibrated StoryboardCompiler."""

from __future__ import annotations

import pytest

from app.models.plan import Plan, PlanStep
from app.models.storyboard import ExplorationTrace, StructuredLocator, TraceStep
from app.services.browser import BrowserService
from app.services.compiler import StoryboardCompiler
from app.services.telemetry import (
    classify_performance_tier,
    detect_loading_indicator,
    recommend_timings,
    wait_for_ui_ready,
)


def test_telemetry_tier_and_timing_calibration() -> None:
    assert (
        classify_performance_tier(
            load_ms=200,
            dom_settled_ms=150,
            max_api_ms=120,
            failed_requests=0,
            page_error_count=0,
            has_loading_indicator=False,
        )
        == "fast"
    )
    assert (
        classify_performance_tier(
            load_ms=1800,
            dom_settled_ms=1700,
            max_api_ms=900,
            failed_requests=0,
            page_error_count=0,
            has_loading_indicator=False,
            slow_threshold_ms=1500,
        )
        == "slow"
    )
    assert (
        classify_performance_tier(
            load_ms=400,
            dom_settled_ms=400,
            max_api_ms=400,
            failed_requests=1,
            page_error_count=0,
            has_loading_indicator=False,
        )
        == "degraded"
    )

    wait_slow, timeout_slow = recommend_timings("slow", measured_settle_ms=2200, max_api_ms=1800)
    assert wait_slow >= 2200
    assert timeout_slow >= 15_000


def test_compiler_calibrates_timings_groups_chapter_ids_and_preserves_input_mode() -> None:
    plan = Plan(
        id="plan-perf",
        target_url="http://127.0.0.1:8000",
        steps=[
            PlanStep(
                id="s1",
                order=1,
                title="Fill Bulk JSON",
                intent="Add JSON data at once",
                target_description="JSON field",
                action_hint="fill",
                input_value='{"bulk": true}',
                expected_outcome="JSON populated",
                chapter_id="chap-1",
                chapter_title="Bulk Data Entry",
                input_mode="fill_at_once",
            ),
            PlanStep(
                id="s2",
                order=2,
                title="Save Form",
                intent="Click Save",
                target_description="Save button",
                action_hint="click",
                expected_outcome="Saved",
                chapter_id="chap-1",
                chapter_title="Bulk Data Entry",
            ),
        ],
    )
    trace = ExplorationTrace(
        run_id="run-perf",
        target_url="http://127.0.0.1:8000",
        steps=[
            TraceStep(
                plan_step_id="s1",
                order=1,
                title="Fill Bulk JSON",
                action="fill",
                url_before="http://127.0.0.1:8000",
                url_after="http://127.0.0.1:8000",
                locator=StructuredLocator(strategy="get_by_label", value="JSON"),
                input_value='{"bulk": true}',
                input_mode="fill_at_once",
                chapter_id="chap-1",
                measured_settle_ms=1900,
                network_latency_ms=1600,
                performance_tier="slow",
                verified=True,
            ),
            TraceStep(
                plan_step_id="s2",
                order=2,
                title="Save Form",
                action="click",
                url_before="http://127.0.0.1:8000",
                url_after="http://127.0.0.1:8000",
                locator=StructuredLocator(strategy="get_by_role", value="button", name="Save"),
                chapter_id="chap-1",
                measured_settle_ms=150,
                network_latency_ms=80,
                performance_tier="fast",
                verified=True,
            ),
        ],
    )

    sb = StoryboardCompiler().compile(trace=trace, plan=plan)
    actions = [s.action for s in sb.steps]
    # Single chapter divider emitted for both steps sharing chapter_id="chap-1"
    assert actions == ["goto", "chapter", "fill", "click"]

    fill_step = next(s for s in sb.steps if s.action == "fill")
    assert fill_step.input_mode == "fill_at_once"
    assert fill_step.wait_after_ms >= 2000
    assert fill_step.timeout_ms >= 15000


def test_compiler_skips_unverified_non_critical_failed_steps() -> None:
    plan = Plan(
        id="plan-skip",
        target_url="http://127.0.0.1:8000",
        steps=[
            PlanStep(
                id="s1",
                order=1,
                title="Broken Optional Click",
                intent="Click nonexistent dialog",
                target_description="Add Customer",
                action_hint="click",
                expected_outcome="Opened",
                critical=False,
                confirmed=True,
            ),
            PlanStep(
                id="s2",
                order=2,
                title="Click Save",
                intent="Save form",
                target_description="Save button",
                action_hint="click",
                expected_outcome="Saved",
                critical=True,
                confirmed=True,
            ),
        ],
    )
    trace = ExplorationTrace(
        run_id="run-skip",
        target_url="http://127.0.0.1:8000",
        steps=[
            TraceStep(
                plan_step_id="s1",
                order=1,
                title="Broken Optional Click",
                action="click",
                url_before="http://127.0.0.1:8000",
                url_after="http://127.0.0.1:8000",
                verified=False,
                error="Element not found",
                critical=False,
                confirmed=True,
            ),
            TraceStep(
                plan_step_id="s2",
                order=2,
                title="Click Save",
                action="click",
                url_before="http://127.0.0.1:8000",
                url_after="http://127.0.0.1:8000",
                locator=StructuredLocator(strategy="get_by_role", value="button", name="Save"),
                verified=True,
                critical=True,
                confirmed=True,
            ),
        ],
    )

    sb = StoryboardCompiler().compile(trace=trace, plan=plan)
    plan_ids = [s.plan_step_id for s in sb.steps]
    assert "s1" not in plan_ids
    assert "s2" in plan_ids


@pytest.mark.asyncio
async def test_wait_for_ui_ready_detects_spinners_and_loading_labels() -> None:
    html = """
    <html><body>
      <div id="spin" class="animate-spin">Loading...</div>
      <div id="content" style="display:none;">Ready</div>
      <script>
        setTimeout(() => {
          document.getElementById('spin').style.display = 'none';
          document.getElementById('content').style.display = 'block';
        }, 350);
      </script>
    </body></html>
    """
    async with BrowserService(headless=True) as browser_svc:
        context = await browser_svc.new_context()
        try:
            page = await context.new_page()
            await page.set_content(html)
            assert await detect_loading_indicator(page) is True
            settled = await wait_for_ui_ready(page, max_wait_ms=2_500)
            assert settled is True
            assert await detect_loading_indicator(page) is False
        finally:
            await context.close()

