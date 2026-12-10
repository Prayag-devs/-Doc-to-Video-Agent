"""Integration tests for Whole-App Discovery, condition-aware branching, adaptive re-plan, and segmented recording."""

from __future__ import annotations

import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from app.agents.explorer import ExplorerAgent
from app.agents.planner import StubPlanner
from app.agents.supervisor import Supervisor
from app.core.budgets import Budgets
from app.core.thresholds import Thresholds
from app.models.decisions import (
    BatchDecisionResponse,
    DecisionImage,
    DecisionQuestion,
    DecisionResult,
    NoulResult,
)
from app.models.plan import Plan, PlanBranch, PlanStep
from app.models.run import HandoffInfo, HandoffResumeRequest, RunStatus, SSEEventMessage
from app.models.storyboard import Storyboard, StoryboardStep, StructuredLocator
from app.services.app_discovery import AppDiscoveryService
from app.services.browser import BrowserService
from app.services.compiler import StoryboardCompiler
from app.services.decision_client import StubDecisionClient
from app.services.doc_parser import parse_document
from app.services.recorder import ReplayRecorder, _split_chapter_segments
from app.services.secrets import SecretVault
from app.services.telemetry import PageConditionSummary
from app.tests.integration.fixture_server import run_fixture_server


class _AdaptiveMockPlanner(StubPlanner):
    """Test planner that rewrites a broken target button to the live fixture button."""

    async def replan_from_state(
        self,
        *,
        plan: Plan,
        failed_step: PlanStep,
        current_url: str,
        aria_snapshot: str,
        condition_summary: PageConditionSummary | None = None,
        error_reason: str = "",
        remaining_steps: Sequence[PlanStep] = (),
        secret_keys: Sequence[str] = (),
    ) -> list[PlanStep]:
        del plan, current_url, aria_snapshot, condition_summary, error_reason, secret_keys
        fixed = failed_step.model_copy(
            update={
                "target_description": "Apply Preferences button",
                "expected_outcome": 'Shows "Settings saved"',
                "confirmed": True,
            }
        )
        return [fixed, *remaining_steps]


@pytest.mark.asyncio
async def test_app_discovery_and_segmented_fill_at_once_recording(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        async with BrowserService(headless=True) as browser_svc:
            discovery = AppDiscoveryService(
                browser=browser_svc,
                allowed_domains=["127.0.0.1"],
            )
            app_map = await discovery.discover(target_url=f"{server.base_url}/dashboard", max_routes=5)
            paths = {r.path for r in app_map.routes}
            assert "/dashboard" in paths
            assert "/settings" in paths
            # Destructive links must be excluded automatically
            assert "/danger" not in paths

            # Multi-chapter doc with an "at once" fill step + normal step across chapters
            guide = (
                "# Whole App Guide\n"
                "## Dashboard Project\n"
                '1. Add "Apollo Bulk" into Project Name at once\n'
                '2. Click "Create Project"\n'
                "## Settings Update\n"
                f'3. Navigate to {server.base_url}/settings\n'
                '4. Fill "Bulk Corp" into Display Name at once\n'
                '5. Click "Save Settings"\n'
            )
            doc = parse_document(guide.encode("utf-8"), "whole_app.md")
            plan = await StubPlanner().build_plan(
                doc,
                target_url=f"{server.base_url}/dashboard",
                app_map=app_map,
                workflow_scope="whole_app",
            )
            assert plan.steps[0].input_mode == "fill_at_once"

            events: list[SSEEventMessage] = []
            vault = SecretVault()
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                vault=vault,
                on_event=events.append,
            )
            trace = await explorer.explore_plan(run_id="run-whole", plan=plan)
            assert all(s.verified for s in trace.steps)
            assert any(e.event == "perf.metric" for e in events)
            assert trace.steps[0].performance_tier is not None

            storyboard = StoryboardCompiler().compile(trace=trace, plan=plan, vault=vault)
            recorder = ReplayRecorder(
                browser=browser_svc,
                vault=vault,
                allowed_domains=["127.0.0.1"],
                fps=30,
                convert_mp4=bool(shutil.which("ffmpeg")),
                segment_by_chapter=True,
                on_event=events.append,
            )
            result = await recorder.replay(
                storyboard=storyboard,
                output_dir=tmp_path / "rec",
                record_video=True,
                take_name="whole_take",
            )
            assert result.success is True
            assert result.video_webm_path is not None
            assert Path(result.video_webm_path).exists()
            if shutil.which("ffmpeg"):
                assert result.video_mp4_path is not None
                assert Path(result.video_mp4_path).exists()
                assert any(e.event == "chapter.completed" for e in events)


@pytest.mark.asyncio
async def test_supervisor_adaptive_replan_and_conditional_branch(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        # Mutate button to "Apply Preferences" while plan still asks for "Nonexistent Button"
        server.set_renamed_settings(True)
        plan = Plan(
            id="plan-adapt",
            target_url=f"{server.base_url}/settings",
            steps=[
                PlanStep(
                    id="step-1",
                    order=1,
                    title="Enter Name",
                    intent="Fill Display Name",
                    target_description="Display Name",
                    action_hint="fill",
                    input_value="Adaptive Corp",
                    input_mode="fill_at_once",
                    expected_outcome="Display Name populated",
                    branches=[
                        PlanBranch(
                            condition="default",
                            description="Fill Display Name field directly",
                        )
                    ],
                ),
                PlanStep(
                    id="step-2",
                    order=2,
                    title="Export Audit Archive",
                    intent="Click Missing Export Control",
                    target_description="Missing Export Control",
                    action_hint="click",
                    expected_outcome='Shows "Settings saved"',
                    critical=True,
                    confirmed=True,
                ),
            ],
        )

        events: list[SSEEventMessage] = []
        async with BrowserService(headless=True) as browser_svc:
            supervisor = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                budgets=Budgets(max_replans=2),
                planner=_AdaptiveMockPlanner(),
                adaptive_replan=True,
                on_event=events.append,
            )
            outcome = await supervisor.execute(
                run_id="run-adapt",
                plan=plan,
                artifact_dir=tmp_path,
            )

        assert outcome.status == RunStatus.COMPLETED
        assert any(e.event == "plan.adapted" for e in events)
        assert outcome.replay is not None and outcome.replay.success is True


@pytest.mark.asyncio
async def test_replay_recorder_missing_noncritical_step_fails_fast_and_continues(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        sb = Storyboard(
            run_id="run-fastfail",
            target_url=f"{server.base_url}/settings",
            steps=[
                StoryboardStep(
                    id="sb-1",
                    order=1,
                    action="goto",
                    description="Open Settings",
                    url=f"{server.base_url}/settings",
                    confirmed=True,
                ),
                StoryboardStep(
                    id="sb-2",
                    order=2,
                    action="click",
                    description="Click Missing Non-Critical Dialog",
                    locator=StructuredLocator(strategy="get_by_role", value="dialog", name="Missing Dialog"),
                    timeout_ms=1500,
                    critical=False,
                    confirmed=True,
                ),
                StoryboardStep(
                    id="sb-3",
                    order=3,
                    action="fill",
                    description="Fill Missing Non-Critical Input",
                    locator=StructuredLocator(strategy="locator", value="#does-not-exist"),
                    value="Sample",
                    timeout_ms=1500,
                    critical=False,
                    confirmed=True,
                ),
                StoryboardStep(
                    id="sb-4",
                    order=4,
                    action="fill",
                    description="Fill Display Name",
                    locator=StructuredLocator(strategy="get_by_label", value="Display Name"),
                    value="FastContinue Corp",
                    input_mode="fill_at_once",
                    timeout_ms=4000,
                    critical=True,
                    confirmed=True,
                ),
                StoryboardStep(
                    id="sb-5",
                    order=5,
                    action="click",
                    description="Save Settings",
                    locator=StructuredLocator(strategy="get_by_role", value="button", name="Save Settings"),
                    timeout_ms=4000,
                    critical=True,
                    confirmed=True,
                ),
            ],
        )

        events: list[SSEEventMessage] = []
        async with BrowserService(headless=True) as browser_svc:
            recorder = ReplayRecorder(
                browser=browser_svc,
                vault=SecretVault(),
                allowed_domains=["127.0.0.1"],
                fps=30,
                normal_speed=True,
                on_event=events.append,
            )
            started = time.monotonic()
            result = await recorder.replay(
                storyboard=sb,
                output_dir=tmp_path,
                record_video=True,
                take_name="fast_continue",
            )
            elapsed = time.monotonic() - started

        # Previously 2 missing steps stalled > 80s due to 30s bounding_box default timeout;
        # now both 1.5s steps fail fast and execution continues smoothly to completion.
        assert elapsed < 25.0
        assert result.success is True
        failed_ids = [o.step_id for o in result.outcomes if not o.success]
        succeeded_ids = [o.step_id for o in result.outcomes if o.success]
        assert failed_ids == ["sb-2", "sb-3"]
        assert "sb-4" in succeeded_ids
        assert "sb-5" in succeeded_ids
        assert any(e.event == "step.failed" and e.step_id == "sb-2" for e in events)
        assert any(e.event == "step.verified" and e.step_id == "sb-5" for e in events)


@pytest.mark.asyncio
async def test_supervisor_preserves_suffix_on_replan_and_resets_retry_attempts(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        plan = Plan(
            id="plan-suffix-retry",
            target_url=f"{server.base_url}/settings",
            steps=[
                PlanStep(
                    id="step-1",
                    order=1,
                    title="Enter Name",
                    intent="Fill Display Name",
                    target_description="Display Name",
                    action_hint="fill",
                    input_value="Suffix Corp",
                    expected_outcome="Display Name populated",
                ),
                PlanStep(
                    id="step-2",
                    order=2,
                    title="Trigger Handoff Then Retry",
                    intent="Click Save Settings",
                    target_description="Save Settings",
                    action_hint="click",
                    expected_outcome="Settings saved",
                    critical=True,
                    confirmed=True,
                ),
                PlanStep(
                    id="step-3",
                    order=3,
                    title="Confirm Final Dashboard State",
                    intent="Check page ready",
                    target_description="Settings",
                    action_hint="assert",
                    expected_outcome='Shows "Settings saved"',
                    critical=True,
                ),
            ],
        )

        handoff_calls = 0

        class _RetryGateDecisionClient(StubDecisionClient):
            async def decide(
                self,
                state: str | dict[str, Any] | list[Any],
                questions: Mapping[str, DecisionQuestion],
                *,
                images: Sequence[DecisionImage] = (),
            ) -> BatchDecisionResponse:
                batch = await super().decide(state, questions, images=images)
                title = str(state.get("step_title") or "") if isinstance(state, Mapping) else ""
                if handoff_calls == 0 and "Trigger Handoff Then Retry" in title:
                    answers: dict[str, DecisionResult] = dict(batch.answers)
                    if "target_present" in questions:
                        answers["target_present"] = NoulResult(noul=0.10, raw_logprobs={"true": -2.2})
                    if "step_done" in questions:
                        answers["step_done"] = NoulResult(noul=0.15, raw_logprobs={"true": -1.9})
                    return batch.model_copy(update={"answers": answers})
                return batch

        async def _wait_for_handoff(_info: HandoffInfo) -> HandoffResumeRequest:
            nonlocal handoff_calls
            handoff_calls += 1
            return HandoffResumeRequest(confirm_step_ids=[])

        events: list[SSEEventMessage] = []
        async with BrowserService(headless=True) as browser_svc:
            # First verify Supervisor resets step_attempts when retrying after handoff
            supervisor_retry = Supervisor(
                browser=browser_svc,
                decision_client=_RetryGateDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                budgets=Budgets(max_attempts_per_step=3, max_replans=2),
                planner=StubPlanner(),
                adaptive_replan=False,
                wait_for_handoff=_wait_for_handoff,
                on_event=events.append,
            )
            outcome_retry = await supervisor_retry.execute(
                run_id="run-suffix-retry",
                plan=plan,
                artifact_dir=tmp_path / "retry_run",
            )

            assert handoff_calls == 1
            assert outcome_retry.status == RunStatus.COMPLETED
            assert outcome_retry.trace is not None
            assert [s.plan_step_id for s in outcome_retry.trace.steps] == ["step-1", "step-2", "step-3"]

            # Second verify adaptive replan on step-2 preserves step-3's original ID and executes step-3
            handoff_calls = 1
            server.set_renamed_settings(True)
            replan_plan = plan.model_copy(
                update={
                    "steps": [
                        plan.steps[0],
                        PlanStep(
                            id="step-2",
                            order=2,
                            title="Export Audit Archive",
                            intent="Click Missing Control",
                            target_description="Missing Export Control",
                            action_hint="click",
                            expected_outcome='Shows "Settings saved"',
                            critical=True,
                            confirmed=True,
                        ),
                        plan.steps[2],
                    ]
                }
            )
            adapt_events: list[SSEEventMessage] = []
            supervisor_adapt = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                budgets=Budgets(max_attempts_per_step=3, max_replans=2),
                planner=_AdaptiveMockPlanner(),
                adaptive_replan=True,
                on_event=adapt_events.append,
            )
            outcome_adapt = await supervisor_adapt.execute(
                run_id="run-suffix-adapt",
                plan=replan_plan,
                artifact_dir=tmp_path / "adapt_run",
            )

            assert outcome_adapt.status == RunStatus.COMPLETED
            assert outcome_adapt.trace is not None
            assert outcome_adapt.trace.steps[-1].plan_step_id == "step-3"


def test_split_chapter_segments_groups_only_real_chapter_boundaries() -> None:
    steps = [
        StoryboardStep(id="c1", order=1, action="chapter", description="Chapter: Login", chapter_title="Login"),
        StoryboardStep(id="s1", order=2, action="fill", description="Fill Email"),
        StoryboardStep(id="c2", order=3, action="chapter", description="Chapter: Login", chapter_title="Login"),
        StoryboardStep(id="s2", order=4, action="fill", description="Fill Password"),
        StoryboardStep(id="c3", order=5, action="chapter", description="Chapter: Customers", chapter_title="Customers"),
        StoryboardStep(id="s3", order=6, action="click", description="Add Customer"),
    ]
    segments = _split_chapter_segments(steps)
    assert len(segments) == 2
    assert [s.id for s in segments[0]] == ["c1", "s1", "c2", "s2"]
    assert [s.id for s in segments[1]] == ["c3", "s3"]


@pytest.mark.asyncio
async def test_supervisor_replay_repair_resets_step_attempts_no_budget_exceeded(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        plan = Plan(
            id="plan-repair-budget",
            target_url=f"{server.base_url}/settings",
            steps=[
                PlanStep(
                    id="step-1",
                    order=1,
                    title="Enter Display Name",
                    intent="Fill Display Name",
                    target_description="Display Name",
                    action_hint="fill",
                    input_value="Repair Budget Corp",
                    expected_outcome="Display Name filled",
                ),
                PlanStep(
                    id="step-2",
                    order=2,
                    title="Save Settings",
                    intent="Click Save Settings",
                    target_description="Save Settings",
                    action_hint="click",
                    expected_outcome="Settings saved",
                    critical=True,
                    confirmed=True,
                ),
            ],
        )
        step2_calls = 0

        class _TwoTryDecisionClient(StubDecisionClient):
            async def decide(
                self,
                state: str | dict[str, Any] | list[Any],
                questions: Mapping[str, DecisionQuestion],
                *,
                images: Sequence[DecisionImage] = (),
            ) -> BatchDecisionResponse:
                nonlocal step2_calls
                batch = await super().decide(state, questions, images=images)
                title = str(state.get("step_title") or "") if isinstance(state, Mapping) else ""
                if "Save Settings" in title and "action" in questions:
                    step2_calls += 1
                    if step2_calls == 1:
                        answers: dict[str, DecisionResult] = dict(batch.answers)
                        if "step_done" in questions:
                            answers["step_done"] = NoulResult(noul=0.1, raw_logprobs={"true": -2.3})
                        if "target_present" in questions:
                            answers["target_present"] = NoulResult(noul=0.1, raw_logprobs={"true": -2.3})
                        return batch.model_copy(update={"answers": answers})
                return batch

        def _on_event(evt: SSEEventMessage) -> None:
            # Break the locator right before replay starts so RepairService must re-explore step-2!
            if evt.event == "run.status" and evt.data.get("status") == "recording":
                server.set_renamed_settings(True)

        async with BrowserService(headless=True) as browser_svc:
            sup = Supervisor(
                browser=browser_svc,
                decision_client=_TwoTryDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                budgets=Budgets(max_attempts_per_step=3, max_retakes=2),
                on_event=_on_event,
            )
            outcome = await sup.execute(
                run_id="run-repair-budget",
                plan=plan,
                artifact_dir=tmp_path,
            )

        assert outcome.status == RunStatus.COMPLETED
        assert outcome.replay is not None and outcome.replay.success is True


@pytest.mark.asyncio
async def test_supervisor_handoff_captures_error_context_and_applies_user_input(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        plan = Plan(
            id="plan-handoff-input",
            target_url=f"{server.base_url}/settings",
            steps=[
                PlanStep(
                    id="step-1",
                    order=1,
                    title="Enter Organization Secret Name",
                    intent="Fill Display Name using secret vault",
                    target_description="Display Name",
                    action_hint="fill",
                    input_value="{{secret:org_name}}",
                    expected_outcome="Display Name populated",
                    critical=True,
                ),
                PlanStep(
                    id="step-2",
                    order=2,
                    title="Save Settings",
                    intent="Save settings",
                    target_description="Save Settings",
                    action_hint="click",
                    expected_outcome='Shows "Settings saved"',
                    critical=True,
                    confirmed=True,
                ),
            ],
        )

        captured_info: list[HandoffInfo] = []

        async def _wait_for_handoff(info: HandoffInfo) -> HandoffResumeRequest:
            captured_info.append(info)
            return HandoffResumeRequest(
                confirm_step_ids=[],
                updated_input_value="Provided Secret Corp",
                note="Fill the Display Name box",
            )

        async with BrowserService(headless=True) as browser_svc:
            sup = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),  # missing org_name forces HandoffRequiredError!
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                wait_for_handoff=_wait_for_handoff,
            )
            outcome = await sup.execute(
                run_id="run-handoff-input",
                plan=plan,
                artifact_dir=tmp_path,
            )

        assert len(captured_info) == 1
        h_info = captured_info[0]
        assert h_info.step_id == "step-1"
        assert h_info.step_title == "Enter Organization Secret Name"
        assert h_info.action_hint == "fill"
        assert h_info.secret_key == "org_name"
        assert h_info.current_url is not None and "/settings" in h_info.current_url
        assert "Missing credential" in h_info.reason
        assert outcome.status == RunStatus.COMPLETED


@pytest.mark.asyncio
async def test_supervisor_resolve_with_ai_on_handoff(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        server.set_renamed_settings(True)
        plan = Plan(
            id="plan-resolve-ai",
            target_url=f"{server.base_url}/settings",
            steps=[
                PlanStep(
                    id="step-1",
                    order=1,
                    title="Enter Org Name",
                    intent="Fill Display Name",
                    target_description="Display Name",
                    action_hint="fill",
                    input_value="AI Corp",
                    expected_outcome="Display Name populated",
                ),
                PlanStep(
                    id="step-2",
                    order=2,
                    title="Export Audit Archive",
                    intent="Click Missing Export Control",
                    target_description="Missing Export Control",
                    action_hint="click",
                    expected_outcome='Shows "Settings saved"',
                    critical=True,
                    confirmed=True,
                ),
            ],
        )

        async def _wait_for_handoff(_info: HandoffInfo) -> HandoffResumeRequest:
            return HandoffResumeRequest(confirm_step_ids=[], resolve_with_ai=True)

        events: list[SSEEventMessage] = []
        async with BrowserService(headless=True) as browser_svc:
            sup = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                planner=_AdaptiveMockPlanner(),
                adaptive_replan=False,
                wait_for_handoff=_wait_for_handoff,
                on_event=events.append,
            )
            outcome = await sup.execute(
                run_id="run-resolve-ai",
                plan=plan,
                artifact_dir=tmp_path,
            )

        assert outcome.status == RunStatus.COMPLETED
        assert any(
            e.event == "plan.adapted" and e.data.get("reason") == "Resolved via AI handoff"
            for e in events
        )


@pytest.mark.asyncio
async def test_replay_recorder_recovers_collapsed_sidebar_accordion_without_retake(tmp_path: Path) -> None:
    html = """
    <html><body>
      <nav>
        <button id="masters-btn" aria-expanded="true" onclick="
          const m = document.getElementById('sub');
          const next = this.getAttribute('aria-expanded') !== 'true';
          this.setAttribute('aria-expanded', next ? 'true' : 'false');
          m.style.display = next ? 'block' : 'none';
        ">Masters</button>
        <div id="sub" style="display:block;">
          <a id="cust-link" href="#customers" onclick="document.getElementById('status').textContent='Customers Loaded';">Customers</a>
        </div>
      </nav>
      <div id="status">Idle</div>
    </body></html>
    """
    from app.models.storyboard import Storyboard
    from app.services.recorder import ReplayRecorder

    sb = Storyboard(
        run_id="run-accordion",
        target_url="http://127.0.0.1/app",
        steps=[
            StoryboardStep(
                id="sb-1",
                order=1,
                action="click",
                description="Open Masters",
                locator=StructuredLocator(strategy="locator", value="#masters-btn"),
                critical=True,
                confirmed=True,
            ),
            StoryboardStep(
                id="sb-2",
                order=2,
                action="click",
                description="Open Customers",
                locator=StructuredLocator(strategy="locator", value="#cust-link"),
                critical=True,
                confirmed=True,
            ),
        ],
    )
    async with BrowserService(headless=True) as browser_svc:
        # Patch page.goto handler via route inside context: easier with local http test helper!
        ctx = await browser_svc.new_context()
        try:
            page = await ctx.new_page()
            await page.route("http://127.0.0.1/app*", lambda r: r.fulfill(status=200, content_type="text/html", body=html))
            await page.goto("http://127.0.0.1/app")
            # Scenario A: aria-expanded="true" -> does NOT accidentally toggle closed before sb-2!
            recorder = ReplayRecorder(
                browser=browser_svc,
                vault=SecretVault(),
                allowed_domains=["127.0.0.1"],
            )
            # Test _execute_step directly on live page both when open & when collapsed right before sb-2
            outcomes: list[Any] = []
            await recorder._execute_step("run-acc", page, sb.steps[0], tmp_path, outcomes)
            assert await page.locator("#cust-link").is_visible()
            # Manually collapse menu before sb-2 -> prev_step retoggle recovers without timeout!
            await page.locator("#masters-btn").click()
            assert not await page.locator("#cust-link").is_visible()
            await recorder._execute_step(
                "run-acc", page, sb.steps[1], tmp_path, outcomes, prev_step=sb.steps[0]
            )
            assert await page.locator("#status").inner_text() == "Customers Loaded"
        finally:
            await ctx.close()


@pytest.mark.asyncio
async def test_modal_ref_normalization_and_validation_loop_recovery_and_replay_escape(tmp_path: Path) -> None:
    from app.services.browser import normalize_ref_to_locator, resolve_locator

    html = """
    <html><body>
      <div>
        <input id="bg-search" placeholder="Search..." />
        <div id="table-area"></div>
      </div>
      <div role="dialog" aria-modal="true" aria-label="Add Customer">
        <div>
          <div>Customer Name *</div>
          <input type="text" required />
        </div>
        <div>
          <div>Contact Person *</div>
          <input type="text" required />
        </div>
        <div id="form-err" role="alert" style="display:none;color:rgb(220,38,38);"></div>
        <button id="save-cust" type="button" onclick="
          const inputs = [...document.querySelectorAll('[role=dialog] input')];
          const cn = inputs[0].value.trim();
          const cp = inputs[1].value.trim();
          const err = document.getElementById('form-err');
          if (!cn || !cp) {
            err.style.display = 'block';
            err.textContent = (!cn ? 'Customer name is required' : '') + ' | ' + (!cp ? 'Contact person is required' : '');
            return;
          }
          document.querySelector('[role=dialog]').style.display = 'none';
          document.getElementById('table-area').innerHTML = '<table><tr><td>' + cn + '</td><td>DNK-001</td></tr></table>';
        ">Save Customer</button>
      </div>
    </body></html>
    """
    async with BrowserService(headless=True) as browser_svc:
        ctx = await browser_svc.new_context()
        try:
            page = await ctx.new_page()
            await page.route("http://127.0.0.1/cust*", lambda r: r.fulfill(status=200, content_type="text/html", body=html))
            await page.goto("http://127.0.0.1/cust")
            _, nodes = await browser_svc.get_aria_snapshot(page)
            modal_box_refs = [n.ref for n in nodes if n.ref and n.role == "textbox"]
            assert len(modal_box_refs) >= 3
            # Even when targeting unnamed inputs inside dialog (no id/aria-label), normalize_ref_to_locator must NOT bind to #bg-search!
            for ref in modal_box_refs:
                loc_obj = await normalize_ref_to_locator(page, ref)
                ref_el = await page.get_by_ref(ref).first.element_handle()
                resolved_el = await resolve_locator(page, loc_obj).first.element_handle()
                assert ref_el is not None and resolved_el is not None
                same = await page.evaluate("([a, b]) => a === b", [ref_el, resolved_el])
                assert same is True

            # Verify Replay Escape close-picker succeeds cleanly even if popover button ref vanished
            recorder = ReplayRecorder(browser=browser_svc, vault=SecretVault(), allowed_domains=["127.0.0.1"])
            outcomes: list[Any] = []
            escape_step = StoryboardStep(
                id="sb-esc",
                order=1,
                action="press",
                value="Escape",
                description="Close the supplier picker",
                locator=StructuredLocator(strategy="get_by_role", value="button", name="Vanished Picker Option"),
                timeout_ms=2000,
                critical=True,
                confirmed=True,
            )
            await recorder._execute_step("run-esc", page, escape_step, tmp_path, outcomes)
            assert outcomes[0].success is True
        finally:
            await ctx.close()

    # Verify Supervisor breaks a Save-validation loop in 1 replan instead of repeating Save 9x
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _ModalHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    class _LoopingSavePlanner(StubPlanner):
        replan_calls = 0

        async def replan_from_state(self, **kwargs: Any) -> list[PlanStep]:
            self.replan_calls += 1
            return [kwargs["failed_step"], *kwargs.get("remaining_steps", [])]

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ModalHandler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        modal_plan = Plan(
            id="plan-save-loop",
            target_url=f"http://127.0.0.1:{port}/cust",
            steps=[
                PlanStep(
                    id="step-save",
                    order=1,
                    title="Save Customer",
                    intent="Click Save Customer inside Add Customer modal",
                    target_description="Save Customer",
                    action_hint="click",
                    expected_outcome="Add Customer dialog closes",
                    critical=True,
                    confirmed=True,
                ),
            ],
        )
        planner_loop = _LoopingSavePlanner()
        async with BrowserService(headless=True) as browser_svc:
            sup = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                budgets=Budgets(max_replans=4, max_attempts_per_step=2),
                fps=30,
                capture_screenshots=False,
                normal_speed=False,
                planner=planner_loop,
                adaptive_replan=True,
            )
            outcome = await sup.execute(
                run_id="run-save-loop",
                plan=modal_plan,
                artifact_dir=tmp_path / "loop_out",
            )
        assert outcome.status == RunStatus.COMPLETED
        assert planner_loop.replan_calls == 1
        assert outcome.trace is not None
        assert any(s.action == "fill" for s in outcome.trace.steps)
        assert outcome.trace.steps[-1].action == "click"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.asyncio
async def test_modal_dropdown_ignores_occluded_sidebar_and_preloaded_value(tmp_path: Path) -> None:
    """Modal combobox selection ignores backdrop-occluded sidebar items and preserves matching preloaded values."""
    from app.services.browser import _mark_floating_popover_items, select_dropdown_option

    html = """
    <html><body style="margin:0;height:900px">
      <div data-sidebar="sidebar" style="position:fixed;left:0;top:0;width:220px;height:900px;z-index:10">
        <ul data-sidebar="menu">
          <li data-sidebar="menu-item"><button type="button" onclick="window.__sidebarClicked = true">Supplier Mappings</button></li>
          <li data-sidebar="menu-item"><button type="button" onclick="window.__sidebarClicked = true">Customers</button></li>
        </ul>
      </div>
      <div class="fixed inset-0" style="position:fixed;inset:0;z-index:40;background:rgba(0,0,0,0.8)"></div>
      <div role="dialog" aria-modal="true" style="position:fixed;left:280px;top:80px;width:460px;height:420px;z-index:50;background:#fff;padding:20px">
        <label for="own-dd">Customer / Supplier</label>
        <button id="own-dd" role="combobox" aria-expanded="false" onclick="this.setAttribute('aria-expanded','true')">Supplier</button>
      </div>
    </body></html>
    """
    async with BrowserService(headless=True) as browser_svc:
        ctx = await browser_svc.new_context()
        try:
            page = await ctx.new_page()
            await page.route("http://127.0.0.1/tool*", lambda r: r.fulfill(status=200, content_type="text/html", body=html))
            await page.goto("http://127.0.0.1/tool")
            await _mark_floating_popover_items(page)
            assert await page.locator("[data-sidebar='menu-item'][data-d2v-dd-item]").count() == 0
            selected = await select_dropdown_option(page.locator("#own-dd"), "Supplier")
            assert selected == "Supplier"
            assert await page.evaluate("() => Boolean(window.__sidebarClicked)") is False
        finally:
            await ctx.close()


@pytest.mark.asyncio
async def test_supervisor_breaks_ten_digit_phone_validation_loop_and_open_picker(tmp_path: Path) -> None:
    """Supervisor + Explorer open-picker, non-editable End scroll reveal, and 10-digit non-empty validation recovery."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    html = """
    <html><body style="font-family:sans-serif">
      <div role="dialog" aria-modal="true" style="max-height:140px;overflow-y:auto;padding:12px;border:1px solid #ccc">
        <label for="sup-btn">Suppliers</label>
        <button id="sup-btn" type="button" aria-expanded="false" onclick="
          const open = this.getAttribute('aria-expanded') === 'true';
          this.setAttribute('aria-expanded', open ? 'false' : 'true');
          document.getElementById('sup-pop').style.display = open ? 'none' : 'block';
        ">Select suppliers...</button>
        <div id="sup-pop" role="listbox" style="display:none;padding:6px;border:1px solid #999">
          <input placeholder="Search..." />
          <div role="option" onclick="window.__supPicked = true">Acme Tooling</div>
        </div>
        <div style="height:180px"></div>
        <label for="cn-num">Contact Number *</label>
        <input id="cn-num" name="contact_number" value="+31 320 267 050" />
        <div id="val-err" role="alert" style="display:none;color:red"></div>
        <button id="save-btn" type="button" onclick="
          const v = (document.getElementById('cn-num').value || '').trim();
          const err = document.getElementById('val-err');
          if (!/^\\d{10}$/.test(v)) {
            err.style.display = 'block';
            err.textContent = 'Contact number must be exactly 10 digits';
            return;
          }
          document.querySelector('[role=dialog]').style.display = 'none';
          document.getElementById('done').textContent = 'Saved ' + v;
        ">Save</button>
      </div>
      <div id="done"></div>
    </body></html>
    """

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    class _BadRepeatPlanner(StubPlanner):
        replan_calls = 0

        async def replan_from_state(self, **kwargs: Any) -> list[PlanStep]:
            self.replan_calls += 1
            return [kwargs["failed_step"], *kwargs.get("remaining_steps", [])]

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        plan = Plan(
            id="plan-picker-scroll-10d",
            target_url=f"http://127.0.0.1:{port}/cust",
            steps=[
                PlanStep(
                    id="step-open-picker",
                    order=1,
                    title="Open the supplier picker",
                    intent="Click Select suppliers combobox",
                    target_description="Select suppliers...",
                    action_hint="click",
                    expected_outcome="The supplier picker opens with a Search... field.",
                    critical=True,
                    confirmed=True,
                ),
                PlanStep(
                    id="step-reveal-save",
                    order=2,
                    title="Reveal Save",
                    intent="Scroll modal to bottom to reveal Save",
                    target_description="Add Customer dialog's internal scroll container, not an editable input",
                    action_hint="press",
                    input_value="End",
                    expected_outcome="Save is visible in the dialog.",
                    critical=True,
                    confirmed=True,
                ),
                PlanStep(
                    id="step-save",
                    order=3,
                    title="Save Customer",
                    intent="Click Save inside dialog",
                    target_description="Save",
                    action_hint="click",
                    expected_outcome="Dialog closes",
                    critical=True,
                    confirmed=True,
                ),
            ],
        )
        planner = _BadRepeatPlanner()
        async with BrowserService(headless=True) as browser_svc:
            sup = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                budgets=Budgets(max_replans=4, max_attempts_per_step=2),
                fps=30,
                capture_screenshots=False,
                normal_speed=False,
                planner=planner,
                adaptive_replan=True,
            )
            outcome = await sup.execute(
                run_id="run-picker-scroll-10d",
                plan=plan,
                artifact_dir=tmp_path / "out_10d",
            )
        assert outcome.status == RunStatus.COMPLETED, f"error={outcome.error} replans={planner.replan_calls}"
        assert planner.replan_calls == 1
        assert outcome.trace is not None
        phone_fills = [s for s in outcome.trace.steps if s.action == "fill"]
        assert phone_fills and phone_fills[-1].input_value is not None
        assert phone_fills[-1].input_value.isdigit() and len(phone_fills[-1].input_value) == 10
    finally:
        srv.shutdown()
        srv.server_close()

