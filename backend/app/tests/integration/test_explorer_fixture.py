"""Integration tests for ExplorerAgent completing fixture flows unattended and triggering handoffs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from app.agents.explorer import ExplorerAgent, HandoffRequiredError
from app.agents.fallback import StubVisionFallback
from app.agents.planner import StubPlanner
from app.core.budgets import Budgets, BudgetTracker
from app.core.thresholds import Thresholds
from app.models.decisions import (
    BatchDecisionResponse,
    ChoiceResult,
    DecisionImage,
    DecisionQuestion,
    DecisionResult,
    NoulResult,
)
from app.models.plan import Plan, PlanStep
from app.models.run import SSEEventMessage
from app.services.browser import BrowserService
from app.services.decision_client import DecisionClient, StubDecisionClient
from app.services.doc_parser import parse_document
from app.services.secrets import SecretVault
from app.tests.integration.fixture_server import run_fixture_server


@pytest.mark.asyncio
async def test_explorer_completes_fixture_flow_unattended(tmp_path: Path) -> None:
    guide = (
        "# Create Project Walkthrough\n"
        '1. Fill "Apollo Rocket" into Project Name\n'
        '2. Select "Production" in Environment\n'
        '3. Click "Create Project"\n'
        '4. Click "Load Metrics"\n'
    )
    with run_fixture_server(require_auth_for_dashboard=True) as server:
        vault = SecretVault({"username": "alice@example.com", "password": "MySecretPassword!123"})
        doc = parse_document(guide.encode("utf-8"), "walkthrough.md")
        plan = await StubPlanner().build_plan(
            doc, target_url=f"{server.base_url}/dashboard", secret_keys=vault.keys()
        )
        events: list[SSEEventMessage] = []

        async with BrowserService(headless=True) as browser_svc:
            storage = await browser_svc.login_off_camera(
                login_url=f"{server.base_url}/login",
                vault=vault,
                success_url_contains="/dashboard",
            )
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                fallback=StubVisionFallback(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1", "localhost"],
                vault=vault,
                artifact_dir=tmp_path,
                on_event=events.append,
            )
            trace = await explorer.explore_plan(
                run_id="run-exp-1",
                plan=plan,
                storage_state=dict(storage),
            )

        assert len(trace.steps) == 4
        assert all(s.verified for s in trace.steps)
        assert trace.steps[0].locator is not None
        assert trace.steps[0].locator.strategy in {"get_by_role", "get_by_label"}
        assert any(e.event == "step.verified" for e in events)
        assert "MySecretPassword!123" not in str(events)


@pytest.mark.asyncio
async def test_explorer_triggers_handoff_on_captcha(tmp_path: Path) -> None:
    guide = '# Security Check\n1. Click "Verify"\n'
    with run_fixture_server() as server:
        vault = SecretVault()
        doc = parse_document(guide.encode("utf-8"), "captcha.md")
        plan = await StubPlanner().build_plan(doc, target_url=f"{server.base_url}/captcha")
        events: list[SSEEventMessage] = []

        async with BrowserService(headless=True) as browser_svc:
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                vault=vault,
                artifact_dir=tmp_path,
                on_event=events.append,
            )
            with pytest.raises(HandoffRequiredError, match="captcha"):
                await explorer.explore_plan(run_id="run-cap", plan=plan)

        assert any(e.event == "handoff.required" for e in events)


@pytest.mark.asyncio
async def test_explorer_raises_handoff_immediately_on_missing_vault_credential(tmp_path: Path) -> None:
    guide = '# Login\n1. Fill "{{secret:username}}" into Email\n2. Click "Sign In"\n'
    with run_fixture_server() as server:
        vault = SecretVault()  # Empty vault: missing username
        doc = parse_document(guide.encode("utf-8"), "login.md")
        plan = await StubPlanner().build_plan(doc, target_url=f"{server.base_url}/login")
        events: list[SSEEventMessage] = []

        async with BrowserService(headless=True) as browser_svc:
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                vault=vault,
                artifact_dir=tmp_path,
                on_event=events.append,
                adaptive_replan=True,
            )
            with pytest.raises(HandoffRequiredError, match="Missing credential"):
                await explorer.explore_plan(run_id="run-missing-cred", plan=plan)

        assert not any(e.step_id == "step-2" for e in events)


class _LowPresenceButConfidentClient(DecisionClient):
    """Simulates Noul returning low presence/verify scores even when ref confidence is high."""

    def __init__(self, *, fail_verify_for_title: str = "") -> None:
        self._base = StubDecisionClient()
        self._fail_verify_for_title = fail_verify_for_title

    async def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        *,
        images: Sequence[DecisionImage] = (),
    ) -> BatchDecisionResponse:
        batch = await self._base.decide(state, questions, images=images)
        answers: dict[str, DecisionResult] = dict(batch.answers)
        step_title = str(state.get("step_title") or "") if isinstance(state, Mapping) else ""
        if "target_present" in questions and isinstance(answers.get("target_present"), NoulResult):
            answers["target_present"] = NoulResult(noul=0.11, raw_logprobs={"true": -2.2})
        if self._fail_verify_for_title and self._fail_verify_for_title in step_title:
            ref_ans = answers.get("ref")
            if "ref" in questions and isinstance(ref_ans, ChoiceResult):
                answers["ref"] = ChoiceResult(
                    choice=ref_ans.choice,
                    confidence=0.42,
                    probabilities=ref_ans.probabilities,
                )
            act_ans = answers.get("action")
            if "action" in questions and isinstance(act_ans, ChoiceResult):
                answers["action"] = ChoiceResult(
                    choice=act_ans.choice,
                    confidence=0.42,
                    probabilities=act_ans.probabilities,
                )
            if "step_done" in questions and isinstance(answers.get("step_done"), NoulResult):
                answers["step_done"] = NoulResult(noul=0.22, raw_logprobs={"true": -1.5})
        return batch.model_copy(update={"answers": answers})


@pytest.mark.asyncio
async def test_explorer_dom_visibility_override_preserves_verify_error_and_budget(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        plan = Plan(
            id="plan-vis-override",
            target_url=f"{server.base_url}/settings",
            steps=[
                PlanStep(
                    id="step-1",
                    order=1,
                    title="Press Enter on Search",
                    intent="Submit settings update with Save Settings",
                    target_description="Display Name",
                    action_hint="press",
                    input_value="Enter",
                    expected_outcome="Display Name remains loaded cleanly",
                    critical=True,
                ),
                PlanStep(
                    id="step-2",
                    order=2,
                    title="Click Save Settings",
                    intent="Save Settings cleanly even if Noul presence lags",
                    target_description="Save Settings",
                    action_hint="click",
                    expected_outcome='Shows "Settings saved"',
                    critical=True,
                ),
                PlanStep(
                    id="step-3",
                    order=3,
                    title="Click Broken Expected Outcome",
                    intent="Click Save Settings while expecting non-existent banner",
                    target_description="Save Settings",
                    action_hint="click",
                    expected_outcome='Shows "Nonexistent Alert 999"',
                    critical=True,
                ),
            ],
        )
        events: list[SSEEventMessage] = []
        tracker = BudgetTracker(budgets=Budgets(max_attempts_per_step=3))
        async with BrowserService(headless=True) as browser_svc:
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=_LowPresenceButConfidentClient(fail_verify_for_title="Broken Expected Outcome"),
                thresholds=Thresholds(),
                budgets=tracker,
                allowed_domains=["127.0.0.1"],
                vault=SecretVault(),
                artifact_dir=tmp_path,
                on_event=events.append,
                use_vision_fallback=False,
            )
            with pytest.raises(HandoffRequiredError) as exc_info:
                await explorer.explore_plan(run_id="run-vis-ovr", plan=plan)

        # Steps 1 (press Enter SPA) and 2 (click with Noul presence=0.11) both passed!
        verified_ids = [e.step_id for e in events if e.event == "step.verified"]
        assert verified_ids == ["step-1", "step-2"]
        # Step 3 rescued and ran in DOM, then failed verification: must report Verification failed, NOT Low decision confidence!
        assert "Verification failed" in str(exc_info.value)
        assert "Low decision confidence" not in str(exc_info.value)
        # Must use at most 2 attempts during initial exploration, leaving room for retry (max=3).
        assert tracker.step_attempts["step-3"] == 2


class _AssertDowngradeClient(DecisionClient):
    def __init__(self) -> None:
        self._base = StubDecisionClient()

    async def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        *,
        images: Sequence[DecisionImage] = (),
    ) -> BatchDecisionResponse:
        batch = await self._base.decide(state, questions, images=images)
        answers: dict[str, DecisionResult] = dict(batch.answers)
        if "action" in questions:
            answers["action"] = ChoiceResult(
                choice="assert",
                confidence=0.98,
                probabilities={"assert": 0.98, "click": 0.01},
            )
        return batch.model_copy(update={"answers": answers})


@pytest.mark.asyncio
async def test_explorer_never_downgrades_click_to_assert(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        plan = Plan(
            id="plan-no-downgrade",
            target_url=f"{server.base_url}/settings",
            steps=[
                PlanStep(
                    id="step-1",
                    order=1,
                    title="Click Save Settings",
                    intent="Click Save Settings button",
                    target_description="Save Settings",
                    action_hint="click",
                    expected_outcome='Shows "Settings saved"',
                    critical=True,
                ),
            ],
        )
        events: list[SSEEventMessage] = []
        async with BrowserService(headless=True) as browser_svc:
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=_AssertDowngradeClient(),
                thresholds=Thresholds(),
                budgets=BudgetTracker(budgets=Budgets()),
                allowed_domains=["127.0.0.1"],
                vault=SecretVault(),
                artifact_dir=tmp_path,
                on_event=events.append,
                use_vision_fallback=False,
            )
            trace = await explorer.explore_plan(run_id="run-no-downgrade", plan=plan)

        assert len(trace.steps) == 1
        assert trace.steps[0].action == "click"
        assert trace.steps[0].verified is True


@pytest.mark.asyncio
async def test_explorer_handles_preloaded_fields_date_variants_and_loading_spinners(tmp_path: Path) -> None:
    html = """
    <html><body style="padding:24px; font-family: sans-serif;">
      <h1>Edit Tool Detail</h1>
      <div id="page-loader" class="animate-spin">Loading...</div>
      <div id="form-wrap" style="display:none;">
        <label for="life">Current Life</label>
        <input id="life" type="text" value="0" readonly />

        <label for="mfg-date">Manufacturing Date</label>
        <input id="mfg-date" type="date" value="" />

        <label for="notes">Tool Location</label>
        <input id="notes" type="text" value="" />
      </div>
      <script>
        setTimeout(() => {
          document.getElementById('page-loader').style.display = 'none';
          document.getElementById('form-wrap').style.display = 'block';
        }, 400);
      </script>
    </body></html>
    """
    server_url = "http://127.0.0.1/tool-detail"
    async with BrowserService(headless=True) as browser_svc:
        context = await browser_svc.new_context()
        try:
            page = await context.new_page()
            await page.route(
                f"{server_url}*",
                lambda route: route.fulfill(status=200, content_type="text/html", body=html),
            )
            plan = Plan(
                id="plan-preload",
                target_url=server_url,
                steps=[
                    PlanStep(
                        id="step-1",
                        order=1,
                        title="Wait for Tool Detail",
                        intent="Wait for tool form data to load",
                        target_description="Manufacturing Date input",
                        action_hint="wait_for",
                        expected_outcome="Tool Detail loaded",
                        critical=True,
                    ),
                    PlanStep(
                        id="step-2",
                        order=2,
                        title="Check Current Life",
                        intent="Ensure Current Life has preloaded value",
                        target_description="Current Life",
                        action_hint="fill",
                        input_value="10",
                        expected_outcome="Current Life populated",
                        critical=True,
                    ),
                    PlanStep(
                        id="step-3",
                        order=3,
                        title="Enter Manufacturing Date",
                        intent="Fill MM/DD/YYYY into native date field",
                        target_description="Manufacturing Date",
                        action_hint="fill",
                        input_value="12/07/2026",
                        expected_outcome="Manufacturing Date filled",
                        critical=True,
                    ),
                    PlanStep(
                        id="step-4",
                        order=4,
                        title="Enter Tool Location",
                        intent="Auto-fill non-secret missing location",
                        target_description="Tool Location",
                        action_hint="fill",
                        input_value=None,
                        expected_outcome="Tool Location filled",
                        critical=True,
                    ),
                ],
            )
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                thresholds=Thresholds(),
                budgets=BudgetTracker(budgets=Budgets()),
                allowed_domains=["127.0.0.1"],
                vault=SecretVault(),
                artifact_dir=tmp_path,
                use_vision_fallback=False,
            )
            trace = await explorer.explore_plan(run_id="run-preload", plan=plan, existing_page=page)

            assert len(trace.steps) == 4
            assert all(s.verified for s in trace.steps)
            assert trace.steps[1].input_value == "0"
            assert await page.locator("#mfg-date").input_value() == "2026-12-07"
            assert bool((await page.locator("#notes").input_value()).strip())
        finally:
            await context.close()


@pytest.mark.asyncio
async def test_dom_input_inference_respects_html_constraints_and_datalist() -> None:
    from datetime import UTC, datetime

    from app.services.browser import infer_input_value_from_dom

    async with BrowserService(headless=True) as browser_svc:
        ctx = await browser_svc.new_context()
        try:
            page = await ctx.new_page()
            await page.set_content(
                """
                <form>
                    <input id="dt" type="date" aria-label="Joining Date" />
                    <input id="qty" type="number" min="20" max="30" step="5" aria-label="Qty" />
                    <input id="dl-input" type="text" list="brands" aria-label="Brand" />
                    <datalist id="brands">
                        <option value="Select brand"></option>
                        <option value="HydraForge"></option>
                    </datalist>
                </form>
                """
            )
            dt_val = await infer_input_value_from_dom(
                page.locator("#dt"), step_title="Joining Date", target_url="https://app.optimo-qa.org"
            )
            qty_val = await infer_input_value_from_dom(
                page.locator("#qty"), step_title="Qty", target_url="https://app.optimo-qa.org"
            )
            dl_val = await infer_input_value_from_dom(
                page.locator("#dl-input"), step_title="Brand", target_url="https://app.optimo-qa.org"
            )
            assert dt_val == datetime.now(UTC).date().isoformat()
            assert qty_val == "25"
            assert dl_val == "HydraForge"
        finally:
            await ctx.close()


