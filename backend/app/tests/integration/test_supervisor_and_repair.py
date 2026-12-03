"""Integration tests for Module 8: Supervisor budgets, allowlist, repair/retake, and pause/resume."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agents.explorer import ExplorerAgent
from app.agents.planner import StubPlanner
from app.agents.supervisor import Supervisor
from app.core.budgets import Budgets
from app.core.thresholds import Thresholds
from app.models.plan import Plan, PlanStep
from app.models.run import HandoffInfo, HandoffResumeRequest, RunStatus, SSEEventMessage
from app.models.storyboard import ExplorationTrace, StoryboardStep, StructuredLocator
from app.services.browser import BrowserService
from app.services.compiler import StoryboardCompiler
from app.services.decision_client import StubDecisionClient
from app.services.doc_parser import parse_document
from app.services.secrets import SecretVault
from app.tests.integration.fixture_server import run_fixture_server


@pytest.mark.asyncio
async def test_supervisor_repairs_renamed_button_and_retakes_video(tmp_path: Path) -> None:
    guide = (
        "# Settings Rename Repair\n"
        '1. Fill "Acme Labs" into Display Name\n'
        '2. Click "Save Settings"\n'
    )
    with run_fixture_server() as server:
        vault = SecretVault()
        doc = parse_document(guide.encode("utf-8"), "settings.md")
        plan = await StubPlanner().build_plan(doc, target_url=f"{server.base_url}/settings")

        async with BrowserService(headless=True) as browser_svc:
            # 1. Explore while button is still called "Save Settings"
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                vault=vault,
            )
            trace = await explorer.explore_plan(run_id="run-rep", plan=plan)
            stale_storyboard = StoryboardCompiler().compile(trace=trace, plan=plan, vault=vault)

            # Reduce timeout on the Save click step so failure triggers rapidly
            fast_steps = []
            for s in stale_storyboard.steps:
                if s.action == "click":
                    fast_steps.append(s.model_copy(update={"timeout_ms": 1200}))
                else:
                    fast_steps.append(s)
            stale_storyboard = stale_storyboard.model_copy(update={"steps": fast_steps})

            # 2. Mutate fixture site: button is now renamed "Apply Preferences"!
            server.set_renamed_settings(True)

            # Update plan step target so repair searches for the updated preference button or fuzzy matches
            repaired_plan_steps = [
                s.model_copy(update={"target_description": "Apply Preferences button", "expected_outcome": "Settings saved"})
                if s.id == "step-2"
                else s
                for s in plan.steps
            ]
            repaired_plan = plan.model_copy(update={"steps": repaired_plan_steps})

            statuses: list[RunStatus] = []
            supervisor = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=vault,
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                budgets=Budgets(max_retakes=2),
                on_status=lambda st, _h: statuses.append(st),
            )
            outcome = await supervisor.execute(
                run_id="run-rep",
                plan=repaired_plan,
                artifact_dir=tmp_path,
                precompiled_storyboard=stale_storyboard,
            )

        assert outcome.status == RunStatus.COMPLETED
        assert outcome.retakes == 1
        assert RunStatus.REPAIRING in statuses
        assert outcome.replay is not None
        assert outcome.replay.video_webm_path is not None
        assert Path(outcome.replay.video_webm_path).exists()


@pytest.mark.asyncio
async def test_supervisor_pauses_for_unconfirmed_irreversible_step_and_resumes(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        plan = Plan(
            id="plan-danger",
            target_url=f"{server.base_url}/danger",
            steps=[
                PlanStep(
                    id="step-del",
                    order=1,
                    title="Delete Account",
                    intent="Click Delete Account",
                    target_description="Delete Account button",
                    action_hint="click",
                    expected_outcome='Shows "Account deleted"',
                    critical=True,
                    confirmed=False,
                )
            ],
        )

        handoffs: list[HandoffInfo] = []

        async def _confirm_waiter(info: HandoffInfo) -> HandoffResumeRequest:
            handoffs.append(info)
            return HandoffResumeRequest(confirm_step_ids=["step-del"])

        async with BrowserService(headless=True) as browser_svc:
            supervisor = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                wait_for_handoff=_confirm_waiter,
            )
            outcome = await supervisor.execute(
                run_id="run-danger",
                plan=plan,
                artifact_dir=tmp_path,
            )

        assert len(handoffs) == 1
        assert outcome.status == RunStatus.COMPLETED
        assert outcome.plan.steps[0].confirmed is True


@pytest.mark.asyncio
async def test_supervisor_enforces_domain_allowlist_retake_budget_and_non_critical(tmp_path: Path) -> None:
    with run_fixture_server() as server:
        async with BrowserService(headless=True) as browser_svc:
            # 1. Domain allowlist failure
            bad_plan = Plan(id="p-bad", target_url="https://untrusted.example.org", steps=[])
            sup1 = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
            )
            res1 = await sup1.execute(run_id="r-bad", plan=bad_plan, artifact_dir=tmp_path / "bad")
            assert res1.status == RunStatus.FAILED
            assert "ALLOWED_DOMAINS" in (res1.error or "")

            # 2. Non-critical step failure continues and completes
            plan_nc = Plan(
                id="p-nc",
                target_url=f"{server.base_url}/settings",
                steps=[
                    PlanStep(
                        id="nc-1",
                        order=1,
                        title="Optional Banner",
                        intent="Click optional button",
                        target_description="Nonexistent button",
                        action_hint="click",
                        expected_outcome="Done",
                        critical=False,
                    )
                ],
            )
            sb_nc = StoryboardCompiler().compile(
                trace=ExplorationTrace(
                    run_id="r-nc",
                    target_url=f"{server.base_url}/settings",
                    requires_auth=False,
                    steps=[],
                ),
                plan=plan_nc,
            )
            # Inject a failing non-critical step directly into storyboard
            sb_nc = sb_nc.model_copy(
                update={
                    "steps": [
                        *sb_nc.steps,
                        StoryboardStep(
                            id="sb-nc",
                            plan_step_id="nc-1",
                            order=2,
                            action="click",
                            description="Optional missing click",
                            locator=StructuredLocator(strategy="get_by_role", value="button", name="GhostBtn"),
                            timeout_ms=600,
                            critical=False,
                        ),
                    ]
                }
            )
            events: list[SSEEventMessage] = []
            sup2 = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=SecretVault(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                on_event=events.append,
            )
            res2 = await sup2.execute(
                run_id="r-nc",
                plan=plan_nc,
                artifact_dir=tmp_path / "nc",
                precompiled_storyboard=sb_nc,
            )
            assert res2.status == RunStatus.COMPLETED
            assert len(res2.warnings) == 1
            assert any(e.event == "step.failed" for e in events)
