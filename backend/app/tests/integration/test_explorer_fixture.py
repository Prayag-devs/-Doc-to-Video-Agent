"""Integration tests for ExplorerAgent completing fixture flows unattended and triggering handoffs."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agents.explorer import ExplorerAgent, HandoffRequiredError
from app.agents.fallback import StubVisionFallback
from app.agents.planner import StubPlanner
from app.core.thresholds import Thresholds
from app.models.run import SSEEventMessage
from app.services.browser import BrowserService
from app.services.decision_client import StubDecisionClient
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
