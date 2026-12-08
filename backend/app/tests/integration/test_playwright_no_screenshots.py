"""Integration tests for screenshot-free Playwright execution, in-memory scripts, and normal speed."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from app.agents.explorer import ExplorerAgent
from app.agents.fallback import VisionFallback
from app.agents.planner import StubPlanner
from app.core.thresholds import Thresholds
from app.models.decisions import (
    BatchDecisionResponse,
    ChoiceQuestion,
    ChoiceResult,
    DecisionImage,
    DecisionQuestion,
    DecisionResult,
    NoulResult,
)
from app.models.plan import Plan, PlanStep
from app.services.browser import BrowserService
from app.services.compiler import StoryboardCompiler
from app.services.decision_client import DecisionClient
from app.services.doc_parser import parse_document
from app.services.recorder import ReplayRecorder
from app.services.secrets import SecretVault
from app.tests.integration.fixture_server import run_fixture_server


class _LowConfidenceDecisionClient(DecisionClient):
    """Simulates ambiguous text decisions so Momus-style Playwright DOM resolution takes over."""

    provider_name = "stub"
    model_name = "low-conf-stub"

    async def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DecisionQuestion],
        *,
        images: Sequence[DecisionImage] = (),
    ) -> BatchDecisionResponse:
        del state
        assert not images, "Screenshots/images must NOT be sent during normal Playwright exploration"
        answers: dict[str, DecisionResult] = {}
        for key, q in questions.items():
            if q.type == "noul":
                val = 0.05 if key == "popup_present" else 0.90 if key == "step_done" else 0.40
                answers[key] = NoulResult(noul=val)
            elif isinstance(q, ChoiceQuestion):
                first_id = next(iter(q.criteria))
                answers[key] = ChoiceResult(
                    choice=first_id,
                    confidence=0.35,
                    probabilities={cid: round(1.0 / len(q.criteria), 4) for cid in q.criteria},
                )
        return BatchDecisionResponse(provider="stub", model="low-conf-stub", answers=answers)


class _ForbiddenVisionFallback(VisionFallback):
    """Fails immediately if screenshot vision fallback is invoked by default."""

    async def suggest(self, **kwargs: Any) -> Any:
        raise AssertionError("VisionFallback MUST NOT run when Playwright DOM resolution is active!")


@pytest.mark.asyncio
async def test_playwright_executes_without_screenshots_at_normal_speed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    guide = (
        "# Walkthrough Script\n"
        '1. Fill "Momus Playwright" into Display Name\n'
        '2. Fill password into API Secret\n'
        '3. Click "Save Settings"\n'
    )
    secret_pw = "PlaywrightSecret!42"

    async def _forbid_screenshot(*args: Any, **kwargs: Any) -> bytes:
        raise AssertionError("capture_masked_screenshot MUST NOT be called when capture_screenshots=False")

    monkeypatch.setattr(BrowserService, "capture_masked_screenshot", _forbid_screenshot)

    with run_fixture_server() as server:
        vault = SecretVault({"password": secret_pw})
        doc = parse_document(guide.encode("utf-8"), "script.md")
        plan: Plan = await StubPlanner().build_plan(
            doc, target_url=f"{server.base_url}/settings", secret_keys=["password"], requires_auth=False
        )
        assert all(bool(s.narration_text and s.narration_text.strip()) for s in plan.steps)

        async with BrowserService(headless=True) as browser_svc:
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=_LowConfidenceDecisionClient(),
                fallback=_ForbiddenVisionFallback(),
                thresholds=Thresholds(act=0.75, verify=0.70, presence=0.70),
                allowed_domains=["127.0.0.1"],
                vault=vault,
                artifact_dir=tmp_path / "explore",
                capture_screenshots=False,
                use_vision_fallback=False,
            )
            trace = await explorer.explore_plan(run_id="run-pw-only", plan=plan)
            assert len(trace.steps) == 3
            assert all(s.verified for s in trace.steps)
            assert all(s.screenshot_path is None for s in trace.steps)
            assert not (tmp_path / "explore" / "screenshots").exists()

            storyboard = StoryboardCompiler().compile(trace=trace, plan=plan, vault=vault)
            recorder = ReplayRecorder(
                browser=browser_svc,
                vault=vault,
                allowed_domains=["127.0.0.1"],
                fps=30,
                capture_screenshots=False,
                normal_speed=True,
                typing_delay_ms=40,
            )

            t0 = time.monotonic()
            replay = await recorder.replay(
                storyboard=storyboard,
                output_dir=tmp_path / "replay_out",
                record_video=True,
                take_name="normal_speed",
            )
            elapsed = time.monotonic() - t0

        assert replay.success is True
        assert elapsed >= 3.5
        assert replay.video_webm_path is not None
        assert Path(replay.video_webm_path).stat().st_size > 10_000
        assert all(o.screenshot_path is None for o in replay.outcomes)
        assert not (tmp_path / "replay_out" / "replay_screenshots").exists()
        assert replay.report_path is not None
        assert secret_pw not in Path(replay.report_path).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_postprocess_populates_narration_script_when_missing() -> None:
    raw = PlanStep(
        id="step-1",
        order=1,
        title="Click Continue",
        intent="Advance to the workspace settings panel.",
        target_description="Continue button",
        action_hint="click",
        expected_outcome="Settings visible",
        narration_text=None,
    )
    doc = parse_document(b"# Demo\n1. Click \"Save Settings\"\n", "demo.md")
    plan = await StubPlanner().build_plan(doc, target_url="http://127.0.0.1:8000/settings")
    assert plan.steps[0].narration_text
    assert raw.narration_text is None
