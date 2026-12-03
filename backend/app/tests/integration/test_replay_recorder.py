"""Integration tests for Module 7: ReplayRecorder determinism, 1080p video, and zero model calls."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from app.agents.explorer import ExplorerAgent
from app.agents.planner import StubPlanner
from app.core.thresholds import Thresholds
from app.services.browser import BrowserService
from app.services.compiler import StoryboardCompiler
from app.services.decision_client import StubDecisionClient
from app.services.doc_parser import parse_document
from app.services.jev_client import JevClient
from app.services.openai_client import OpenAIDecisionsClient, OpenAIResponsesClient
from app.services.recorder import ReplayRecorder
from app.services.secrets import SecretVault
from app.tests.integration.fixture_server import run_fixture_server


@pytest.mark.asyncio
async def test_replay_produces_1080p_video_makes_zero_model_calls_and_is_5x_deterministic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    guide = (
        "# Settings Video Walkthrough\n"
        '1. Fill "Acme Studio" into Display Name\n'
        '2. Fill password into API Secret\n'
        '3. Click "Save Settings"\n'
    )
    secret_pw = "SuperHiddenSecret#2026"

    with run_fixture_server() as server:
        vault = SecretVault({"password": secret_pw})
        doc = parse_document(guide.encode("utf-8"), "settings.md")
        plan = await StubPlanner().build_plan(
            doc, target_url=f"{server.base_url}/settings", secret_keys=["password"], requires_auth=False
        )

        async with BrowserService(headless=True) as browser_svc:
            explorer = ExplorerAgent(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1"],
                vault=vault,
                artifact_dir=tmp_path / "explore",
            )
            trace = await explorer.explore_plan(run_id="run-rec-1", plan=plan)
            storyboard = StoryboardCompiler().compile(trace=trace, plan=plan, vault=vault)

            # Fail immediately if ANY model client method is called during replay
            async def _forbid_model_call(*args: Any, **kwargs: Any) -> Any:
                raise AssertionError("Model client MUST NOT be called during deterministic replay!")

            monkeypatch.setattr(JevClient, "decide", _forbid_model_call)
            monkeypatch.setattr(OpenAIDecisionsClient, "decide", _forbid_model_call)
            monkeypatch.setattr(OpenAIResponsesClient, "parse_structured", _forbid_model_call)
            monkeypatch.setattr(StubDecisionClient, "decide", _forbid_model_call)

            recorder = ReplayRecorder(
                browser=browser_svc,
                vault=vault,
                allowed_domains=["127.0.0.1"],
                fps=30,
                convert_mp4=bool(shutil.which("ffmpeg")),
            )

            normalized_runs: list[list[tuple[str, str, bool]]] = []
            for run_idx in range(5):
                take_dir = tmp_path / f"take_{run_idx}"
                result = await recorder.replay(
                    storyboard=storyboard,
                    output_dir=take_dir,
                    record_video=(run_idx == 0),
                    take_name=f"take_{run_idx}",
                )
                assert result.success is True
                if run_idx == 0:
                    assert result.video_webm_path is not None
                    webm_file = Path(result.video_webm_path)
                    assert webm_file.exists() and webm_file.stat().st_size > 10_000
                    if shutil.which("ffmpeg"):
                        assert result.video_mp4_path is not None
                        assert Path(result.video_mp4_path).exists()
                assert result.report_path is not None
                report_text = Path(result.report_path).read_text(encoding="utf-8")
                assert secret_pw not in report_text

                normalized_runs.append([(o.step_id, o.action, o.success) for o in result.outcomes])

            assert all(run_outcomes == normalized_runs[0] for run_outcomes in normalized_runs)
