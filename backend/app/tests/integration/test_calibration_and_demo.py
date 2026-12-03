"""Integration tests for Module 11: Calibration CLI and offline Demo CLI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.cli.calibrate import DEFAULT_EVAL_FILE, run_calibration
from app.cli.demo import DEFAULT_DEMO_DOC, run_offline_demo
from app.core.config import Settings
from app.models.run import RunStatus


@pytest.mark.asyncio
async def test_calibration_cli_runs_offline_on_evals_and_checks_1080p_screencast(tmp_path: Path) -> None:
    out_file = tmp_path / "calibration.json"
    settings = Settings(_env_file=None, calibration_file=out_file)
    thresholds = await run_calibration(
        settings=settings,
        eval_file=DEFAULT_EVAL_FILE,
        output_file=out_file,
        provider="stub",
        skip_screencast=False,
    )
    assert out_file.exists()
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    assert raw["source"] == "offline_fixture"
    providers = raw["metrics"]["providers"]
    assert len(providers) == 1
    assert providers[0]["action_accuracy"] == pytest.approx(1.0)
    assert providers[0]["ref_accuracy"] == pytest.approx(1.0)
    assert "30fps" in raw["metrics"]["screencast_1080p"]
    assert "60fps" in raw["metrics"]["screencast_1080p"]
    assert raw["metrics"]["screencast_1080p"]["30fps"]["ok"] is True
    assert raw["metrics"]["screencast_1080p"]["60fps"]["ok"] is True
    assert 0.5 <= thresholds.act <= 0.95


@pytest.mark.asyncio
async def test_offline_demo_cli_produces_video_and_report(tmp_path: Path) -> None:
    outcome = await run_offline_demo(doc_path=DEFAULT_DEMO_DOC, output_dir=tmp_path / "demo_out", fps=30)
    assert outcome.status == RunStatus.COMPLETED
    assert outcome.replay is not None
    assert outcome.replay.video_webm_path is not None
    assert Path(outcome.replay.video_webm_path).stat().st_size > 10_000
    if shutil.which("ffmpeg"):
        assert outcome.replay.video_mp4_path is not None
        assert Path(outcome.replay.video_mp4_path).exists()
    assert outcome.replay.report_path is not None
    assert Path(outcome.replay.report_path).exists()
