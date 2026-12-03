"""Offline end-to-end demo CLI (`make demo`) producing a 1080p video and step report with no API keys."""

from __future__ import annotations

import argparse
import asyncio
import shutil
from pathlib import Path

from app.agents.planner import StubPlanner
from app.agents.supervisor import Supervisor, SupervisorOutcome
from app.core.thresholds import Thresholds
from app.services.browser import BrowserService
from app.services.decision_client import StubDecisionClient
from app.services.doc_parser import parse_document
from app.services.secrets import SecretVault
from app.tests.integration.fixture_server import run_fixture_server

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DEMO_DOC = REPO_ROOT / "evals" / "golden_walkthrough.md"
DEFAULT_DEMO_OUT = REPO_ROOT / "artifacts" / "demo"


async def run_offline_demo(
    *,
    doc_path: Path = DEFAULT_DEMO_DOC,
    output_dir: Path = DEFAULT_DEMO_OUT,
    fps: int = 30,
) -> SupervisorOutcome:
    """Run the full Explore -> Compile -> Replay pipeline offline on the local fixture site."""
    doc_bytes = doc_path.read_bytes()
    parsed = parse_document(doc_bytes, doc_path.name)
    vault = SecretVault({"username": "demo@example.com", "password": "DemoOfflinePassword!1"})

    with run_fixture_server(require_auth_for_dashboard=True) as server:
        plan = await StubPlanner().build_plan(
            parsed,
            target_url=f"{server.base_url}/dashboard",
            secret_keys=vault.keys(),
            requires_auth=True,
        )
        async with BrowserService(viewport_width=1920, viewport_height=1080, headless=True) as browser_svc:
            supervisor = Supervisor(
                browser=browser_svc,
                decision_client=StubDecisionClient(),
                vault=vault,
                thresholds=Thresholds(),
                allowed_domains=["127.0.0.1", "localhost"],
                fps=fps,
                convert_mp4=bool(shutil.which("ffmpeg")),
            )
            return await supervisor.execute(
                run_id="demo-offline",
                plan=plan,
                artifact_dir=output_dir,
                login_url=f"{server.base_url}/login",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline doc2video demo against local fixture site.")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DEMO_DOC)
    parser.add_argument("--out", type=Path, default=DEFAULT_DEMO_OUT)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    outcome = asyncio.run(run_offline_demo(doc_path=args.doc, output_dir=args.out, fps=args.fps))
    print(f"Demo status: {outcome.status.value}")
    if outcome.replay:
        print(f"WebM video: {outcome.replay.video_webm_path}")
        print(f"MP4 video:  {outcome.replay.video_mp4_path}")
        print(f"Report:     {outcome.replay.report_path}")
    if outcome.error:
        raise SystemExit(f"Demo failed: {outcome.error}")


if __name__ == "__main__":
    main()
