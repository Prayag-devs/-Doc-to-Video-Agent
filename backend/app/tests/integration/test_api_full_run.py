"""Full end-to-end API, SSE, Alembic migration, and artifact storage integration tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, inspect

from app.core.config import Settings
from app.main import create_app
from app.tests.integration.fixture_server import run_fixture_server


def test_alembic_upgrade_head_creates_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "alembic_test.db"
    backend_root = Path(__file__).resolve().parents[3]
    env = {"DATABASE_URL": f"sqlite:///{db_path.as_posix()}"}
    res = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=backend_root,
        env={**dict(__import__("os").environ), **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    tables = set(inspect(engine).get_table_names())
    engine.dispose()
    assert {"runs", "step_logs", "artifacts"}.issubset(tables)


@pytest.mark.asyncio
async def test_full_run_through_fastapi_and_sse_with_zero_secret_leakage(tmp_path: Path) -> None:
    secret_pw = "ApiFlowSuperSecret#99"
    db_file = tmp_path / "api_test.db"
    artifact_dir = tmp_path / "artifacts"

    settings = Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        artifact_dir=artifact_dir,
        allowed_domains=["127.0.0.1", "localhost"],
        use_stub_clients=True,
        headless=True,
        screencast_fps=30,
    )
    app = create_app(settings)

    guide_md = (
        b"# Full API Walkthrough\n"
        b'1. Fill "API Demo Corp" into Display Name\n'
        b"2. Fill password into API Secret\n"
        b'3. Click "Save Settings"\n'
    )

    with run_fixture_server() as server:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1. Upload preview
                up_resp = await client.post(
                    "/uploads/parse",
                    files={"file": ("walkthrough.md", guide_md, "text/markdown")},
                )
                assert up_resp.status_code == 200
                assert up_resp.json()["title"] == "Full API Walkthrough"

                # 2. Create run via multipart form with secret credentials
                create_resp = await client.post(
                    "/runs",
                    data={
                        "target_url": f"{server.base_url}/settings",
                        "credentials": json.dumps({"password": secret_pw}),
                        "options": json.dumps({"fps": 30, "use_stub": True, "headless": True}),
                    },
                    files={"doc": ("walkthrough.md", guide_md, "text/markdown")},
                )
                assert create_resp.status_code == 201, create_resp.text
                run_data = create_resp.json()
                run_id = run_data["id"]
                assert run_data["status"] == "planned"
                assert secret_pw not in create_resp.text

                # 3. Get and update plan
                plan_resp = await client.get(f"/runs/{run_id}/plan")
                assert plan_resp.status_code == 200
                plan_json = plan_resp.json()
                assert len(plan_json["steps"]) == 3
                plan_json["steps"][0]["chapter_title"] = "Enter Organization Name"

                put_resp = await client.put(
                    f"/runs/{run_id}/plan",
                    json={"steps": plan_json["steps"], "notes": "Reviewed via API"},
                )
                assert put_resp.status_code == 200
                assert put_resp.json()["steps"][0]["chapter_title"] == "Enter Organization Name"

                # 4. Start background run
                start_resp = await client.post(f"/runs/{run_id}/start")
                assert start_resp.status_code == 200

                # 5. Consume SSE stream until run.completed or run.failed
                sse_lines: list[str] = []
                async with client.stream("GET", f"/runs/{run_id}/events", timeout=60.0) as sse_resp:
                    assert sse_resp.status_code == 200
                    async for line in sse_resp.aiter_lines():
                        sse_lines.append(line)
                        if line.startswith("event:") and ("run.completed" in line or "run.failed" in line):
                            # read trailing data line for terminal event
                            continue
                sse_blob = "\n".join(sse_lines)
                assert "event: run.completed" in sse_blob
                assert "event: step.verified" in sse_blob
                assert secret_pw not in sse_blob

                # 6. Inspect final run detail & download video/report artifacts
                detail_resp = await client.get(f"/runs/{run_id}")
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                assert detail["status"] == "completed"
                assert len(detail["steps"]) > 0
                assert secret_pw not in detail_resp.text

                video_arts = [a for a in detail["artifacts"] if a["kind"] == "video_webm"]
                assert len(video_arts) >= 1
                dl_resp = await client.get(video_arts[0]["url"])
                assert dl_resp.status_code == 200
                assert len(dl_resp.content) > 10_000

                # Verify DB file and all disk JSON files contain zero raw secrets
                assert secret_pw.encode("utf-8") not in db_file.read_bytes()
                for json_art in (artifact_dir / run_id).rglob("*.json"):
                    assert secret_pw not in json_art.read_text(encoding="utf-8")
