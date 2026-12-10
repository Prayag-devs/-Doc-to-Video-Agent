"""Full end-to-end API, SSE, Alembic migration, and artifact storage integration tests."""

from __future__ import annotations

import asyncio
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
    assert {"runs", "step_logs", "artifacts", "video_edits"}.issubset(tables)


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

                # Verify model_info is populated on RunDetail
                assert detail["model_info"] is not None
                assert detail["model_info"]["decision_provider"] == "stub"

                # Verify retry is rejected (409) when run is completed
                bad_retry = await client.post(f"/runs/{run_id}/retry")
                assert bad_retry.status_code == 409

                # Create a run, cancel it, then retry it via POST /runs/{id}/retry
                c2_resp = await client.post(
                    "/runs",
                    json={
                        "target_url": f"{server.base_url}/settings",
                        "doc_text": '# Retry Flow\n1. Fill "Retry Corp" into Display Name\n2. Click "Save Settings"\n',
                        "options": {"fps": 30, "use_stub": True, "headless": True},
                    },
                )
                assert c2_resp.status_code == 201
                retry_id = c2_resp.json()["id"]
                cancel_resp = await client.post(f"/runs/{retry_id}/cancel")
                assert cancel_resp.status_code == 200
                assert cancel_resp.json()["status"] == "cancelled"

                retry_resp = await client.post(f"/runs/{retry_id}/retry")
                assert retry_resp.status_code == 200
                async with client.stream("GET", f"/runs/{retry_id}/events", timeout=60.0) as retry_sse:
                    assert retry_sse.status_code == 200
                    lines2 = [line async for line in retry_sse.aiter_lines()]
                assert "event: run.completed" in "\n".join(lines2)

                # Create a run using only agent_prompt and refine it via POST /runs/{id}/prompt
                prompt_run_resp = await client.post(
                    "/runs",
                    json={
                        "target_url": f"{server.base_url}/settings",
                        "options": {
                            "fps": 30,
                            "use_stub": True,
                            "headless": True,
                            "test_environment": True,
                            "agent_prompt": "1. Enter Contact Name\n2. Click \"Save Settings\"",
                        },
                    },
                )
                assert prompt_run_resp.status_code == 201, prompt_run_resp.text
                prompt_run_id = prompt_run_resp.json()["id"]
                assert len(prompt_run_resp.json()["plan"]["missing_data_step_ids"]) >= 1

                td_resp = await client.post(
                    f"/runs/{prompt_run_id}/prompt",
                    json={"prompt": "", "use_agent_test_data": True},
                )
                assert td_resp.status_code == 200
                td_plan = td_resp.json()
                assert td_plan["test_data_applied"] is True
                assert td_plan["missing_data_step_ids"] == []
                assert td_plan["steps"][0]["input_value"] not in {None, "", "Sample entry"}

                refine_resp = await client.post(
                    f"/runs/{prompt_run_id}/prompt",
                    json={"prompt": 'Set Contact Name to "Custom QA Contact"', "use_agent_test_data": False},
                )
                assert refine_resp.status_code == 200
                assert refine_resp.json()["steps"][0]["input_value"] == "Custom QA Contact"

                # Pause, Resume, and active Cancel lifecycle
                ctrl_resp = await client.post(
                    "/runs",
                    json={
                        "target_url": f"{server.base_url}/settings",
                        "doc_text": '# Pause Flow\n1. Fill "Pause Demo" into Display Name\n2. Click "Save Settings"\n',
                        "options": {"fps": 30, "use_stub": True, "headless": True},
                    },
                )
                assert ctrl_resp.status_code == 201
                ctrl_id = ctrl_resp.json()["id"]
                assert (await client.post(f"/runs/{ctrl_id}/start")).status_code == 200

                pause_resp = await client.post(f"/runs/{ctrl_id}/pause")
                assert pause_resp.status_code == 200
                assert pause_resp.json()["status"] == "paused"

                resume_resp = await client.post(f"/runs/{ctrl_id}/resume", json={})
                assert resume_resp.status_code == 200
                assert resume_resp.json()["status"] in {"exploring", "compiling", "recording", "completed"}

                await asyncio.sleep(0.05)
                active_cancel = await client.post(f"/runs/{ctrl_id}/cancel")
                assert active_cancel.status_code == 200
                assert active_cancel.json()["status"] == "cancelled"

                # Resolve with AI + Scan lifecycle on blocking/warning plan
                dirty_resp = await client.post(
                    "/runs",
                    json={
                        "target_url": f"{server.base_url}/settings",
                        "doc_text": '# Blocking Scan Flow\n1. Enter Contact Name\n2. Click "Save Settings"\n3. Click "Delete Workspace"\n',
                        "options": {"fps": 30, "use_stub": True, "headless": True, "test_environment": True},
                    },
                )
                assert dirty_resp.status_code == 201
                dirty_id = dirty_resp.json()["id"]
                assert any(a["severity"] == "blocking" for a in dirty_resp.json()["plan"]["ambiguities"])

                resolve_resp = await client.post(f"/runs/{dirty_id}/resolve", json={})
                assert resolve_resp.status_code == 200
                scan_after_resolve = await client.post(f"/runs/{dirty_id}/scan", json={})
                assert scan_after_resolve.status_code == 200
                scan_payload = scan_after_resolve.json()
                assert scan_payload["has_issues"] is True
                assert scan_payload["blocking_count"] == 1
                assert scan_payload["plan"]["missing_data_step_ids"] == []

                confirmed_steps = [
                    {**s, "confirmed": True} for s in scan_payload["plan"]["steps"]
                ]
                clean_scan = await client.post(
                    f"/runs/{dirty_id}/scan",
                    json={"steps": confirmed_steps},
                )
                assert clean_scan.status_code == 200
                clean_payload = clean_scan.json()
                assert clean_payload["has_issues"] is False
                assert clean_payload["blocking_count"] == 0
                assert clean_payload["warning_count"] == 0
                assert "no warnings" in clean_payload["message"].lower()
