"""Integration tests for manual Gemini 3.8 TTS narration + separate MP3/timestamp exports."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.main import create_app
from app.tests.integration.fixture_server import run_fixture_server


@pytest.mark.asyncio
async def test_narrated_api_run_exports_muxed_mp4_audio_and_timestamps(tmp_path: Path) -> None:
    secret_pw = "NarrateSecret#77"
    db_file = tmp_path / "narrate_api.db"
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
        b"# Narrated Walkthrough\n"
        b'1. Fill "Voice Studio" into Display Name\n'
        b"2. Fill password into API Secret\n"
        b'3. Click "Save Settings"\n'
    )

    with run_fixture_server() as server:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1. Voice list & preview endpoints work cleanly offline
                voices_resp = await client.get("/runs/voices")
                assert voices_resp.status_code == 200
                voices_payload = voices_resp.json()
                assert voices_payload["default_model"] == "gemini-3.8-flash-tts"
                assert any(v["name"] == "Kore" for v in voices_payload["voices"])

                preview_resp = await client.get("/runs/voices/preview", params={"voice": "Puck"})
                assert preview_resp.status_code == 200
                assert preview_resp.headers["content-type"].startswith("audio/wav")
                assert preview_resp.content[:4] == b"RIFF"

                # 2. Create run with narration initially off
                create_resp = await client.post(
                    "/runs",
                    data={
                        "target_url": f"{server.base_url}/settings",
                        "credentials": json.dumps({"password": secret_pw}),
                        "options": json.dumps({"fps": 30, "use_stub": True, "headless": True, "narrate": False}),
                    },
                    files={"doc": ("walkthrough.md", guide_md, "text/markdown")},
                )
                assert create_resp.status_code == 201, create_resp.text
                run_id = create_resp.json()["id"]

                # 3. Manually turn on narration & customize step 1 narration_text in Plan Review
                plan = create_resp.json()["plan"]
                plan["steps"][0]["narration_text"] = "Entering Voice Studio into the display name field."
                put_resp = await client.put(
                    f"/runs/{run_id}/plan",
                    json={
                        "steps": plan["steps"],
                        "notes": "Manual narration enabled",
                        "narrate": True,
                        "tts_model": "gemini-3.8-flash-lite-tts",
                        "tts_voice": "Puck",
                        "tts_style": "clear studio walkthrough",
                    },
                )
                assert put_resp.status_code == 200

                # 4. Start run & wait for SSE completion
                start_resp = await client.post(f"/runs/{run_id}/start")
                assert start_resp.status_code == 200
                assert start_resp.json()["options"]["narrate"] is True

                async with client.stream("GET", f"/runs/{run_id}/events", timeout=90.0) as sse_resp:
                    assert sse_resp.status_code == 200
                    lines: list[str] = []
                    async for line in sse_resp.aiter_lines():
                        lines.append(line)
                    sse_blob = "\n".join(lines)
                assert "event: run.completed" in sse_blob
                assert secret_pw not in sse_blob

                # 5. Inspect final run detail and download separate MP3 & timestamp artifacts
                detail_resp = await client.get(f"/runs/{run_id}")
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                assert detail["status"] == "completed"
                assert secret_pw not in detail_resp.text

                ts_arts = [a for a in detail["artifacts"] if a["kind"] == "timestamps"]
                json_ts = next((a for a in ts_arts if a["name"].endswith(".json")), None)
                srt_ts = next((a for a in ts_arts if a["name"].endswith(".srt")), None)
                assert json_ts is not None
                assert srt_ts is not None

                ts_resp = await client.get(json_ts["url"])
                assert ts_resp.status_code == 200
                ts_data = ts_resp.json()
                assert ts_data["total_clips"] == 3
                assert len(ts_data["events"]) == 3
                assert ts_data["events"][0]["text"] == "Entering Voice Studio into the display name field."
                assert "start_timecode" in ts_data["events"][0]
                assert secret_pw not in ts_resp.text

                srt_resp = await client.get(srt_ts["url"])
                assert srt_resp.status_code == 200
                assert "-->" in srt_resp.text
                assert secret_pw not in srt_resp.text

                if shutil.which("ffmpeg"):
                    mp3_art = next((a for a in detail["artifacts"] if a["kind"] == "audio_mp3"), None)
                    mp4_art = next((a for a in detail["artifacts"] if a["kind"] == "video_mp4"), None)
                    assert mp3_art is not None
                    assert mp4_art is not None

                    mp3_dl = await client.get(mp3_art["url"])
                    assert mp3_dl.status_code == 200
                    assert mp3_dl.headers["content-type"].startswith("audio/mpeg")
                    assert len(mp3_dl.content) > 100

                    mp4_dl = await client.get(mp4_art["url"])
                    assert mp4_dl.status_code == 200
                    assert len(mp4_dl.content) > 10_000

                    # Verify MP4 has an audio stream muxed directly inside
                    mp4_disk = artifact_dir / run_id / mp4_art["path"]
                    probe = subprocess.run(
                        ["ffmpeg", "-i", str(mp4_disk)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert "Audio:" in probe.stderr
