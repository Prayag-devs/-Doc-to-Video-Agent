"""Integration tests for Edit Video Mode: upload, STT, AI polish, edits, lossless mux, and downloads."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from gemini_audio_pipeline import probe_media_info

from app.core.config import Settings
from app.main import create_app
from app.models.video_edit import TranscriptSegment
from app.services.openai_client import OpenAIResponsesClient
from app.services.video_editor import OpenAITranscriptPolisher


def _build_sample_mp4(path: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=15:duration=2.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


@pytest.mark.asyncio
async def test_video_edit_full_lifecycle_stub_mode_and_validation(tmp_path: Path) -> None:
    src_video = _build_sample_mp4(tmp_path / "demo_walkthrough.mp4")
    src_probe = probe_media_info(src_video)
    db_file = tmp_path / "vedit_test.db"
    artifact_dir = tmp_path / "artifacts"

    settings = Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        artifact_dir=artifact_dir,
        use_stub_clients=True,
        max_video_upload_mb=50,
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Reject unsupported extension cleanly
            bad_ext = await client.post(
                "/video-edits",
                files={"video": ("not_a_video.txt", b"hello", "text/plain")},
            )
            assert bad_ext.status_code == 400

            # Upload real MP4 -> auto extract audio, transcribe (stub), and AI polish (stub)
            upload_res = await client.post(
                "/video-edits",
                files={"video": ("demo_walkthrough.mp4", src_video.read_bytes(), "video/mp4")},
                data={
                    "auto_polish": "true",
                    "options": json.dumps(
                        {
                            "polish_prompt": "Make narration concise and executive.",
                            "tts_model": "gemini-3.8-flash-tts",
                            "tts_voice": "Puck",
                            "tts_style": "warm executive product presentation",
                            "audio_mode": "replace",
                            "use_stub": True,
                        }
                    ),
                },
            )
            assert upload_res.status_code == 201, upload_res.text
            created = upload_res.json()
            edit_id = created["id"]
            assert created["media"]["vcodec"] == "h264"
            assert created["media"]["has_audio"] is True

            ready_payload = created
            for _ in range(40):
                r = await client.get(f"/video-edits/{edit_id}")
                assert r.status_code == 200
                ready_payload = r.json()
                if ready_payload["status"] == "ready":
                    break
                await asyncio.sleep(0.05)
            assert ready_payload["status"] == "ready"
            assert len(ready_payload["segments"]) == 2
            assert "Uh " not in ready_payload["segments"][0]["edited_text"]
            assert "going to" in ready_payload["segments"][0]["edited_text"]

            # Manual inline segment edit + style change persisted
            edited_segs = ready_payload["segments"]
            edited_segs[0]["edited_text"] = "Welcome to the executive Optimo360 walkthrough."
            save_res = await client.put(
                f"/video-edits/{edit_id}/segments",
                json={
                    "segments": edited_segs,
                    "options": {
                        "tts_model": "gemini-3.8-flash-tts",
                        "tts_voice": "Aoede",
                        "tts_style": "crisp, upbeat technical demo narration",
                        "preserve_timing": True,
                        "audio_mode": "replace",
                        "use_stub": True,
                    },
                },
            )
            assert save_res.status_code == 200
            assert save_res.json()["options"]["tts_voice"] == "Aoede"

            # Re-polish from raw speech with custom instruction
            polish_res = await client.post(
                f"/video-edits/{edit_id}/polish",
                json={"polish_prompt": "Keep technical clarity high", "use_raw": True},
            )
            assert polish_res.status_code == 200
            assert "Keep technical clarity high" in (polish_res.json().get("polish_summary") or "")

            # Render updated audio onto untouched video track (-c:v copy)
            render_res = await client.post(
                f"/video-edits/{edit_id}/render",
                json={
                    "options": {
                        "tts_model": "gemini-3.8-flash-tts",
                        "tts_voice": "Aoede",
                        "tts_style": "crisp, upbeat technical demo narration",
                        "preserve_timing": True,
                        "audio_mode": "replace",
                        "use_stub": True,
                    }
                },
            )
            assert render_res.status_code == 200
            done_payload = render_res.json()
            for _ in range(60):
                r = await client.get(f"/video-edits/{edit_id}")
                assert r.status_code == 200
                done_payload = r.json()
                if done_payload["status"] == "completed":
                    break
                await asyncio.sleep(0.05)
            assert done_payload["status"] == "completed", done_payload

            kinds = {a["kind"]: a for a in done_payload["artifacts"]}
            assert {"source_video", "edited_video", "audio_mp3", "transcript_json", "subtitles_srt"}.issubset(
                kinds.keys()
            )

            # Verify downloaded edited video preserves original video resolution/codec seamlessly
            dl_video = await client.get(kinds["edited_video"]["url"])
            assert dl_video.status_code == 200
            out_path = tmp_path / "downloaded_edited.mp4"
            out_path.write_bytes(dl_video.content)
            out_probe = probe_media_info(out_path)
            assert out_probe.vcodec == src_probe.vcodec == "h264"
            assert out_probe.width == src_probe.width == 320
            assert out_probe.height == src_probe.height == 240
            assert out_probe.has_audio is True

            # Path traversal must fail with 404
            trav = await client.get(f"/video-edits/{edit_id}/artifacts/../../secrets.txt")
            assert trav.status_code == 404

            listed = await client.get("/video-edits")
            assert listed.status_code == 200 and any(item["id"] == edit_id for item in listed.json())


@pytest.mark.asyncio
async def test_openai_transcript_polisher_fixes_grammar_preserving_timestamps() -> None:
    payload = {
        "segments": [
            {
                "id": "seg-1",
                "polished_text": "Welcome to Optimo360. Let's open the Customers dashboard.",
            }
        ],
        "summary": "Corrected spelling, grammar, and removed filler words.",
    }

    def handler(_req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "resp_polish_1",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_p1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 12,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 8,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 20,
                },
            },
        )

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    resp_client = OpenAIResponsesClient(api_key="sk-test-key", http_client=http_client)
    polisher = OpenAITranscriptPolisher(client=resp_client, model="gpt-6.2-sol")
    segs = [
        TranscriptSegment(
            id="seg-1",
            index=1,
            start_ms=0,
            end_ms=4200,
            raw_text="uh welcome to optimo360 lets open teh customers dashbord",
            edited_text="uh welcome to optimo360 lets open teh customers dashbord",
        )
    ]
    try:
        updated, summary = await polisher.polish(segs, custom_prompt="Make executive and clear.")
    finally:
        await resp_client.aclose()

    assert updated[0].edited_text == "Welcome to Optimo360. Let's open the Customers dashboard."
    assert updated[0].start_ms == 0 and updated[0].end_ms == 4200
    assert "grammar" in summary.lower()


@pytest.mark.asyncio
async def test_sync_continuity_silence_detection_ai_proposals_and_music_api(tmp_path: Path) -> None:
    import math
    import struct
    import wave

    from gemini_audio_pipeline import analyze_wav_activity

    from app.services.video_edit_sync import (
        align_segments_with_audio,
        detect_audio_timeline_issues,
        merge_broken_sentences,
    )

    # 1. Sentence continuity + waveform gap/silence detection
    sr = 16_000
    samples: list[int] = []
    # 7.0s timeline: speech [0.5-2.5s], silence [2.5-5.5s] (3.0s), un-transcribed speech [5.6-6.6s]
    for i in range(sr * 7):
        t = i / sr
        if (0.5 <= t < 2.5) or (5.6 <= t < 6.6):
            samples.append(int(0.42 * 32767 * math.sin(2.0 * math.pi * 440.0 * t)))
        else:
            samples.append(0)
    wav_file = tmp_path / "gaps.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    report = analyze_wav_activity(wav_file, min_silence_ms=800)
    raw_broken = [
        TranscriptSegment(
            id="s1",
            index=1,
            start_ms=100,
            end_ms=1400,
            raw_text="Today we are opening",
            edited_text="Today we are opening",
        ),
        TranscriptSegment(
            id="s2",
            index=2,
            start_ms=1550,
            end_ms=2700,
            raw_text="the main customer dashboard.",
            edited_text="the main customer dashboard.",
        ),
    ]
    aligned = align_segments_with_audio(raw_broken, report, duration_ms=7000)
    assert aligned[0].start_ms >= 450  # trimmed dead leading silence before 0.5s speech onset

    merged = merge_broken_sentences(aligned)
    assert len(merged) == 1
    assert merged[0].origin == "merged_sentence"
    assert merged[0].raw_text == "Today we are opening the main customer dashboard."
    assert merged[0].source_segment_ids == ["s1", "s2"]

    issues = detect_audio_timeline_issues(merged, report, duration_ms=7000)
    kinds = {iss.kind for iss in issues}
    assert "speech_without_transcript" in kinds
    assert "silent_section" in kinds

    # 2. Full API test: local NCM-style folder scanning + license verification, AI audio pick, Fill Gaps preview, & Comparison/Anomalies
    local_music = tmp_path / "ncm_local"
    local_music.mkdir()
    untagged_mp3 = local_music / "soft-ambient-walkthrough.mp3"
    corp_mp3 = local_music / "corporate-presentation-licensed.mp3"
    for mp3_out, freq in ((untagged_mp3, 330), (corp_mp3, 440)):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:duration=3.0",
                "-c:a",
                "libmp3lame",
                "-q:a",
                "4",
                str(mp3_out),
            ],
            check=True,
            capture_output=True,
        )
    (local_music / "corporate-presentation-licensed.license.json").write_text(
        json.dumps(
            {
                "license_name": "Royalty-Free Commercial License",
                "commercial_use_allowed": True,
                "attribution_required": False,
                "attribution_text": "Licensed for commercial walkthrough videos.",
            }
        ),
        encoding="utf-8",
    )

    src_video = _build_sample_mp4(tmp_path / "sync_demo.mp4")
    db_file = tmp_path / "vedit_sync.db"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        artifact_dir=tmp_path / "arts",
        local_music_dir=local_music,
        use_stub_clients=True,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            music_res = await client.get("/video-edits/music")
            assert music_res.status_code == 200
            tracks = {t["file_name"]: t for t in music_res.json()}
            assert "soft-ambient-walkthrough.mp3" in tracks
            assert tracks["soft-ambient-walkthrough.mp3"]["license_status"] == "unverified"
            assert tracks["soft-ambient-walkthrough.mp3"]["commercial_use_allowed"] is False
            assert tracks["corporate-presentation-licensed.mp3"]["license_status"] == "verified_commercial"
            assert tracks["corporate-presentation-licensed.mp3"]["commercial_use_allowed"] is True
            preview_res = await client.get(tracks["corporate-presentation-licensed.mp3"]["preview_url"])
            assert preview_res.status_code == 200 and len(preview_res.content) > 500

            up = await client.post(
                "/video-edits",
                files={"video": ("sync_demo.mp4", src_video.read_bytes(), "video/mp4")},
                data={"auto_polish": "true", "options": json.dumps({"use_stub": True})},
            )
            assert up.status_code == 201
            edit_id = up.json()["id"]

            detail = up.json()
            for _ in range(50):
                r = await client.get(f"/video-edits/{edit_id}")
                detail = r.json()
                if detail["status"] == "ready":
                    break
                await asyncio.sleep(0.05)
            assert detail["status"] == "ready"
            assert detail["progress_pct"] == 100
            assert len(detail["activity_log"]) >= 4
            assert detail["comparison"] is not None
            assert detail["comparison"]["overall_status"] == "validated"
            orig_snapshot = json.loads(json.dumps(detail["original_segments"]))
            assert len(orig_snapshot) == len(detail["segments"])
            assert "Uh " in orig_snapshot[0]["raw_text"]
            assert "Uh " not in detail["segments"][0]["edited_text"]

            # AI Background Audio Selection with commercial_use=True must strictly select verified commercial track
            sel_res = await client.post(
                f"/video-edits/{edit_id}/select-audio",
                json={"commercial_use": True, "preference_note": "professional demo"},
            )
            assert sel_res.status_code == 200
            sel_detail = sel_res.json()
            assert sel_detail["ai_audio_selection"]["selected_track_id"] == tracks["corporate-presentation-licensed.mp3"]["id"]
            assert sel_detail["ai_audio_selection"]["commercial_use_permitted"] is True
            assert sel_detail["options"]["background_music_id"] == tracks["corporate-presentation-licensed.mp3"]["id"]

            # Rejecting unverified commercial render if user manually forces unverified track
            bad_save = await client.put(
                f"/video-edits/{edit_id}/segments",
                json={
                    "segments": sel_detail["segments"],
                    "options": {**sel_detail["options"], "commercial_use": True, "background_music_id": tracks["soft-ambient-walkthrough.mp3"]["id"]},
                },
            )
            assert bad_save.status_code == 400

            # Prompt AI to suggest narration -> preview without mutating segments, reject cleanly
            prop_res = await client.post(
                f"/video-edits/{edit_id}/ai-edit",
                json={
                    "prompt": "Add narration to this silent section explaining the step.",
                    "playhead_ms": 2000,
                    "mode": "fill_gap",
                },
            )
            assert prop_res.status_code == 200
            pending = prop_res.json()["proposals"][0]
            assert pending["status"] == "pending"
            assert pending["is_ai_generated_content"] is True
            rej = await client.post(
                f"/video-edits/{edit_id}/proposals/{pending['id']}/resolve",
                json={"decision": "reject"},
            )
            assert rej.status_code == 200 and rej.json()["proposals"][0]["status"] == "rejected"

            # Dedicated 'Fill Gaps with AI' button flow: insert a large gap, generate preview audio, regenerate, approve
            segs_with_gap = json.loads(json.dumps(detail["segments"]))
            segs_with_gap[0]["end_ms"] = 600
            segs_with_gap[1]["start_ms"] = 3400
            segs_with_gap[1]["end_ms"] = 4400
            gap_saved = await client.put(f"/video-edits/{edit_id}/segments", json={"segments": segs_with_gap})
            assert gap_saved.status_code == 200

            fg_res = await client.post(f"/video-edits/{edit_id}/fill-gaps", json={"max_gaps": 2})
            assert fg_res.status_code == 200, fg_res.text
            fg_prop = [p for p in fg_res.json()["proposals"] if p["status"] == "pending"][-1]
            assert fg_prop["operations"][0]["preview_audio_url"] is not None
            audio_prev = await client.get(fg_prop["operations"][0]["preview_audio_url"])
            assert audio_prev.status_code == 200 and audio_prev.content[:4] == b"RIFF"

            # Approve AI gap fill -> applies to AI transcript without changing Original Transcript
            app_fg = await client.post(
                f"/video-edits/{edit_id}/proposals/{fg_prop['id']}/resolve",
                json={"decision": "approve"},
            )
            assert app_fg.status_code == 200
            assert len(app_fg.json()["segments"]) == 3
            assert app_fg.json()["original_segments"] == orig_snapshot

            # Introduce an intentional overlap -> comparison flags RED critical anomaly (not auto-fixed)
            overlap_segs = json.loads(json.dumps(detail["segments"]))
            overlap_segs[0]["end_ms"] = 2500
            overlap_segs[1]["start_ms"] = 1200
            overlap_segs[1]["end_ms"] = 3500
            ov_res = await client.put(f"/video-edits/{edit_id}/segments", json={"segments": overlap_segs})
            assert ov_res.status_code == 200
            cmp_ov = ov_res.json()["comparison"]
            assert cmp_ov["overall_status"] == "critical"
            crit_anoms = [a for a in cmp_ov["anomalies"] if a["severity"] == "critical"]
            assert any(a["kind"] == "audio_overlap" for a in crit_anoms)

            # Explicitly approve anomaly correction -> re-runs validation and clears critical state
            ov_id = next(a["id"] for a in crit_anoms if a["kind"] == "audio_overlap")
            fixed_res = await client.post(
                f"/video-edits/{edit_id}/anomalies/{ov_id}/resolve",
                json={"decision": "approve"},
            )
            assert fixed_res.status_code == 200
            assert fixed_res.json()["comparison"]["critical_count"] == 0

            # Render final video with mixed commercial track from local dir (fade + loop/trim)
            rend = await client.post(f"/video-edits/{edit_id}/render")
            assert rend.status_code == 200
            for _ in range(60):
                r = await client.get(f"/video-edits/{edit_id}")
                done = r.json()
                if done["status"] == "completed":
                    break
                await asyncio.sleep(0.05)
            assert done["status"] == "completed", done
            assert done["original_segments"] == orig_snapshot
            assert done["comparison"]["critical_count"] == 0, done["comparison"]["anomalies"]

            # Simulate an interrupted rendering row left in DB and verify startup recovers it cleanly
            async with app.state.session_factory() as session:
                from app.db.models import VideoEditRecord

                rec = await session.get(VideoEditRecord, edit_id)
                assert rec is not None
                rec.status = "rendering"
                rec.error = None
                await session.commit()

            recovered = await app.state.video_editor.recover_stale_jobs()
            assert recovered == 1
            after_rec = (await client.get(f"/video-edits/{edit_id}")).json()
            assert after_rec["status"] == "failed"
            assert "Interrupted before completion" in (after_rec["error"] or "")

            # Clicking Retry resumes from saved transcript & cached TTS clips with 0 wasted tokens
            retry_res = await client.post(f"/video-edits/{edit_id}/retry")
            assert retry_res.status_code == 200
            for _ in range(60):
                r = await client.get(f"/video-edits/{edit_id}")
                retried = r.json()
                if retried["status"] == "completed":
                    break
                await asyncio.sleep(0.05)
            assert retried["status"] == "completed", retried
            assert retried["original_segments"] == orig_snapshot
            assert any("Retrying render from saved checkpoint" in a["operation"] for a in retried["activity_log"])

            # Even if DB accidentally still has stale 'rendering' with no live task, /render must NOT 409
            async with app.state.session_factory() as session:
                rec2 = await session.get(VideoEditRecord, edit_id)
                assert rec2 is not None
                rec2.status = "rendering"
                await session.commit()
            stale_render_res = await client.post(f"/video-edits/{edit_id}/render")
            assert stale_render_res.status_code == 200
            for _ in range(60):
                r = await client.get(f"/video-edits/{edit_id}")
                if r.json()["status"] == "completed":
                    break
                await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_rate_limit_dynamic_wait_and_auto_retry(tmp_path: Path) -> None:
    from gemini_audio_pipeline import StubTTSEngine

    from app.services.video_editor import _extract_rate_limit_retry_seconds

    assert _extract_rate_limit_retry_seconds(RuntimeError("Please retry in 28s or upgrade.")) == (28.0, False)
    assert _extract_rate_limit_retry_seconds(RuntimeError("Please retry in 1m15s")) == (75.0, False)
    assert _extract_rate_limit_retry_seconds(RuntimeError("Please retry in 500ms")) == (0.5, False)
    assert _extract_rate_limit_retry_seconds(
        RuntimeError("limit: 100 requests per day on Tier 1. Please retry in 8m5s")
    ) == (485.0, True)

    src_video = _build_sample_mp4(tmp_path / "rl_demo.mp4")
    db_file = tmp_path / "rl_test.db"
    artifact_dir = tmp_path / "artifacts_rl"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        artifact_dir=artifact_dir,
        use_stub_clients=True,
    )
    assert settings.max_video_upload_mb == 500
    app = create_app(settings)

    class _RateLimitedThenOkTTS:
        def __init__(self) -> None:
            self._delegate = StubTTSEngine()
            self._failed_once = False

        def has_cached_clip(self, *, text: str, style: str | None = None, voice: str = "Kore") -> bool:
            return bool(self._delegate.has_cached_clip(text=text, style=style, voice=voice))

        def synthesize(
            self,
            step_id: int,
            text: str,
            output_dir: Path,
            style: str | None = None,
            voice: str = "Kore",
        ) -> Any:
            if not self._failed_once:
                self._failed_once = True
                raise RuntimeError(
                    "Error code: 429 - {'error': {'message': 'Rate limit exceeded for model gemini-3.8-flash-tts "
                    "(limit: 10 requests per minute on Tier 1). Please retry in 100ms or upgrade your tier.', "
                    "'code': 'too_many_requests'}}"
                )
            return self._delegate.synthesize(step_id, text, output_dir, style=style, voice=voice)

    flaky_tts = _RateLimitedThenOkTTS()

    async with app.router.lifespan_context(app):
        app.state.video_editor._build_tts = lambda _options: flaky_tts
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            up = await client.post(
                "/video-edits",
                files={"video": ("rl_demo.mp4", src_video.read_bytes(), "video/mp4")},
                data={"auto_polish": "false", "options": json.dumps({"use_stub": True})},
            )
            assert up.status_code == 201
            edit_id = up.json()["id"]
            for _ in range(40):
                r = await client.get(f"/video-edits/{edit_id}")
                if r.json()["status"] == "ready":
                    break
                await asyncio.sleep(0.05)

            rend = await client.post(f"/video-edits/{edit_id}/render")
            assert rend.status_code == 200
            done = rend.json()
            for _ in range(80):
                r = await client.get(f"/video-edits/{edit_id}")
                done = r.json()
                if done["status"] in {"completed", "failed"}:
                    break
                await asyncio.sleep(0.05)
            assert done["status"] == "completed", done
            assert any("Rate limit pause" in a["operation"] for a in done["activity_log"])

            # Verify 10 calls/min sliding-window RPM limiter paces calls cleanly
            editor = app.state.video_editor
            assert editor._tts_max_rpm == 10
            editor._tts_call_timestamps.clear()
            editor._tts_max_rpm = 2
            editor._tts_rpm_window_sec = 0.25
            for idx in range(1, 4):
                await editor._acquire_tts_rpm_slot(
                    edit_id,
                    seg_index=idx,
                    pos=idx,
                    total_steps=3,
                    progress_pct=20 + idx,
                )
            after_rpm = (await client.get(f"/video-edits/{edit_id}")).json()
            assert any("Pacing TTS (2 calls/min)" in a["operation"] for a in after_rpm["activity_log"])


@pytest.mark.asyncio
async def test_create_audio_from_timestamped_script_and_rows(tmp_path: Path) -> None:
    from app.services.video_editor import VideoEditValidationError, parse_timestamped_script

    parsed = parse_timestamped_script(
        "[00:00 - 00:04] Welcome to Optimo360.\n"
        "00:04 -> 00:08.500 Click Login to continue.\n"
        "00:09 Opening Dashboard view."
    )
    assert len(parsed) == 3
    assert (parsed[0].start_ms, parsed[0].end_ms) == (0, 4000)
    assert (parsed[1].start_ms, parsed[1].end_ms) == (4000, 8500)
    assert parsed[2].start_ms == 9000 and parsed[2].end_ms > 9000

    with pytest.raises(VideoEditValidationError):
        parse_timestamped_script("[00:10 - 00:05] Backwards range")

    db_file = tmp_path / "audio_script_test.db"
    artifact_dir = tmp_path / "artifacts_audio"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        artifact_dir=artifact_dir,
        use_stub_clients=True,
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            res = await client.post(
                "/video-edits/audio-from-script",
                json={
                    "title": "demo_voiceover",
                    "script_text": "[00:00 - 00:03] Welcome.\n[00:03 - 00:07] Click Save.",
                    "options": {"tts_model": "gpt-4o-mini-tts", "tts_voice": "marin", "use_stub": True},
                },
            )
            assert res.status_code == 201, res.text
            created = res.json()
            job_id = created["id"]
            assert job_id.startswith("aud-")
            assert created["media"]["vcodec"] == "audio_only"

            done = created
            for _ in range(60):
                poll = await client.get(f"/video-edits/{job_id}")
                assert poll.status_code == 200
                done = poll.json()
                if done["status"] in {"completed", "failed"}:
                    break
                await asyncio.sleep(0.05)

            assert done["status"] == "completed", done
            kinds = {a["kind"]: a for a in done["artifacts"]}
            assert "audio_mp3" in kinds
            assert "extracted_audio" in kinds  # .wav output
            assert "subtitles_srt" in kinds
            assert "transcript_json" in kinds

            mp3_resp = await client.get(kinds["audio_mp3"]["url"])
            assert mp3_resp.status_code == 200 and len(mp3_resp.content) > 500
            srt_resp = await client.get(kinds["subtitles_srt"]["url"])
            assert "00:00:00,000 -->" in srt_resp.text
            assert "Click Save." in srt_resp.text


@pytest.mark.asyncio
async def test_upload_video_with_timestamped_script_skips_stt_and_renders(tmp_path: Path) -> None:
    src_video = _build_sample_mp4(tmp_path / "silent_or_direct.mp4")
    db_file = tmp_path / "vedit_script_test.db"
    artifact_dir = tmp_path / "artifacts_vedit_script"
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        artifact_dir=artifact_dir,
        use_stub_clients=True,
    )
    app = create_app(settings)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            up = await client.post(
                "/video-edits",
                files={"video": ("silent_or_direct.mp4", src_video.read_bytes(), "video/mp4")},
                data={
                    "auto_polish": "false",
                    "script_text": "[00:00 - 00:01] First custom segment.\n[00:01 - 00:02] Second custom segment.",
                    "options": json.dumps({"use_stub": True, "audio_mode": "replace"}),
                },
            )
            assert up.status_code == 201, up.text
            created = up.json()
            assert created["status"] == "ready"
            assert "skipped transcription" in (created["current_operation"] or "")
            assert [s["edited_text"] for s in created["segments"]] == [
                "First custom segment.",
                "Second custom segment.",
            ]

            rend = await client.post(f"/video-edits/{created['id']}/render")
            assert rend.status_code == 200
            done = rend.json()
            for _ in range(140):
                r = await client.get(f"/video-edits/{created['id']}")
                done = r.json()
                if done["status"] in {"completed", "failed"}:
                    break
                await asyncio.sleep(0.05)
            assert done["status"] == "completed", done
            assert any(a["kind"] == "edited_video" for a in done["artifacts"])




