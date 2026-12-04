# Doc-to-Video Agent (`doc2video`)

Turns an instructional document (PDF, DOCX, Markdown, or TXT), target URL, and credentials into a deterministic 1080p walkthrough video (`page.screencast`) plus a step log with masked screenshots.

## Architecture: Explore -> Compile -> Replay

1. **Ingest & Plan (`backend/app/services/doc_parser.py`, `backend/app/agents/planner.py`)**:
   Parses PDF/DOCX/MD/TXT documents into validated `Plan` steps with ambiguity flags and `{{secret:...}}` placeholders (raw secrets never reach prompts or logs).
2. **Explore (Unrecorded) (`backend/app/agents/explorer.py`, `backend/app/agents/fallback.py`)**:
   Observes `page.aria_snapshot(mode="ai")`, batches `Choice` / `Noul` questions via `DecisionClient` (`JevClient` `jev-1.14.0`, `OpenAIDecisionsClient` `gpt-6-luna`, or offline `StubDecisionClient`), normalizes selected refs via `page.get_by_ref(ref).normalize()` + AST parsing into `StructuredLocator`, and falls back to `gpt-6.1-terra` with masked screenshots when confidence is low.
3. **Compile (`backend/app/services/compiler.py`)**:
   Compiles the verified `ExplorationTrace` into a JSON-serializable `Storyboard` (`goto`, `click`, `fill`, `press`, `select`, `scroll`, `wait_for`, `assert`, `pause`, `chapter`).
4. **Replay & Record (`backend/app/services/recorder.py`)**:
   Replays the compiled `Storyboard` in a fresh context with **zero model calls**, off-camera `storage_state` login, 1080p `page.screencast`, styled `show_actions`, `show_chapter`, `finally` finalization, and optional `ffmpeg` MP4 transcoding.
5. **Supervisor & Repair (`backend/app/agents/supervisor.py`, `backend/app/agents/repair.py`)**:
   Code-driven state machine enforcing `ALLOWED_DOMAINS`, action policies, irreversible-step confirmations, budgets, CAPTCHA/2FA human handoffs, and automatic step repair + clean video retakes.

## Quick Setup

### Backend
```bash
cd backend
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.lock
pip install --no-deps -e .
playwright install chromium
```

### Frontend
```bash
cd frontend
npm install
```

### Environment
Copy `.env.example` to `.env` and fill in `TYPESAFE_API_KEY` and `OPENAI_API_KEY` for live runs (leave unset to run offline with stub clients). Set `GEMINI_API_KEY` when using optional **Manual Voice Narration** (`gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts`).

## Voice Narration (Gemini 3.8 TTS + Audio Sync)

- Standalone module: [`gemini_audio_pipeline/`](gemini_audio_pipeline/) (`GeminiTTSEngine`, `AudioTimelineTracker`, `export_timeline_audio`, `mux_audio_with_video`).
- Manual narration in the Doc2Video UI/API (`options.narrate = true` + optional per-step `narration_text`) pre-synthesizes all clips **before** `page.screencast.start(...)`, holds step transitions until voice clips complete, muxes the synced track directly into MP4, and exports separate downloadable MP3 + `_timestamps.json` + `.srt` subtitle files.

## Running

### Offline Demo (`make demo`)
Runs the full Explore -> Compile -> Replay pipeline offline against the built-in local fixture site and writes a 1080p `.webm`/`.mp4` video and JSON step report to `artifacts/demo/`:
```bash
make demo
# Windows PowerShell equivalent:
cd backend; .\.venv\Scripts\python.exe -m app.cli.demo --out ..\artifacts\demo
```

### Local Web App (API + UI)
```bash
# Terminal 1 (Backend)
cd backend && alembic upgrade head && uvicorn app.main:app --reload --port 8000
# Terminal 2 (Frontend)
cd frontend && npm run dev
```

### Docker Compose (`make up`)
```bash
make up
```

### Tests & Lint
```bash
make test
make lint
```

## Calibration (`make calibrate`)

Confidence thresholds ship as placeholder defaults (`act=0.75`, `presence=0.70`, `verify=0.80`, `popup=0.70`).
With `TYPESAFE_API_KEY` and/or `OPENAI_API_KEY` configured in `.env`, run:
```bash
make calibrate
# Windows PowerShell:
cd backend; .\.venv\Scripts\python.exe -m app.cli.calibrate --output ..\calibration.json
```
This benchmarks Jev and OpenAI Decisions over `evals/labeled_steps.json`, runs a 1080p screencast check at 30 and 60 fps, and writes `calibration.json` which overrides placeholder thresholds at startup.

## Security Guarantees

- Credentials remain in memory inside `SecretVault`, represented everywhere else strictly as `{{secret:key}}` placeholders and resolved only at `fill()` time.
- Password and `[data-sensitive='true']` elements are masked on all saved or model-sent screenshots.
- `SecretRedactingFilter` strips registered secrets, API keys, and Bearer tokens from structured logs, SSE events, and exception tracebacks.
- `ALLOWED_DOMAINS`, allowed action types, and `confirmed=True` on irreversible actions (`delete`, `pay`, `submit-final`) are enforced in code.
- CAPTCHA / 2FA pages pause the run for human handoff and are never bypassed.

## Known Limitations

- Placeholder thresholds (`0.75 / 0.70 / 0.80 / 0.70`) require calibration with real API keys and real target sites before production rollout.
- `Box` spatial rescue accuracy with `jev-1.14.0` has not been live-benchmarked without user API keys; `Box` is always paired with a `Noul` presence check.
- OpenAI's Decisions API (`gpt-6-luna`) supports `predicate`, `choice`, and `score` only (no `Box` primitive), so `OpenAIDecisionsClient` returns a `RefusalResult` for `BoxQuestion`.
