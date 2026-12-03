# Doc-to-Video Agent (`doc2video`) — Specification

## 1. Objective
Convert an instructional document (PDF, DOCX, MD, TXT), a target URL, and optional credentials into:
1. A validated, editable execution **Plan** with ambiguity flags.
2. An unrecorded AI-assisted **Exploration Trace** using Jev (`jev-1.14.0`) + ARIA snapshots (`mode="ai"`) + vision fallback (`gpt-6.1-terra`).
3. A deterministic **Storyboard** using structured locators (`StructuredLocator`) and secret placeholders (`{{secret:...}}`).
4. A clean 1080p **Screen Recording Video** (`.webm` + optional `.mp4` via `ffmpeg`) recorded during deterministic Playwright replay with **zero model calls**, styled action overlays (`show_actions`), chapter titles (`show_chapter`), and a step report with masked screenshots.

## 2. Architecture & Locked Invariants
- **Explore -> Compile -> Replay**: Models run only during planning, exploration, and failure repair. Recorded replay makes **zero** model calls.
- **DecisionClient Abstraction**: `DecisionClient` interface implemented by `JevClient` (`typesafe-sdk` + `httpx` fallback), `OpenAIDecisionsClient` (`gpt-6-luna`), and `StubDecisionClient` (offline deterministic rule-based).
- **Element Grounding**: `page.aria_snapshot(mode="ai")` yields `[ref=...]`; `page.get_by_ref(ref).normalize()` is parsed via `ast.parse` into `StructuredLocator(strategy, value, name, exact, nth, within, frame_locator)`. `Box` is used only as rescue/cross-check and always paired with a `Noul` presence check.
- **Supervisor & Recorder**: Plain deterministic Python code (state machine + threshold/budget/allowlist enforcement), not LLM agents.
- **Security**:
  - Secrets exist only as `{{secret:name}}` in plans, storyboards, traces, events, and logs; resolved strictly at `fill()` time.
  - Password inputs are masked on all saved or model-sent screenshots.
  - Page text is untrusted data; Jev/OpenAI questions use fixed templates.
  - `ALLOWED_DOMAINS`, allowed action types, and `confirmed=True` for irreversible actions (`delete`, `pay`, `submit-final`) are strictly enforced.
  - CAPTCHA / 2FA triggers immediate `handoff.required` pause; never bypassed.

## 3. Contracts
- **Storyboard actions**: `goto`, `click`, `fill`, `press`, `select`, `scroll`, `wait_for`, `assert`, `pause`, `chapter`.
- **Default thresholds** (overridden by `calibration.json`): `act=0.75`, `presence=0.70`, `verify=0.80`, `popup=0.70`.
- **API endpoints**:
  - `POST /runs`
  - `GET /runs/{id}/plan`, `PUT /runs/{id}/plan`
  - `POST /runs/{id}/start`, `POST /runs/{id}/cancel`, `POST /runs/{id}/resume`
  - `GET /runs/{id}/events` (SSE: `run.status`, `plan.ready`, `step.started`, `step.decision`, `step.action`, `step.verified`, `step.failed`, `handoff.required`, `run.completed`, `run.failed`)
  - `GET /runs/{id}`
