# Doc-to-Video Agent: Technical Decisions & Rule 0 Findings

*Verified against installed packages and live Playwright 1.65.3 execution on 2026-12-03.*

## 1. Verified SDK Versions (Pinned)
- `playwright==1.65.3` (`chromium` v1255)
- `typesafe-sdk==0.7.6` (with `[pil]`)
- `openai==3.63.0`
- `fastapi==0.165.0`
- `pydantic==2.14.4`, `pydantic-settings==2.16.3`
- `sqlalchemy==2.1.9`, `alembic==1.20.1`, `aiosqlite==0.22.1`, `asyncpg==0.32.0`, `psycopg[binary]==3.3.9`
- `httpx==0.29.0`, `pypdf==7.2.0`, `python-docx==1.2.0`
- `pytest==9.2.0`, `pytest-asyncio==1.5.0`, `ruff==0.17.6`, `mypy==2.4.1`

## 2. Differences & Clarifications vs Prompt

### 2.1 TypeSafe Jev (`typesafe-sdk==0.7.6`)
- **Finding:** `typesafe-sdk==0.7.6` natively supports `AsyncTypeSafeClient`, `Image`, `Box`, `Choice`, `Noul`, `Score`, multipart asset uploads (`assets` + `with_assets`), and `extra_headers`.
- **Header:** Confirmed exact header spelling in `docs.typesafe.ai` is `TypeSafe-Danger-Zone-Images: true` (for requests containing images or `Box` questions).
- **Answer schemas:**
  - `ChoiceAnswer`: `.choice: str`, `.confidence: float`, `.probabilities: dict[str, float]`
  - `NoulAnswer`: `.noul: float` (0.0 to 1.0 probability; **no `.confidence` field** — values near 1 favor yes, near 0 favor no, near 0.5 indicate uncertainty)
  - `BoxAnswer`: `.box: BoxCoordinates(top, bottom, left, right)` in `[0, 1]`, `.confidence: float | None`
- **Decision:** Use `AsyncTypeSafeClient` as the primary transport in `JevClient`, and retain an explicit `httpx` multipart fallback (`_decide_via_httpx`) targeting `POST /v1/systemone` so both paths stay tested and resilient. Enforce PNG/JPEG-only validation and minimum `256x256` dimensions before sending screenshots to Jev.

### 2.2 OpenAI SDK (`openai==3.63.0`)
- **Responses API (`client.responses.parse`):** Verified signature uses `model`, `input`, `instructions`, and `text_format=<PydanticModel>`, returning `ParsedResponse` with `.output_parsed`.
- **Decisions API (`client.decisions.create`):** Verified in `openai==3.63.0` (`POST /v1/decisions`):
  - Only `model="gpt-6-luna"` is supported.
  - `input` accepts `str` or ordered message list (`DecisionInputUserMessage` with `input_text`, `input_image` via base64 data URL, or `input_json`).
  - `questions` is an ordered list (`1..400`) of `predicate`, `choice` (`choices: [{value, description?}]`), or `score` (`levels: [{label, description?}]`). **There is NO `Box` primitive in OpenAI's Decisions API.**
  - Returns `Decision.answers` in question order (note: individual answers may return `type: "refusal"`).
- **Decision:** `OpenAIDecisionsClient` maps `ChoiceQuestion -> choice` and `NoulQuestion -> predicate` (`probability` mapped to `noul`). For `BoxQuestion`, OpenAI Decisions returns an unsupported capability flag (never fabricating coordinates); visual fallback uses `gpt-6.1-terra` via Responses API if needed.
- **Planner models:** Config defaults to `PLANNER_MODEL=gpt-6.2-sol`, `COMPLEX_PLANNER_MODEL=gpt-6.2-astra`, `FALLBACK_MODEL=gpt-6.1-terra`, `DECISIONS_MODEL=gpt-6-luna`.

### 2.3 Playwright Python `1.65.3`
- **Screencast API:**
  - `await page.screencast.start(path=..., size={"width": 1920, "height": 1080}, fps=..., quality=...)` starts recording and returns a `Disposable` (`AsyncContextManager`).
  - `await page.screencast.show_actions(cursor="pointer", position="top-right", duration=..., style={"point": ..., "highlight": ..., "title": ...})` enables action highlights. (`font_size` is deprecated in favor of `style["title"]`).
  - `await page.screencast.show_chapter(title, description=..., duration=...)` renders centered chapter cards.
  - `await page.screencast.stop()` stops recording and saves the WebM artifact to `path`. Always executed in `try ... finally`.
  - Never combined with `record_video_dir` on `browser.new_context(...)`.
- **`page.aria_snapshot(mode="ai")` observed format:**
  - YAML-like indented tree starting with `- <role> ["<name>"] [attr...] [ref=<id>] [box=x,y,w,h]:`
  - Metadata child lines start with `- /<key>: <value>` (e.g. `- /url: "#home"`, `- /placeholder: you@example.com`).
  - Plain text nodes appear as `- text: <content>`.
  - `<iframe>` children receive frame-prefixed refs (e.g. `[ref=f1e2]`).
  - With `boxes=True`, `[box=x,y,w,h]` is appended to elements (`<option>` can report `[box=0,0,0,0]`).
- **`page.get_by_ref(ref).normalize()` observed format:**
  - `await page.get_by_ref(ref).normalize()` returns a `Locator` whose `str()` is Python Playwright locator syntax, e.g.:
    - `get_by_role("button", name="Accept All")`
    - `get_by_role("button", name="Click", exact=True)`
    - `get_by_role("button", name="Click Me").first` / `.nth(1)`
    - `get_by_role("form", name="Profile Form").get_by_role("button", name="Save Changes")`
    - `get_by_test_id("del-btn")`
    - `get_by_label("Role")`
    - `locator("#custom-card")`
    - `locator("iframe[title=\"Auth Frame\"]").content_frame.get_by_role("button", name="Inside Frame")`
- **Decision:** Parse `str(normalized)` exclusively with Python `ast.parse` into a typed `StructuredLocator(strategy, value, name, exact, nth, within, frame_locator)` model — **never `eval()`**. Reconstruct Playwright `Locator` objects via explicit method dispatch at replay time.
- **Screenshot masking:** `await page.screenshot(type="png", mask=[page.locator("input[type='password']")], mask_color="#111827")` natively masks sensitive inputs.

### 2.4 FastAPI `0.165.0` SSE
- FastAPI natively provides `from fastapi.sse import EventSourceResponse, ServerSentEvent` (added in 0.135.0) with automatic `Cache-Control: no-cache`, `X-Accel-Buffering: no`, and 15s keep-alive pings.

### 2.5 Repo & Docker Image
- Docker base image pinned to `mcr.microsoft.com/playwright/python:v1.65.3-noble` matching `playwright==1.65.3`, with `ffmpeg` installed.
- Note on local Windows environment: `make` and `docker` CLI binaries are not preinstalled on PATH in this Windows workspace; `Makefile` and `docker/*` are provided as specified, and local tests/demo run directly via `backend/.venv/Scripts/python.exe` (or `make` in Linux/CI/WSL).
