"""Playwright browser service: viewport, storage_state login, popup handlers, masked screenshots, and aria/locator parsing."""

from __future__ import annotations

import ast
import contextlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from playwright._impl._api_structures import StorageState
from playwright.async_api import (
    Browser,
    BrowserContext,
    FrameLocator,
    Locator,
    Page,
    Playwright,
    async_playwright,
)

from app.core.logging import get_logger
from app.models.storyboard import LocatorStrategy, StructuredLocator
from app.services.secrets import SecretVault

logger = get_logger("browser")

_ARIA_LINE_RE = re.compile(
    r'^(?P<indent>\s*)-\s+(?P<role>[a-zA-Z0-9_/-]+)(?:\s+"(?P<name>(?:[^"\\]|\\.)*)")?(?P<rest>.*)$'
)
_ATTR_RE = re.compile(r"\[([^\]]+)\]")
_CAPTCHA_OR_2FA_TERMS = (
    "verify you are human",
    "captcha",
    "recaptcha",
    "hcaptcha",
    "turnstile",
    "two-factor authentication",
    "2fa verification",
    "enter verification code",
    "one-time passcode",
    "authenticator app",
)


@dataclass(frozen=True)
class AriaBox:
    """Pixel bounding box reported by `aria_snapshot(mode='ai', boxes=True)`."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class AriaNode:
    """Parsed element or metadata node from Playwright `aria_snapshot(mode='ai')`."""

    role: str
    name: str
    ref: str | None
    depth: int
    attributes: tuple[str, ...] = field(default_factory=tuple)
    box: AriaBox | None = None
    metadata_value: str | None = None
    raw_line: str = ""

    @property
    def is_interactive(self) -> bool:
        """Return True for roles typically targeted by user actions."""
        return self.role in {
            "button",
            "link",
            "textbox",
            "searchbox",
            "combobox",
            "listbox",
            "option",
            "checkbox",
            "radio",
            "switch",
            "menuitem",
            "tab",
            "spinbutton",
            "slider",
        }


def parse_aria_snapshot(snapshot_text: str) -> list[AriaNode]:
    """Parse Playwright `page.aria_snapshot(mode='ai')` YAML output into structured AriaNode items."""
    nodes: list[AriaNode] = []
    for raw_line in snapshot_text.splitlines():
        if not raw_line.strip():
            continue
        stripped = raw_line.lstrip(" ")
        indent = len(raw_line) - len(stripped)
        depth = indent // 2

        # Metadata/text lines such as `- /url: "#home"`, `- /placeholder: ...`, or `- text: Email`
        if stripped.startswith("- /") or stripped.startswith("- text:"):
            key_part, _, val_part = stripped[2:].partition(":")
            nodes.append(
                AriaNode(
                    role=key_part.strip(),
                    name=val_part.strip().strip('"'),
                    ref=None,
                    depth=depth,
                    metadata_value=val_part.strip().strip('"'),
                    raw_line=raw_line,
                )
            )
            continue

        match = _ARIA_LINE_RE.match(raw_line)
        if not match:
            continue

        role = match.group("role")
        name = (match.group("name") or "").replace('\\"', '"')
        rest = match.group("rest") or ""

        ref: str | None = None
        box: AriaBox | None = None
        attrs: list[str] = []

        for bracket in _ATTR_RE.findall(rest):
            if bracket.startswith("ref="):
                ref = bracket[4:].strip()
            elif bracket.startswith("box="):
                parts = bracket[4:].split(",")
                if len(parts) == 4:
                    with contextlib.suppress(ValueError):
                        box = AriaBox(
                            x=int(float(parts[0])),
                            y=int(float(parts[1])),
                            width=int(float(parts[2])),
                            height=int(float(parts[3])),
                        )
            else:
                attrs.append(bracket)

        nodes.append(
            AriaNode(
                role=role,
                name=name,
                ref=ref,
                depth=depth,
                attributes=tuple(attrs),
                box=box,
                raw_line=raw_line,
            )
        )
    return nodes


def build_ref_criteria(nodes: Sequence[AriaNode], *, max_choices: int = 250) -> dict[str, str | None]:
    """Build a Choice criteria mapping from `ref -> concise description` capped under 255 items."""
    interactive: list[AriaNode] = []
    others: list[AriaNode] = []
    for node in nodes:
        if not node.ref:
            continue
        if node.is_interactive:
            interactive.append(node)
        else:
            others.append(node)

    ordered = (interactive + others)[:max_choices]
    criteria: dict[str, str | None] = {}
    for node in ordered:
        assert node.ref is not None
        label = f'{node.role} "{node.name}"' if node.name else node.role
        if node.attributes:
            label = f"{label} [{' '.join(node.attributes)}]"
        criteria[node.ref] = label
    return criteria


def parse_normalized_locator(locator_code: str) -> StructuredLocator:
    """Safely parse `str(await page.get_by_ref(ref).normalize())` via Python AST (never eval)."""
    tree = ast.parse(locator_code.strip(), mode="eval")
    return _ast_node_to_locator(tree.body)


def _ast_node_to_locator(node: ast.AST) -> StructuredLocator:
    if isinstance(node, ast.Attribute):
        inner = _ast_node_to_locator(node.value)
        if node.attr == "first":
            return inner.model_copy(update={"nth": 0})
        if node.attr == "last":
            return inner.model_copy(update={"nth": -1})
        if node.attr == "content_frame":
            return inner
        raise ValueError(f"Unsupported locator attribute: {node.attr!r}")

    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return _build_single_locator(func.id, node.args, node.keywords, parent=None)
        if isinstance(func, ast.Attribute):
            method = func.attr
            # Handle `.nth(i)` chained on a locator
            if method == "nth":
                base = _ast_node_to_locator(func.value)
                idx = _eval_literal(node.args[0])
                if not isinstance(idx, int):
                    raise ValueError(f".nth() expects int, got {idx!r}")
                return base.model_copy(update={"nth": idx})

            parent_is_frame = isinstance(func.value, ast.Attribute) and func.value.attr == "content_frame"
            parent = _ast_node_to_locator(func.value)
            loc = _build_single_locator(method, node.args, node.keywords, parent=None)
            if parent_is_frame:
                return loc.model_copy(update={"frame_locator": parent})
            return loc.model_copy(update={"within": parent})

    raise ValueError(f"Unsupported AST expression in normalized locator: {ast.dump(node)}")


def _build_single_locator(
    method: str,
    args: Sequence[ast.expr],
    keywords: Sequence[ast.keyword],
    *,
    parent: StructuredLocator | None,
) -> StructuredLocator:
    valid_strategies: set[str] = {
        "get_by_role",
        "get_by_label",
        "get_by_placeholder",
        "get_by_text",
        "get_by_test_id",
        "get_by_alt_text",
        "get_by_title",
        "locator",
    }
    if method not in valid_strategies:
        raise ValueError(f"Unsupported Playwright locator method: {method!r}")

    pos_vals = [_eval_literal(a) for a in args]
    kw_vals: dict[str, Any] = {
        k.arg: _eval_literal(k.value) for k in keywords if k.arg is not None
    }
    if not pos_vals:
        raise ValueError(f"Locator call {method!r} missing primary value argument.")

    value = str(pos_vals[0])
    name = str(kw_vals["name"]) if "name" in kw_vals and kw_vals["name"] is not None else None
    exact = bool(kw_vals["exact"]) if "exact" in kw_vals and kw_vals["exact"] is not None else None

    return StructuredLocator(
        strategy=cast(LocatorStrategy, method),
        value=value,
        name=name,
        exact=exact,
        within=parent,
    )


def _eval_literal(node: ast.AST) -> Any:
    return ast.literal_eval(node)


def resolve_locator(page: Page, loc: StructuredLocator) -> Locator:
    """Reconstruct a Playwright Locator from `StructuredLocator` using explicit typed API calls."""
    root: Page | Locator | FrameLocator
    if loc.frame_locator is not None:
        outer = resolve_locator(page, loc.frame_locator)
        root = outer.content_frame
    elif loc.within is not None:
        root = resolve_locator(page, loc.within)
    else:
        root = page

    if loc.strategy == "get_by_role":
        pw_loc = root.get_by_role(cast(Any, loc.value), name=loc.name, exact=loc.exact)
    elif loc.strategy == "get_by_label":
        pw_loc = root.get_by_label(loc.value, exact=loc.exact)
    elif loc.strategy == "get_by_placeholder":
        pw_loc = root.get_by_placeholder(loc.value, exact=loc.exact)
    elif loc.strategy == "get_by_text":
        pw_loc = root.get_by_text(loc.value, exact=loc.exact)
    elif loc.strategy == "get_by_test_id":
        pw_loc = root.get_by_test_id(loc.value)
    elif loc.strategy == "get_by_alt_text":
        pw_loc = root.get_by_alt_text(loc.value, exact=loc.exact)
    elif loc.strategy == "get_by_title":
        pw_loc = root.get_by_title(loc.value, exact=loc.exact)
    else:
        pw_loc = root.locator(loc.value)

    if loc.nth is not None:
        if loc.nth == 0:
            pw_loc = pw_loc.first
        elif loc.nth == -1:
            pw_loc = pw_loc.last
        else:
            pw_loc = pw_loc.nth(loc.nth)

    return pw_loc


async def normalize_ref_to_locator(page: Page, ref: str) -> StructuredLocator:
    """Convert an AI aria_snapshot `ref` into a serializable `StructuredLocator`."""
    normalized = await page.get_by_ref(ref).normalize()
    code = str(normalized)
    return parse_normalized_locator(code)


class BrowserService:
    """Manages Playwright Chromium lifecycle, off-camera login, popups, and masked capture."""

    def __init__(
        self,
        *,
        viewport_width: int = 1920,
        viewport_height: int = 1080,
        headless: bool = True,
    ) -> None:
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.headless = headless
        self._pw: Playwright | None = None
        self._browser: Browser | None = None

    async def start(self) -> None:
        """Start Playwright and launch Chromium if not already active."""
        if self._browser is not None:
            return
        self._pw = await async_playwright().start()
        self._browser = await self._pw.chromium.launch(headless=self.headless)

    async def close(self) -> None:
        """Close Chromium and stop Playwright."""
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw is not None:
            await self._pw.stop()
            self._pw = None

    async def __aenter__(self) -> BrowserService:
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def new_context(
        self,
        *,
        storage_state: StorageState | str | Path | None = None,
    ) -> BrowserContext:
        """Create an isolated BrowserContext with fixed viewport (never setting `record_video_dir`)."""
        if self._browser is None:
            await self.start()
        assert self._browser is not None
        return await self._browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height},
            storage_state=storage_state,
        )

    async def register_popup_handlers(self, page: Page) -> None:
        """Register `add_locator_handler` rules to automatically dismiss common cookie/modal banners."""
        cookie_banner = page.locator(
            "[data-testid='cookie-banner'], [role='dialog'][aria-label*='Cookie' i], .cookie-banner"
        )

        async def _dismiss_cookie(overlay: Locator) -> None:
            for btn_name in ("Accept All", "Accept Cookies", "Accept", "Got it", "Dismiss", "Close"):
                btn = overlay.get_by_role("button", name=btn_name)
                if await btn.count() > 0:
                    await btn.first.click()
                    return

        await page.add_locator_handler(cookie_banner, _dismiss_cookie)

    async def capture_masked_screenshot(
        self,
        page: Page,
        *,
        path: Path | None = None,
        image_type: Literal["png", "jpeg"] = "png",
    ) -> bytes:
        """Capture screenshot with password and sensitive fields visually masked."""
        password_mask = page.locator(
            "input[type='password'], input[data-secret='true'], [data-sensitive='true']"
        )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        return await page.screenshot(
            path=path,
            type=image_type,
            mask=[password_mask],
            mask_color="#111827",
        )

    async def get_aria_snapshot(self, page: Page, *, boxes: bool = False) -> tuple[str, list[AriaNode]]:
        """Capture `page.aria_snapshot(mode='ai')` and parse into `AriaNode` objects."""
        raw = await page.aria_snapshot(mode="ai", boxes=boxes)
        return raw, parse_aria_snapshot(raw)

    async def login_off_camera(
        self,
        *,
        login_url: str,
        vault: SecretVault,
        username_key: str = "username",
        password_key: str = "password",
        success_url_contains: str | None = None,
    ) -> StorageState:
        """Perform login in an unrecorded context and return `storage_state` for later replay."""
        context = await self.new_context()
        try:
            page = await context.new_page()
            await page.goto(login_url, wait_until="domcontentloaded")
            await self.register_popup_handlers(page)

            if vault.has(username_key):
                user_val = vault.resolve_key(username_key)
                user_field = _find_first_visible(
                    page,
                    [
                        page.get_by_label("Username"),
                        page.get_by_label("Email"),
                        page.locator("input[type='email'], input[name*='user' i], input[name*='email' i]"),
                    ],
                )
                target_user = await user_field
                if target_user is not None:
                    await target_user.fill(user_val)

            if vault.has(password_key):
                pw_val = vault.resolve_key(password_key)
                pw_field = await _find_first_visible(
                    page,
                    [
                        page.get_by_label("Password"),
                        page.locator("input[type='password']"),
                    ],
                )
                if pw_field is not None:
                    await pw_field.fill(pw_val)

            submit_btn = await _find_first_visible(
                page,
                [
                    page.get_by_role("button", name=re.compile(r"sign\s*in|log\s*in|submit|continue", re.I)),
                    page.locator("button[type='submit'], input[type='submit']"),
                ],
            )
            if submit_btn is not None:
                await submit_btn.click()

            if success_url_contains:
                await page.wait_for_url(f"**{success_url_contains}**", timeout=10_000)
            else:
                await page.wait_for_load_state("networkidle")

            return await context.storage_state()
        finally:
            await context.close()

    async def detect_auth_gate(self, page: Page, snapshot_text: str = "") -> str | None:
        """Detect CAPTCHA or 2FA gates without attempting any bypass."""
        try:
            body_text = await page.locator("body").inner_text(timeout=2_000)
        except Exception:
            body_text = ""
        combined = f"{snapshot_text}\n{body_text}".lower()
        if any(term in combined for term in ("captcha", "recaptcha", "hcaptcha", "turnstile", "verify you are human")):
            return "captcha"
        if any(term in combined for term in ("two-factor", "2fa", "verification code", "one-time passcode", "authenticator")):
            return "2fa"
        return None


async def _find_first_visible(page: Page, candidates: Sequence[Locator]) -> Locator | None:
    del page
    for loc in candidates:
        try:
            if await loc.count() > 0 and await loc.first.is_visible():
                return loc.first
        except Exception:
            continue
    return None


def storage_state_from_dict(raw: Mapping[str, Any]) -> StorageState:
    """Typed helper converting a JSON dict back into Playwright StorageState."""
    return cast(StorageState, dict(raw))
