"""Playwright browser service: viewport, storage_state login, popup handlers, masked screenshots, and aria/locator parsing."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import random
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlparse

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
from app.services.telemetry import wait_for_ui_ready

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


_NON_EDITABLE_CONTAINER_ROLES = frozenset({
    "dialog",
    "alertdialog",
    "form",
    "region",
    "group",
    "generic",
    "main",
    "navigation",
    "banner",
    "contentinfo",
    "complementary",
    "document",
    "application",
    "heading",
    "paragraph",
    "text",
    "table",
    "rowgroup",
    "row",
    "cell",
    "columnheader",
    "rowheader",
    "list",
    "listitem",
    "article",
    "section",
    "separator",
    "img",
})
_FILL_ROLES = frozenset({"textbox", "searchbox", "spinbutton", "combobox"})
_SELECT_ROLES = frozenset({"combobox", "listbox", "textbox", "searchbox"})
_CLICK_ROLES = frozenset({"button", "link", "menuitem", "tab", "option", "checkbox", "radio", "switch", "combobox"})


def _nearby_context_label(nodes: Sequence[AriaNode], idx: int) -> str | None:
    target = nodes[idx]
    hints: list[str] = []
    for back in range(idx - 1, max(-1, idx - 5), -1):
        prev = nodes[back]
        if prev.role in _NON_EDITABLE_CONTAINER_ROLES and prev.role not in {"text", "generic", "paragraph"} and prev.depth <= target.depth:
            break
        if prev.ref and prev.is_interactive:
            break
        text_val = (prev.metadata_value or prev.name or "").strip()
        if text_val and len(text_val) <= 64 and prev.role not in {"dialog", "alertdialog", "main", "navigation"}:
            if prev.role == "/placeholder":
                hints.append(f'placeholder="{text_val}"')
            elif text_val not in hints:
                hints.append(text_val)
    if not hints:
        for fwd in range(idx + 1, min(len(nodes), idx + 3)):
            nxt = nodes[fwd]
            if nxt.depth <= target.depth:
                break
            if nxt.role == "/placeholder" and nxt.metadata_value:
                hints.append(f'placeholder="{nxt.metadata_value.strip()}"')
    return ", ".join(dict.fromkeys(hints[:2])) if hints else None


def build_ref_criteria(
    nodes: Sequence[AriaNode],
    *,
    max_choices: int = 250,
    action_hint: str | None = None,
) -> dict[str, str | None]:
    """Build a Choice criteria mapping from `ref -> concise description` filtered by action role."""
    dialog_indices: set[int] = set()
    dialog_depth: int | None = None
    for idx, node in enumerate(nodes):
        if dialog_depth is not None and node.depth <= dialog_depth:
            dialog_depth = None
        if node.role in {"dialog", "alertdialog"}:
            dialog_depth = node.depth
        elif dialog_depth is not None:
            dialog_indices.add(idx)

    interactive: list[tuple[int, AriaNode]] = []
    others: list[tuple[int, AriaNode]] = []
    for idx, node in enumerate(nodes):
        if not node.ref:
            continue
        if node.is_interactive:
            interactive.append((idx, node))
        else:
            others.append((idx, node))

    if action_hint == "fill":
        preferred = [(i, n) for i, n in interactive if n.role in _FILL_ROLES]
        ordered = preferred or [(i, n) for i, n in interactive if n.role not in _NON_EDITABLE_CONTAINER_ROLES]
    elif action_hint == "select":
        preferred = [(i, n) for i, n in interactive if n.role in (_SELECT_ROLES | {"button", "option"})]
        ordered = preferred or [(i, n) for i, n in interactive if n.role not in _NON_EDITABLE_CONTAINER_ROLES]
    elif action_hint == "click":
        preferred = [(i, n) for i, n in interactive if n.role in _CLICK_ROLES]
        named_pref = [(i, n) for i, n in preferred if n.name.strip()]
        unnamed_pref = [(i, n) for i, n in preferred if not n.name.strip()]
        ordered = (named_pref + unnamed_pref or interactive) + [
            (i, n) for i, n in others if n.role not in _NON_EDITABLE_CONTAINER_ROLES
        ]
    else:
        ordered = interactive + others

    if not ordered:
        ordered = interactive + others

    if dialog_indices:
        ordered = [item for item in ordered if item[0] in dialog_indices] + [
            item for item in ordered if item[0] not in dialog_indices
        ]

    criteria: dict[str, str | None] = {}
    for idx, node in ordered[:max_choices]:
        assert node.ref is not None
        label = f'{node.role} "{node.name}"' if node.name else node.role
        if not node.name and node.role in (_FILL_ROLES | _SELECT_ROLES):
            ctx = _nearby_context_label(nodes, idx)
            if ctx:
                label = f"{label} ({ctx})"
        elif not node.name and node.role == "button":
            label = f"{label} (unnamed)"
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


async def _build_exact_locator_for_element(
    page: Page,
    ref_loc: Locator,
) -> StructuredLocator | None:
    """Construct an exact, modal-scoped StructuredLocator matching the live DOM node at `ref_loc`."""
    try:
        meta = await ref_loc.evaluate(
            """el => {
                if (!el) return null;
                const isVis = (node) => {
                    if (!node) return false;
                    const st = window.getComputedStyle(node);
                    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
                    const r = node.getBoundingClientRect();
                    return r.width > 1 && r.height > 1;
                };
                const modals = [...document.querySelectorAll('[role="dialog"], [role="alertdialog"], [aria-modal="true"]')].filter(isVis);
                const ownerModal = el.closest('[role="dialog"], [role="alertdialog"], [aria-modal="true"]');
                const modalIdx = ownerModal ? modals.indexOf(ownerModal) : -1;
                const tag = (el.tagName || 'input').toLowerCase();
                const role = (el.getAttribute('role') || '').toLowerCase();
                const inModal = modalIdx >= 0;
                const scopeRoot = inModal ? ownerModal : document;
                const selCandidates = [];
                const testId = el.getAttribute('data-testid');
                if (testId) selCandidates.push({strategy: 'get_by_test_id', value: testId, requireUnique: true});
                const ariaLabel = el.getAttribute('aria-label');
                if (ariaLabel) selCandidates.push({strategy: 'get_by_label', value: ariaLabel, requireUnique: true});
                const idAttr = el.getAttribute('id');
                if (idAttr && /^[A-Za-z_][A-Za-z0-9_-]*$/.test(idAttr)) {
                    selCandidates.push({strategy: 'locator', value: '#' + idAttr, requireUnique: true});
                }
                const ph = el.getAttribute('placeholder');
                if (ph) selCandidates.push({strategy: 'get_by_placeholder', value: ph, requireUnique: true});
                const nameAttr = el.getAttribute('name');
                if (nameAttr) {
                    selCandidates.push({strategy: 'locator', value: `${tag}[name="${nameAttr.replace(/"/g, '\\"')}"]`, requireUnique: true});
                }
                const scopedTagSel = tag === 'input'
                    ? 'input:not([type="hidden"]):not([type="checkbox"]):not([type="radio"]):not([type="submit"]):not([type="button"])'
                    : tag;
                const list = [...scopeRoot.querySelectorAll(scopedTagSel)].filter(isVis);
                const idx = list.indexOf(el);
                if (idx >= 0) {
                    selCandidates.push({
                        strategy: 'locator',
                        value: scopedTagSel,
                        nth: idx,
                        scopedDialog: inModal,
                        modalIdx: Math.max(0, modalIdx),
                    });
                }
                return selCandidates;
            }"""
        )
    except Exception:
        return None
    if not isinstance(meta, list):
        return None
    for cand in meta:
        if not isinstance(cand, dict):
            continue
        strategy = cand.get("strategy")
        value = cand.get("value")
        if not isinstance(strategy, str) or not isinstance(value, str):
            continue
        within = (
            StructuredLocator(
                strategy="locator",
                value='[role="dialog"], [role="alertdialog"], [aria-modal="true"]',
                nth=cand.get("modalIdx") if isinstance(cand.get("modalIdx"), int) else 0,
            )
            if cand.get("scopedDialog")
            else None
        )
        loc_obj = StructuredLocator(
            strategy=cast(LocatorStrategy, strategy),
            value=value,
            within=within,
            nth=cand.get("nth") if isinstance(cand.get("nth"), int) else None,
        )
        try:
            resolved = resolve_locator(page, loc_obj)
            cnt = await resolved.count()
            if cnt == 0:
                continue
            if cand.get("requireUnique") and cnt > 1:
                continue
            target = resolved.first if loc_obj.nth is None else resolved
            handle = await ref_loc.element_handle(timeout=1_000)
            if handle is not None:
                try:
                    same = bool(await target.evaluate("(el, refEl) => el === refEl", handle))
                finally:
                    await handle.dispose()
                if same:
                    return loc_obj
        except Exception:
            continue
    return None


async def normalize_ref_to_locator(page: Page, ref: str) -> StructuredLocator:
    """Convert an AI aria_snapshot `ref` into a verified, modal-safe `StructuredLocator`."""
    normalized = await page.get_by_ref(ref).normalize()
    code = str(normalized)
    parsed = parse_normalized_locator(code)
    ref_loc = page.get_by_ref(ref).first

    needs_exact = parsed.strategy == "get_by_role" and parsed.name is None and parsed.within is None
    if not needs_exact:
        with contextlib.suppress(Exception):
            resolved = resolve_locator(page, parsed).first
            handle = await ref_loc.element_handle(timeout=1_000)
            if handle is not None:
                try:
                    if bool(await resolved.evaluate("(el, refEl) => el === refEl", handle)):
                        return parsed
                finally:
                    await handle.dispose()
            needs_exact = True

    if needs_exact:
        exact_loc = await _build_exact_locator_for_element(page, ref_loc)
        if exact_loc is not None:
            return exact_loc
    return parsed


async def is_locator_outside_open_modal(page: Page, loc: StructuredLocator, step_context: str = "") -> bool:
    """Return True if a modal dialog is open, `step_context` is in-modal, yet `loc` hits outside the modal."""
    ctx_low = step_context.lower()
    if any(kw in ctx_low for kw in ("outside", "toolbar", "table search", "main content", "background")):
        return False
    try:
        pw_loc = resolve_locator(page, loc)
        if await pw_loc.count() == 0:
            return False
        handle = await pw_loc.first.element_handle(timeout=1_000)
        if handle is None:
            return False
        try:
            return bool(
                await page.evaluate(
                    """el => {
                        const isVis = (n) => {
                            if (!n) return false;
                            const st = window.getComputedStyle(n);
                            if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
                            const r = n.getBoundingClientRect();
                            return r.width > 10 && r.height > 10;
                        };
                        const modals = [...document.querySelectorAll('[role="dialog"], [role="alertdialog"], [aria-modal="true"]')].filter(isVis);
                        if (modals.length === 0) return false;
                        return !Boolean(el.closest('[role="dialog"], [role="alertdialog"], [aria-modal="true"]'));
                    }""",
                    handle,
                )
            )
        finally:
            await handle.dispose()
    except Exception:
        return False


async def extract_empty_required_modal_fields(page: Page, alert_text: str = "") -> list[str]:
    """Return labels of empty required/invalid inputs (or fields named in `alert_text`) inside an open dialog or form."""
    try:
        raw = await page.evaluate(
            """({alertText}) => {
                const isVis = (n) => {
                    if (!n) return false;
                    const st = window.getComputedStyle(n);
                    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
                    const r = n.getBoundingClientRect();
                    return r.width > 2 && r.height > 2;
                };
                const modals = [...document.querySelectorAll('[role="dialog"], [role="alertdialog"], [aria-modal="true"]')].filter(isVis);
                const root = modals.length > 0 ? modals[modals.length - 1] : document.querySelector('form');
                if (!root) return [];
                const alertLower = String(alertText || '').toLowerCase();
                const out = [];
                const sels = 'input:not([type="hidden"]):not([type="file"]):not([type="checkbox"]):not([type="radio"]), textarea, select, [role="combobox"]';
                for (const el of root.querySelectorAll(sels)) {
                    if (!isVis(el) || el.disabled) continue;
                    let lbl = el.getAttribute('aria-label') || '';
                    if (!lbl && el.labels && el.labels[0]) lbl = el.labels[0].innerText || '';
                    if (!lbl && el.parentElement) {
                        const lb = el.parentElement.querySelector('label');
                        if (lb) lbl = lb.innerText || '';
                    }
                    if (!lbl && el.previousElementSibling && !el.previousElementSibling.matches('input,select,textarea,button')) {
                        lbl = el.previousElementSibling.innerText || '';
                    }
                    if (!lbl) lbl = el.getAttribute('placeholder') || el.getAttribute('name') || '';
                    lbl = lbl.replace(/\\*+/g, '').replace(/\\s+/g, ' ').trim();
                    const lblLow = lbl.toLowerCase();
                    const lblWords = lbl.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[_-]+/g, ' ').toLowerCase().trim();
                    const mentionedInAlert = Boolean(
                        (lblLow.length >= 3 && alertLower.includes(lblLow)) ||
                        (lblWords.length >= 3 && alertLower.includes(lblWords))
                    );
                    const isReq = el.required || el.getAttribute('aria-required') === 'true' || el.getAttribute('aria-invalid') === 'true';
                    const wrapText = (el.parentElement?.innerText || '') + ' ' + (el.closest('div')?.previousElementSibling?.innerText || '');
                    const hasStar = wrapText.includes('*');
                    if (!isReq && !hasStar && !mentionedInAlert) continue;
                    const val = ('value' in el ? String(el.value || '') : (el.innerText || '')).trim();
                    if (val && el.getAttribute('aria-invalid') !== 'true' && !mentionedInAlert) continue;
                    if (lbl && !out.includes(lbl)) out.push(lbl);
                }
                return out;
            }""",
            {"alertText": alert_text},
        )
        return [str(x) for x in raw] if isinstance(raw, list) else []
    except Exception:
        return []


CURSOR_INIT_SCRIPT = """
(() => {
    function injectCursor() {
        if (!document.body || document.getElementById('__virtual_cursor')) return;
        const cur = document.createElement('div');
        cur.id = '__virtual_cursor';
        cur.style.cssText = 'position:fixed;width:20px;height:20px;background:rgba(239,68,68,0.9);border:2px solid #ffffff;border-radius:50%;pointer-events:none;z-index:2147483647;transition:left 0.24s cubic-bezier(0.2, 0.8, 0.2, 1), top 0.24s cubic-bezier(0.2, 0.8, 0.2, 1);transform:translate(-50%,-50%);box-shadow:0 0 12px rgba(239,68,68,0.8);left:80px;top:80px;display:block;';
        document.body.appendChild(cur);
        window.__moveCursor = (x, y) => {
            injectCursor();
            const el = document.getElementById('__virtual_cursor');
            if (el) {
                el.style.left = x + 'px';
                el.style.top = y + 'px';
                el.style.display = 'block';
            }
        };
        window.__ripple = (x, y) => {
            if (!document.body) return;
            const dot = document.createElement('div');
            dot.style.cssText = `position:fixed;left:${x-18}px;top:${y-18}px;width:36px;height:36px;border-radius:50%;border:3px solid #ef4444;background:rgba(239,68,68,0.3);z-index:2147483646;pointer-events:none;transition:transform 0.42s ease-out, opacity 0.42s ease-out;`;
            document.body.appendChild(dot);
            requestAnimationFrame(() => {
                dot.style.transform = 'scale(2.1)';
                dot.style.opacity = '0';
            });
            setTimeout(() => dot.remove(), 460);
        };
        window.__highlight = (x, y, w, h) => {
            if (!document.body) return;
            const box = document.createElement('div');
            box.style.cssText = `position:fixed;left:${x-2}px;top:${y-2}px;width:${w+4}px;height:${h+4}px;border:2px solid #2563eb;border-radius:4px;background:rgba(37,99,235,0.1);z-index:2147483645;pointer-events:none;transition:opacity 0.55s ease-out;`;
            document.body.appendChild(box);
            setTimeout(() => { box.style.opacity = '0'; }, 550);
            setTimeout(() => box.remove(), 1100);
        };
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', injectCursor);
    } else {
        injectCursor();
    }
})();
"""

_QUOTED_LABEL_RE = re.compile(r'["\']([^"\']+)["\']')
_STOPWORDS = {"the", "a", "an", "into", "in", "on", "to", "for", "of", "and", "button", "field", "input", "link", "dropdown", "select", "click", "fill", "enter", "type", "step"}


def _match_dropdown_option(query: str, options: Sequence[tuple[str, str]]) -> tuple[str, str] | None:
    """Match a dropdown option across exact label/value, word boundary, digit token, and substring."""
    q = query.strip().lower()
    if not q or not options:
        return None
    selectable = [
        (val, txt)
        for val, txt in options
        if val.strip() not in ("", "0", "none")
        and not _is_placeholder_option(txt)
    ] or list(options)

    for val, txt in selectable:
        if q == txt.strip().lower() or q == val.strip().lower():
            return (val, txt)
    for val, txt in selectable:
        pat = rf"\b{re.escape(q)}\b"
        if re.search(pat, txt, re.IGNORECASE) or re.search(pat, val, re.IGNORECASE):
            return (val, txt)
    q_digits = re.findall(r"\d+", q)
    if q_digits:
        for val, txt in selectable:
            t_digits = re.findall(r"\d+", txt) or re.findall(r"\d+", val)
            if q_digits == t_digits:
                return (val, txt)
    for val, txt in selectable:
        t_clean = txt.strip().lower()
        if q in t_clean or (len(t_clean) > 3 and t_clean in q):
            return (val, txt)
    if q.isdigit():
        idx = int(q)
        if 1 <= idx <= len(selectable):
            return selectable[idx - 1]
    return None


_OPEN_MENU_POPUP_SELECTOR = (
    "[data-radix-popper-content-wrapper], [cmdk-list], [role='listbox'], [role='menu'], "
    ".MuiAutocomplete-listbox, .MuiMenu-list, .select2-results__options, [data-d2v-dd-popup='true']"
)
_OPEN_MENU_ITEM_SELECTOR = (
    "[data-radix-popper-content-wrapper] [cmdk-item], "
    "[data-radix-popper-content-wrapper] [data-radix-collection-item], "
    "[cmdk-list] [cmdk-item], "
    "[role='listbox'] [role='option'], "
    "[role='option'], "
    "[role='menu'] [role='menuitem'], "
    "[role='menuitem'], "
    "[role='menuitemcheckbox'], "
    "[role='menuitemradio'], "
    "[role='listbox'] li, "
    "[role='listbox'] button, "
    "[role='listbox'] [role='checkbox'], "
    "[data-radix-popper-content-wrapper] [role='checkbox'], "
    "[data-radix-popper-content-wrapper] label, "
    "[data-radix-popper-content-wrapper] button, "
    ".MuiAutocomplete-option, "
    ".select2-results__option, "
    "[data-d2v-dd-item]"
)


def _is_placeholder_option(text: str) -> bool:
    low = re.sub(r"\s+", " ", text or "").strip().lower()
    if low in {"", "select", "choose", "pick", "none", "null", "n/a", "-", "--", "not set"}:
        return True
    return low.startswith(
        (
            "select ",
            "choose ",
            "pick ",
            "search ",
            "filter ",
            "loading",
            "fetching",
            "no results",
            "no options",
            "no data",
            "empty",
            "--",
        )
    )


def _is_random_or_preloaded_hint(query: str) -> bool:
    q = re.sub(r"\s+", " ", query or "").strip().lower()
    if not q or q in {"random", "default", "any"}:
        return True
    return any(
        phrase in q
        for phrase in (
            "use another",
            "another one",
            "pick another",
            "any option",
            "any valid",
            "preloaded",
            "already loaded",
            "already selected",
            "please continue",
        )
    )


def _option_matches_query(option_text: str, query: str) -> bool:
    q = query.strip().lower()
    t = option_text.strip().lower()
    if not q or not t:
        return False
    if q == t:
        return True
    if re.search(rf"\b{re.escape(q)}\b", t, re.IGNORECASE):
        return True
    return q in t or (len(t) > 3 and t in q)


async def read_control_value(loc: Locator) -> tuple[str, bool]:
    """Return `(current_non_placeholder_text_or_value, is_disabled_or_readonly)` for an input/select/combobox."""
    try:
        raw = await loc.first.evaluate(
            """el => {
                if (!el) return ['', false];
                const tag = (el.tagName || '').toLowerCase();
                const disabled = Boolean(
                    el.disabled ||
                    el.readOnly ||
                    el.getAttribute('aria-disabled') === 'true' ||
                    el.getAttribute('aria-readonly') === 'true' ||
                    el.hasAttribute('data-disabled')
                );
                if (tag === 'select') {
                    const opt = el.selectedOptions && el.selectedOptions[0];
                    const optVal = String(el.value || '');
                    const txt = opt ? String(opt.label || opt.textContent || optVal) : optVal;
                    if (!optVal.trim()) return ['', disabled];
                    return [txt.replace(/\\s+/g, ' ').trim(), disabled];
                }
                if (tag === 'input' || tag === 'textarea') {
                    if (el.type === 'checkbox' || el.type === 'radio') {
                        return [el.checked ? 'checked' : '', disabled];
                    }
                    return [String(el.value || '').replace(/\\s+/g, ' ').trim(), disabled];
                }
                if (el.getAttribute('aria-checked') === 'true') {
                    return [(el.innerText || el.textContent || 'checked').replace(/\\s+/g, ' ').trim(), disabled];
                }
                return [(el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim(), disabled];
            }"""
        )
    except Exception:
        return "", False
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return "", False
    val = str(raw[0] or "").strip()
    disabled = bool(raw[1])
    if _is_placeholder_option(val):
        return "", disabled
    return val, disabled


async def _has_open_dropdown_popup(page: Page) -> bool:
    try:
        return bool(
            await page.evaluate(
                """(sel) => {
                    for (const el of document.querySelectorAll(sel)) {
                        if (el.getAttribute('data-state') === 'closed') continue;
                        if (el.closest('[data-state="closed"], [aria-hidden="true"], [data-aria-hidden="true"], [inert], [data-sidebar], aside, nav')) continue;
                        const st = window.getComputedStyle(el);
                        if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
                        const r = el.getBoundingClientRect();
                        if (r.height > window.innerHeight * 0.85) continue;
                        if (r.width > 4 && r.height > 4) return true;
                    }
                    return false;
                }""",
                _OPEN_MENU_POPUP_SELECTOR,
            )
        )
    except Exception:
        return False


async def _mark_floating_popover_items(page: Page) -> None:
    """Detect non-ARIA custom React/Tailwind dropdown popovers and tag visible selectable rows cleanly."""
    with contextlib.suppress(Exception):
        await page.evaluate(
            """() => {
                for (const prev of document.querySelectorAll('[data-d2v-dd-item]')) {
                    prev.removeAttribute('data-d2v-dd-item');
                }
                for (const prevPop of document.querySelectorAll('[data-d2v-dd-popup]')) {
                    prevPop.removeAttribute('data-d2v-dd-popup');
                }
                const isVis = (el) => {
                    if (!el) return false;
                    if (el.closest('[data-state="closed"], [aria-hidden="true"], [data-aria-hidden="true"], [inert], [data-sidebar], aside, nav, header, footer')) return false;
                    const st = window.getComputedStyle(el);
                    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
                    const r = el.getBoundingClientRect();
                    return r.width > 4 && r.height > 4;
                };
                const isUnoccluded = (item) => {
                    const r = item.getBoundingClientRect();
                    const cx = Math.min(window.innerWidth - 2, Math.max(2, r.left + r.width / 2));
                    const cy = Math.min(window.innerHeight - 2, Math.max(2, r.top + r.height / 2));
                    const topEl = document.elementFromPoint(cx, cy);
                    if (!topEl) return true;
                    return topEl === item || item.contains(topEl) || topEl.contains(item);
                };
                const skipBtnRe = /^(close|cancel|save|submit|apply|clear|reset|ok|back|\\+\\s*add)$/i;
                const popovers = [];
                for (const el of document.querySelectorAll('div, ul, section')) {
                    if (!isVis(el)) continue;
                    if (el.hasAttribute('data-sidebar') || el.getAttribute('role') === 'dialog' || el.getAttribute('role') === 'alertdialog') continue;
                    const st = window.getComputedStyle(el);
                    const cls = (el.className && typeof el.className === 'string') ? el.className.toLowerCase() : '';
                    const isFloating = st.position === 'fixed' || st.position === 'absolute';
                    const looksMenu = cls.includes('dropdown') || cls.includes('popover') || cls.includes('listbox') || cls.includes('select') || cls.includes('menu');
                    if (!isFloating && !looksMenu) continue;
                    const r = el.getBoundingClientRect();
                    if (r.height > Math.min(620, window.innerHeight * 0.82)) continue;
                    if (r.height > 520 && r.width > 650) continue;
                    const candidates = el.querySelectorAll('li, button, label, [role="checkbox"], [tabindex="0"], div.cursor-pointer');
                    if (candidates.length >= 1 && candidates.length <= 120) {
                        popovers.push({el, candidates: [...candidates]});
                    }
                }
                let seq = 0;
                for (const {el, candidates} of popovers) {
                    let markedHere = 0;
                    for (const item of candidates) {
                        if (!isVis(item) || !isUnoccluded(item)) continue;
                        if (item.disabled || item.getAttribute('aria-disabled') === 'true') continue;
                        const txt = (item.innerText || item.textContent || '').replace(/\\s+/g, ' ').trim();
                        if (!txt || txt.length > 90 || skipBtnRe.test(txt)) continue;
                        if (item.querySelector('input:not([type="checkbox"]):not([type="radio"]), select, textarea')) continue;
                        item.setAttribute('data-d2v-dd-item', String(seq++));
                        markedHere++;
                    }
                    if (markedHere > 0) {
                        el.setAttribute('data-d2v-dd-popup', 'true');
                    }
                }
            }"""
        )


async def _collect_visible_dropdown_items(page: Page) -> list[tuple[int, str]]:
    """Return `(dom_index, label_text)` pairs for visible, uncovered, non-placeholder items in open dropdowns."""
    async def _scan() -> list[tuple[int, str]]:
        try:
            raw = await page.evaluate(
                """(sel) => {
                    const items = [...document.querySelectorAll(sel)];
                    const out = [];
                    for (let idx = 0; idx < items.length; idx++) {
                        const el = items[idx];
                        if (el.disabled || el.getAttribute('aria-disabled') === 'true' || el.getAttribute('data-disabled') === 'true') {
                            continue;
                        }
                        if (el.closest('[data-state="closed"], [aria-hidden="true"], [data-aria-hidden="true"], [inert], [data-sidebar], aside, nav')) {
                            continue;
                        }
                        const st = window.getComputedStyle(el);
                        if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') continue;
                        const r = el.getBoundingClientRect();
                        if (r.width <= 2 || r.height <= 2) continue;
                        if (r.bottom > 0 && r.top < window.innerHeight && r.right > 0 && r.left < window.innerWidth) {
                            const cx = Math.min(window.innerWidth - 2, Math.max(2, r.left + r.width / 2));
                            const cy = Math.min(window.innerHeight - 2, Math.max(2, r.top + r.height / 2));
                            const topEl = document.elementFromPoint(cx, cy);
                            if (topEl && topEl !== el && !el.contains(topEl) && !topEl.contains(el)) {
                                continue;
                            }
                        }
                        const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                        if (txt) out.push([idx, txt]);
                    }
                    return out;
                }""",
                _OPEN_MENU_ITEM_SELECTOR,
            )
        except Exception:
            return []
        if not isinstance(raw, list):
            return []
        return [
            (int(pair[0]), str(pair[1]))
            for pair in raw
            if isinstance(pair, (list, tuple))
            and len(pair) >= 2
            and isinstance(pair[0], int)
            and isinstance(pair[1], str)
            and not _is_placeholder_option(pair[1])
        ]

    items = await _scan()
    if items:
        return items
    await _mark_floating_popover_items(page)
    return await _scan()


async def _wait_for_dropdown_items(page: Page, *, max_wait_ms: int = 3_500) -> list[tuple[int, str]]:
    """Wait through async API/spinner loading inside an open dropdown before collecting items."""
    await wait_for_ui_ready(page, max_wait_ms=min(max_wait_ms, 2_500))
    items = await _collect_visible_dropdown_items(page)
    if items:
        return items
    steps = max(2, min(10, max_wait_ms // 280))
    for _ in range(steps):
        await page.wait_for_timeout(280)
        await wait_for_ui_ready(page, max_wait_ms=1_200)
        items = await _collect_visible_dropdown_items(page)
        if items:
            return items
    return items


def _pick_matching_or_random_item(
    items: Sequence[tuple[int, str]],
    option_query: str,
) -> tuple[int, str] | None:
    if not items:
        return None
    q = option_query.strip().lower()
    if q and not _is_random_or_preloaded_hint(option_query):
        for idx, txt in items:
            if txt.strip().lower() == q:
                return (idx, txt)
        pat = re.compile(rf"\b{re.escape(q)}\b", re.IGNORECASE)
        for idx, txt in items:
            if pat.search(txt):
                return (idx, txt)
        for idx, txt in items:
            t_low = txt.strip().lower()
            if q in t_low or (len(t_low) > 3 and t_low in q):
                return (idx, txt)
    return random.choice(list(items))


async def select_dropdown_option(loc: Locator, option_query: str, *, timeout_ms: int = 8_000) -> str:
    """Inspect preloaded state/dropdown choices (waiting for async loads) and select matching or random valid data."""
    page = loc.page
    clean_query = option_query.strip()
    prefer_random = _is_random_or_preloaded_hint(clean_query)

    cur_val, is_disabled = await read_control_value(loc)
    if cur_val:
        if is_disabled:
            return cur_val
        popup_open = await _has_open_dropdown_popup(page)
        if not popup_open and not prefer_random and _option_matches_query(cur_val, clean_query):
            return cur_val
        if not popup_open and prefer_random and (
            "preloaded" in clean_query.lower() or "already" in clean_query.lower() or "continue" in clean_query.lower()
        ):
            return cur_val

    if not prefer_random:
        try:
            await loc.select_option(label=option_query, timeout=min(timeout_ms, 2_000))
            return clean_query
        except Exception:
            pass
        try:
            await loc.select_option(value=option_query, timeout=min(timeout_ms, 2_000))
            return clean_query
        except Exception:
            pass

    await wait_for_ui_ready(page, max_wait_ms=min(timeout_ms, 2_500))
    tag_role = await loc.evaluate(
        """el => el ? {
            tag: (el.tagName || '').toLowerCase(),
            role: (el.getAttribute('role') || '').toLowerCase(),
            editable: Boolean(el.isContentEditable),
            expanded: el.getAttribute('aria-expanded'),
            opts: el.tagName && el.tagName.toLowerCase() === 'select'
                ? [...el.options].map(o => [String(o.value ?? ''), String(o.label || o.textContent || ''), Boolean(o.disabled)])
                : []
        } : {tag: '', role: '', editable: false, expanded: null, opts: []}"""
    )
    if isinstance(tag_role, dict) and tag_role.get("tag") == "select":
        raw_opts = tag_role.get("opts") or []
        opts = [
            (str(item[0]), str(item[1]))
            for item in raw_opts
            if isinstance(item, (list, tuple)) and len(item) >= 3 and not bool(item[2])
        ]
        matched = None if prefer_random else _match_dropdown_option(option_query, opts)
        if matched is not None:
            await loc.select_option(value=matched[0], timeout=timeout_ms)
            return matched[1].strip() or matched[0]
        selectable = [
            (val, txt)
            for val, txt in opts
            if val.strip() not in ("", "0", "none") and not _is_placeholder_option(txt)
        ] or opts
        if selectable:
            picked_opt = random.choice(selectable)
            await loc.select_option(value=picked_opt[0], timeout=timeout_ms)
            return picked_opt[1].strip() or picked_opt[0]
        if cur_val:
            return cur_val

    async def _click_picked_item(choice: tuple[int, str]) -> str:
        target_item = page.locator(_OPEN_MENU_ITEM_SELECTOR).nth(choice[0])
        with contextlib.suppress(Exception):
            await target_item.scroll_into_view_if_needed(timeout=1_500)
        await target_item.click(timeout=min(timeout_ms, 4_000))
        await page.wait_for_timeout(150)
        if await _has_open_dropdown_popup(page):
            with contextlib.suppress(Exception):
                await page.keyboard.press("Escape")
        return choice[1]

    is_input = isinstance(tag_role, dict) and (
        tag_role.get("tag") in {"input", "textarea"} or bool(tag_role.get("editable"))
    )

    if is_input:
        await loc.click(timeout=min(timeout_ms, 4_000))
        items = await _wait_for_dropdown_items(page, max_wait_ms=min(timeout_ms, 3_000))
        picked_item = _pick_matching_or_random_item(items, option_query) if items else None
        if not prefer_random and (picked_item is None or picked_item[1].strip().lower() != clean_query.lower()):
            await loc.fill(option_query, timeout=min(timeout_ms, 4_000))
            filtered_items = await _wait_for_dropdown_items(page, max_wait_ms=min(timeout_ms, 2_500))
            if filtered_items:
                picked_item = _pick_matching_or_random_item(filtered_items, option_query)
            else:
                await loc.fill("", timeout=min(timeout_ms, 3_000))
                items = await _wait_for_dropdown_items(page, max_wait_ms=min(timeout_ms, 2_500))
                picked_item = _pick_matching_or_random_item(items, "")
        if picked_item is not None:
            return await _click_picked_item(picked_item)
        if cur_val:
            return cur_val
        if not prefer_random:
            await loc.fill(option_query, timeout=min(timeout_ms, 4_000))
            with contextlib.suppress(Exception):
                await loc.press("Enter", timeout=2_000)
        return clean_query

    expanded = tag_role.get("expanded") if isinstance(tag_role, dict) else None
    popup_now = await _has_open_dropdown_popup(page)
    already_open = popup_now if expanded is None else (expanded == "true" and popup_now)
    if not already_open:
        await loc.click(timeout=min(timeout_ms, 5_000))

    items = await _wait_for_dropdown_items(page, max_wait_ms=min(timeout_ms, 3_500))

    search_loc = page.locator(
        "[role='listbox'] input, [role='dialog'] input[type='search'], input[cmdk-input], [data-radix-popper-content-wrapper] input, [data-d2v-dd-popup='true'] input, [role='combobox'][aria-expanded='true'] input"
    ).first
    has_search = False
    try:
        has_search = await search_loc.count() > 0 and await search_loc.is_visible()
    except Exception:
        has_search = False

    exact_or_partial: tuple[int, str] | None = None
    if not prefer_random:
        q_low = clean_query.lower()
        exact_or_partial = next(
            (item for item in items if q_low == item[1].lower() or q_low in item[1].lower()),
            None,
        )
        if exact_or_partial is None and has_search:
            with contextlib.suppress(Exception):
                await search_loc.fill(option_query, timeout=min(timeout_ms, 3_000))
                searched_items = await _wait_for_dropdown_items(page, max_wait_ms=min(timeout_ms, 2_500))
                if searched_items:
                    exact_or_partial = next(
                        (item for item in searched_items if q_low == item[1].lower() or q_low in item[1].lower()),
                        searched_items[0],
                    )
                else:
                    await search_loc.fill("", timeout=min(timeout_ms, 2_500))
                    with contextlib.suppress(Exception):
                        await search_loc.dispatch_event("input")
                    items = await _wait_for_dropdown_items(page, max_wait_ms=min(timeout_ms, 2_500))

    picked_item = exact_or_partial or _pick_matching_or_random_item(items, option_query)
    if picked_item is not None:
        return await _click_picked_item(picked_item)

    if not prefer_random:
        opt_pattern = re.compile(re.escape(clean_query), re.IGNORECASE)
        fallback_cand = page.get_by_role("option", name=opt_pattern).first
        if await fallback_cand.count() > 0 and await fallback_cand.is_visible():
            await fallback_cand.click(timeout=timeout_ms)
            await page.wait_for_timeout(150)
            if await _has_open_dropdown_popup(page):
                with contextlib.suppress(Exception):
                    await page.keyboard.press("Escape")
            return clean_query

    if await _has_open_dropdown_popup(page):
        with contextlib.suppress(Exception):
            await page.keyboard.press("Escape")
    if cur_val:
        return cur_val
    raise ValueError(f"Dropdown had no selectable options matching {option_query!r}.")


async def human_move_and_highlight(
    page: Page,
    loc: Locator,
    *,
    highlight: bool = True,
    ripple: bool = False,
    move_pause_ms: int = 220,
    timeout_ms: int = 1_200,
) -> None:
    """Move virtual cursor smoothly onto `loc` with highlight and optional click ripple."""
    with contextlib.suppress(Exception):
        await loc.scroll_into_view_if_needed(timeout=min(timeout_ms, 1_200))
    try:
        box = await loc.bounding_box(timeout=timeout_ms)
    except Exception:
        box = None
    if box and box["width"] > 0 and box["height"] > 0:
        cx = box["x"] + box["width"] / 2.0
        cy = box["y"] + box["height"] / 2.0
        with contextlib.suppress(Exception):
            await page.evaluate(
                """({x, y, w, h, doHighlight}) => {
                    if (window.__moveCursor) window.__moveCursor(x, y);
                    if (doHighlight && window.__highlight) window.__highlight(x - w/2, y - h/2, w, h);
                }""",
                {"x": cx, "y": cy, "w": box["width"], "h": box["height"], "doHighlight": highlight},
            )
        if move_pause_ms > 0:
            await asyncio.sleep(move_pause_ms / 1000.0)
        if ripple:
            with contextlib.suppress(Exception):
                await page.evaluate(
                    "({x, y}) => { if (window.__ripple) window.__ripple(x, y); }",
                    {"x": cx, "y": cy},
                )
            await asyncio.sleep(0.14)


async def human_fill_input(
    page: Page,
    loc: Locator,
    value: str,
    *,
    char_delay_ms: int = 45,
    timeout_ms: int = 8_000,
) -> None:
    """Focus and fill an input at normal human typing speed, keeping React controlled inputs in sync."""
    # Fail promptly if the element does not appear within a single timeout budget
    await loc.wait_for(state="visible", timeout=timeout_ms)
    with contextlib.suppress(Exception):
        await loc.scroll_into_view_if_needed(timeout=min(timeout_ms, 1_500))
    try:
        await loc.click(timeout=min(timeout_ms, 2_000))
    except Exception:
        with contextlib.suppress(Exception):
            await loc.focus(timeout=min(timeout_ms, 1_500))

    if char_delay_ms <= 0 or not value:
        await loc.fill(value, timeout=min(timeout_ms, 5_000))
        return

    await loc.fill("", timeout=min(timeout_ms, 4_000))
    try:
        type_timeout = max(timeout_ms, len(value) * char_delay_ms + 3_000)
        await loc.press_sequentially(value, delay=char_delay_ms, timeout=type_timeout)
        with contextlib.suppress(Exception):
            if await loc.input_value(timeout=1_000) == value:
                return
    except Exception:
        pass

    # React controlled-input fallback if keystrokes did not stick cleanly
    await loc.fill(value, timeout=min(timeout_ms, 5_000))
    with contextlib.suppress(Exception):
        await loc.evaluate(
            """(el, val) => {
                const proto = el.tagName === 'TEXTAREA' ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
                const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
                if (setter) setter.call(el, val); else el.value = val;
                if (el._valueTracker) el._valueTracker.setValue('');
                el.dispatchEvent(new Event('input', {bubbles: true, composed: true}));
                el.dispatchEvent(new Event('change', {bubbles: true, composed: true}));
            }""",
            value,
        )


def _extract_label_candidates(target_description: str, title: str) -> list[str]:
    candidates: list[str] = []
    for raw in (target_description, title):
        candidates.extend(m.strip() for m in _QUOTED_LABEL_RE.findall(raw) if m.strip())
    for raw in (target_description, title):
        cleaned = re.sub(r"\b(button|field|input|textbox|dropdown|select|link|tab|click|fill|enter|type)\b", " ", raw, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"':.-")
        if cleaned and len(cleaned) >= 2:
            candidates.append(cleaned)
    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        low = item.lower()
        if low not in seen:
            seen.add(low)
            deduped.append(item)
    return deduped


async def is_editable_locator(loc: Locator) -> bool:
    """Return True if the first matched element supports typing/filling (`input`, `textarea`, `select`, `contenteditable`)."""
    try:
        return bool(
            await loc.first.evaluate(
                """el => {
                    if (!el) return false;
                    const tag = (el.tagName || '').toLowerCase();
                    if (tag === 'input' || tag === 'textarea' || tag === 'select') return !el.disabled;
                    if (el.isContentEditable) return true;
                    const role = (el.getAttribute('role') || '').toLowerCase();
                    return role === 'textbox' || role === 'searchbox' || role === 'spinbutton';
                }"""
            )
        )
    except Exception:
        return False


async def _resolve_dom_field_locator(
    page: Page,
    *,
    action: str,
    labels: Sequence[str],
    query_tokens: set[str],
    outside_modal: bool = False,
) -> StructuredLocator | None:
    """Resolve unnamed or React/Tailwind form fields using DOM label/placeholder/dialog proximity."""
    if action not in {"fill", "select"}:
        return None
    try:
        candidates_raw = await page.evaluate(
            """({labels, tokens, action, outsideModal}) => {
                const isVis = (el) => {
                    if (!el) return false;
                    const st = window.getComputedStyle(el);
                    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
                    const r = el.getBoundingClientRect();
                    return r.width > 2 && r.height > 2;
                };
                const modals = outsideModal
                    ? []
                    : [...document.querySelectorAll('[role="dialog"], [role="alertdialog"], [aria-modal="true"]')].filter(isVis);
                const selector = action === 'select'
                    ? 'select, [role="combobox"], input:not([type="hidden"]):not([type="checkbox"]):not([type="radio"]), button[aria-haspopup], button'
                    : 'input:not([type="hidden"]):not([type="checkbox"]):not([type="radio"]):not([type="submit"]):not([type="button"]):not([type="file"]), textarea, [contenteditable="true"], [role="textbox"]';
                const fieldCountSelector = 'input:not([type="hidden"]), textarea, select, [role="textbox"], [role="combobox"]';
                const scopeRoots = modals.length > 0 ? modals : [document];
                const seen = new Set();
                const controls = [];
                for (let modalIdx = 0; modalIdx < scopeRoots.length; modalIdx++) {
                    const root = scopeRoots[modalIdx];
                    for (const el of root.querySelectorAll(selector)) {
                        if (outsideModal && el.closest('[role="dialog"], [role="alertdialog"], [aria-modal="true"]')) continue;
                        if (!seen.has(el) && isVis(el) && !el.disabled) {
                            seen.add(el);
                            controls.push({el, root, modalIdx, inModal: modals.length > 0});
                        }
                    }
                }
                const normText = (s) => (s || '').replace(/[_*:-]+/g, ' ').replace(/\\s+/g, ' ').trim().toLowerCase();
                const labelLower = labels.map(normText).filter(Boolean);
                const tokList = tokens;
                const getHintText = (el) => {
                    const parts = [];
                    if (el.labels) {
                        for (const lb of el.labels) parts.push(lb.innerText || lb.textContent || '');
                    }
                    const wrapLabel = el.closest('label');
                    if (wrapLabel && wrapLabel.querySelectorAll(fieldCountSelector).length <= 1) {
                        parts.push(wrapLabel.innerText || wrapLabel.textContent || '');
                    }
                    for (const attr of ['aria-label', 'placeholder', 'name', 'id', 'data-testid']) {
                        const v = el.getAttribute(attr);
                        if (v) parts.push(v);
                    }
                    const labelledBy = el.getAttribute('aria-labelledby');
                    if (labelledBy) {
                        for (const lid of labelledBy.split(/\\s+/)) {
                            const ref = document.getElementById(lid);
                            if (ref) parts.push(ref.innerText || ref.textContent || '');
                        }
                    }
                    const prevSib = el.previousElementSibling;
                    if (prevSib && (!prevSib.querySelector || prevSib.querySelectorAll(fieldCountSelector).length === 0)) {
                        const ptxt = (prevSib.innerText || prevSib.textContent || '').trim();
                        if (ptxt && ptxt.length <= 64) parts.push(ptxt);
                    }
                    let container = el.parentElement;
                    for (let step = 0; step < 3 && container; step++) {
                        // Stop before crossing into a shared grid/form wrapper that owns multiple fields.
                        if (container.querySelectorAll(fieldCountSelector).length > 1) break;
                        for (const child of container.children) {
                            if (child === el || child.contains(el)) continue;
                            if (child.querySelector && child.querySelectorAll(fieldCountSelector).length > 0) continue;
                            const tag = (child.tagName || '').toLowerCase();
                            if (['label', 'span', 'p', 'div', 'h4', 'h5', 'strong'].includes(tag)) {
                                const txt = (child.innerText || child.textContent || '').trim();
                                if (txt && txt.length <= 64) parts.push(txt);
                            }
                        }
                        const cPrev = container.previousElementSibling;
                        if (cPrev && (!cPrev.querySelector || cPrev.querySelectorAll(fieldCountSelector).length === 0)) {
                            const tag = (cPrev.tagName || '').toLowerCase();
                            if (['label', 'span', 'p', 'div', 'h4', 'h5', 'strong'].includes(tag)) {
                                const ctxt = (cPrev.innerText || cPrev.textContent || '').trim();
                                if (ctxt && ctxt.length <= 64) parts.push(ctxt);
                            }
                        }
                        container = container.parentElement;
                    }
                    return normText(parts.join(' '));
                };
                const scored = [];
                for (let idx = 0; idx < controls.length; idx++) {
                    const {el, root, modalIdx, inModal} = controls[idx];
                    const hint = getHintText(el);
                    if (!hint) continue;
                    let score = inModal ? 15 : 0;
                    for (const lbl of labelLower) {
                        if (hint === lbl) score += 60;
                        else if (hint.includes(lbl)) score += 35;
                    }
                    let tokHits = 0;
                    for (const tok of tokList) {
                        if (hint.includes(tok)) tokHits++;
                    }
                    score += tokHits * 12;
                    if (tokHits === 0 && !labelLower.some(lbl => hint.includes(lbl))) continue;

                    const tag = (el.tagName || '').toLowerCase();
                    if (action === 'select' && (tag === 'select' || el.getAttribute('role') === 'combobox' || el.hasAttribute('aria-haspopup'))) {
                        score += 14;
                    } else if (action === 'select' && tag === 'button' && tokHits === 0) {
                        continue;
                    }
                    const idAttr = el.getAttribute('id');
                    const nameAttr = el.getAttribute('name');
                    const phAttr = el.getAttribute('placeholder');
                    const ariaAttr = el.getAttribute('aria-label');
                    const testIdAttr = el.getAttribute('data-testid');
                    const domIdx = [...root.querySelectorAll(selector)].indexOf(el);
                    const selCands = [];
                    if (testIdAttr) selCands.push({strategy: 'get_by_test_id', value: testIdAttr, requireUnique: true});
                    if (ariaAttr) selCands.push({strategy: 'get_by_label', value: ariaAttr, requireUnique: true});
                    if (phAttr) selCands.push({strategy: 'get_by_placeholder', value: phAttr, requireUnique: true});
                    if (idAttr && /^[A-Za-z_][A-Za-z0-9_-]*$/.test(idAttr)) selCands.push({strategy: 'locator', value: '#' + idAttr, requireUnique: true});
                    if (nameAttr) selCands.push({strategy: 'locator', value: `${tag}[name="${nameAttr.replace(/"/g, '\\"')}"]`, requireUnique: true});
                    if (domIdx >= 0) {
                        selCands.push({strategy: 'locator', value: selector, nth: domIdx, scopedDialog: inModal, modalIdx});
                    }
                    scored.push({score, selCands});
                }
                scored.sort((a, b) => b.score - a.score);
                return scored.slice(0, 3);
            }""",
            {"labels": list(labels), "tokens": sorted(query_tokens), "action": action, "outsideModal": outside_modal},
        )
    except Exception:
        return None

    if not isinstance(candidates_raw, list):
        return None

    for item in candidates_raw:
        if not isinstance(item, dict):
            continue
        for cand_dict in item.get("selCands", []):
            if not isinstance(cand_dict, dict):
                continue
            strategy = cand_dict.get("strategy")
            value = cand_dict.get("value")
            if not isinstance(strategy, str) or not isinstance(value, str):
                continue
            nth = cand_dict.get("nth")
            modal_idx = cand_dict.get("modalIdx")
            within = (
                StructuredLocator(
                    strategy="locator",
                    value='[role="dialog"], [role="alertdialog"], [aria-modal="true"]',
                    nth=modal_idx if isinstance(modal_idx, int) else 0,
                )
                if cand_dict.get("scopedDialog")
                else None
            )
            loc_obj = StructuredLocator(
                strategy=cast(LocatorStrategy, strategy),
                value=value,
                within=within,
                nth=nth if isinstance(nth, int) else None,
            )
            try:
                pw_loc = resolve_locator(page, loc_obj)
                cnt = await pw_loc.count()
                if cnt == 0:
                    continue
                # Avoid ambiguous unique attributes matching an unintended earlier control.
                if cnt > 1 and cand_dict.get("requireUnique"):
                    continue
                if cnt > 1 and loc_obj.nth is None:
                    loc_obj = loc_obj.model_copy(update={"nth": 0})
                    pw_loc = resolve_locator(page, loc_obj)
                if await pw_loc.is_visible():
                    return loc_obj
            except Exception:
                continue
    return None


async def find_playwright_locator(
    page: Page,
    *,
    action: str,
    target_description: str,
    title: str = "",
    nodes: Sequence[AriaNode] = (),
) -> StructuredLocator | None:
    """Resolve an interactive Playwright `StructuredLocator` directly via ARIA + DOM semantics (no screenshots)."""
    labels = _extract_label_candidates(target_description, title)
    combined = f"{target_description} {title}".lower()

    # 1. Exact/keyword ARIA node match via Playwright ref normalization
    query_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", combined)
        if tok not in _STOPWORDS and len(tok) >= 2
    }
    role_pref: frozenset[str] = {
        "fill": _FILL_ROLES,
        "click": _CLICK_ROLES,
        "select": _SELECT_ROLES,
    }.get(action, frozenset())

    scored_nodes: list[tuple[int, AriaNode]] = []
    for idx, node in enumerate(nodes):
        if not node.ref:
            continue
        if action in {"fill", "select"} and node.role in _NON_EDITABLE_CONTAINER_ROLES:
            continue
        if action == "click" and node.role in {"dialog", "alertdialog", "main", "document", "navigation", "application", "form", "region"}:
            continue
        nearby = _nearby_context_label(nodes, idx) if not node.name else ""
        name_low = f"{node.name} {nearby or ''}".strip().lower()
        node_tokens = set(re.findall(r"[a-z0-9]+", name_low))
        overlap = len(query_tokens & node_tokens)
        if not overlap and not any(lbl.lower() in name_low for lbl in labels):
            continue
        score = overlap * 10
        if any(lbl.lower() == node.name.strip().lower() for lbl in labels):
            score += 25
        if node.role in role_pref:
            score += 12
        scored_nodes.append((score, node))

    for _, node in sorted(scored_nodes, key=lambda pair: pair[0], reverse=True)[:4]:
        if not node.ref:
            continue
        try:
            ref_loc = page.get_by_ref(node.ref).first
            if await ref_loc.is_visible():
                if action == "fill" and not await is_editable_locator(ref_loc):
                    continue
                normalized = await normalize_ref_to_locator(page, node.ref)
                if action in {"fill", "select"} and normalized.strategy == "get_by_role" and normalized.value in _NON_EDITABLE_CONTAINER_ROLES:
                    continue
                return normalized
        except Exception:
            continue

    # 2. DOM label/placeholder/modal proximity matching before broad fallbacks
    dom_action = "select" if (action == "click" and any(kw in combined for kw in ("dropdown", "combobox", "select"))) else action
    outside_modal = any(kw in combined for kw in ("outside", "toolbar", "table search", "main content"))
    dom_match = await _resolve_dom_field_locator(
        page,
        action=dom_action,
        labels=labels,
        query_tokens=query_tokens,
        outside_modal=outside_modal,
    )
    if dom_match is not None:
        return dom_match

    # 3. Momus-style Playwright semantic locators and DOM patterns
    candidates: list[StructuredLocator] = []
    if action == "fill":
        for lbl in labels:
            candidates.append(StructuredLocator(strategy="get_by_label", value=lbl))
            candidates.append(StructuredLocator(strategy="get_by_placeholder", value=lbl))
            candidates.append(StructuredLocator(strategy="get_by_role", value="textbox", name=lbl))
        if any(kw in combined for kw in ("pass", "password", "secret", "token", "key")):
            for sel in ("input[type='password']", "input[name*='pass' i]", "input[placeholder*='pass' i]"):
                candidates.append(StructuredLocator(strategy="locator", value=sel))
        elif any(kw in combined for kw in ("email", "user", "login", "account")):
            for sel in (
                "input[type='email']",
                "input[name*='email' i]",
                "input[name*='user' i]",
                "input[placeholder*='email' i]",
                "input[placeholder*='user' i]",
                "input:not([type='password']):not([type='hidden']):not([type='checkbox']):not([type='radio'])",
            ):
                candidates.append(StructuredLocator(strategy="locator", value=sel))
        elif any(kw in combined for kw in ("otp", "2fa", "code")):
            candidates.append(StructuredLocator(strategy="locator", value="input[autocomplete='one-time-code'], input[name*='otp' i], input[name*='code' i]"))
        candidates.append(StructuredLocator(strategy="locator", value="textarea, input[type='text']"))
    elif action == "select":
        for lbl in labels:
            candidates.append(StructuredLocator(strategy="get_by_label", value=lbl))
            candidates.append(StructuredLocator(strategy="get_by_role", value="combobox", name=lbl))
        candidates.append(StructuredLocator(strategy="locator", value="select"))
        candidates.append(StructuredLocator(strategy="locator", value="[role='combobox']"))
    else:
        for lbl in labels:
            candidates.append(StructuredLocator(strategy="get_by_role", value="button", name=lbl))
            candidates.append(StructuredLocator(strategy="get_by_role", value="combobox", name=lbl))
            candidates.append(StructuredLocator(strategy="get_by_role", value="checkbox", name=lbl))
            candidates.append(StructuredLocator(strategy="get_by_label", value=lbl))
            candidates.append(StructuredLocator(strategy="get_by_role", value="link", name=lbl))
            candidates.append(StructuredLocator(strategy="get_by_text", value=lbl))
        if any(kw in combined for kw in ("dropdown", "combobox")):
            candidates.append(StructuredLocator(strategy="locator", value="[role='combobox'], select"))
        if any(kw in combined for kw in ("submit", "login", "log in", "sign in", "signin", "continue")):
            for sel in (
                "button[type='submit']",
                "input[type='submit']",
                "button:has-text('Login')",
                "button:has-text('Log In')",
                "button:has-text('Sign in')",
                "button:has-text('Sign In')",
                "button:has-text('Submit')",
            ):
                candidates.append(StructuredLocator(strategy="locator", value=sel))
        elif any(kw in combined for kw in ("eye", "toggle", "visibility", "reveal")):
            candidates.append(StructuredLocator(strategy="locator", value="button[aria-label*='password' i], button:has(svg)"))

    for cand in candidates:
        try:
            pw_loc = resolve_locator(page, cand)
            cnt = await pw_loc.count()
            if cnt == 0:
                continue
            target = pw_loc.first if cnt > 1 else pw_loc
            if await target.is_visible():
                if action == "fill" and not await is_editable_locator(target):
                    continue
                return cand.model_copy(update={"nth": 0 if cnt > 1 else None})
        except Exception:
            continue
    return None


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
        enable_cursor: bool = False,
    ) -> BrowserContext:
        """Create an isolated BrowserContext with fixed viewport (never setting `record_video_dir`)."""
        if self._browser is None:
            await self.start()
        assert self._browser is not None
        context = await self._browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height},
            storage_state=storage_state,
        )
        if enable_cursor:
            await context.add_init_script(CURSOR_INIT_SCRIPT)
        return context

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


async def extract_visible_page_alerts(page: Page) -> str | None:
    """Read visible app alerts, toasts, inline validation messages, and empty required fields."""
    try:
        raw = await page.evaluate(
            """() => {
                const isVis = (el) => {
                    if (!el) return false;
                    const st = window.getComputedStyle(el);
                    if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
                    const r = el.getBoundingClientRect();
                    return r.width > 1 && r.height > 1;
                };
                const sels = [
                    '[role="alert"]',
                    '[role="status"]',
                    '.Toastify__toast--error',
                    '[data-sonner-toast]',
                    '.error-message',
                    '.text-destructive',
                    '.text-red-500',
                    '.text-red-600',
                    '.text-rose-500',
                    '.text-rose-600',
                    '.text-danger',
                    '.invalid-feedback',
                    '[data-error]',
                ].join(', ');
                const msgs = [];
                for (const el of document.querySelectorAll(sels)) {
                    if (!isVis(el)) continue;
                    const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                    if (txt && txt.length >= 3 && txt.length <= 240 && !msgs.includes(txt)) {
                        msgs.push(txt);
                    }
                }
                const scopes = [...document.querySelectorAll('[role="dialog"], [role="alertdialog"], form')].filter(isVis);
                if (scopes.length > 0 && msgs.length < 3) {
                    const errRe = /\\b(required|invalid|missing|must be|please enter|please select|cannot be empty|already exists)\\b/i;
                    for (const sc of scopes) {
                        for (const el of sc.querySelectorAll('p, span, div, small')) {
                            if (el.children.length > 0 || !isVis(el)) continue;
                            const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                            if (!txt || txt.length < 3 || txt.length > 140 || msgs.includes(txt)) continue;
                            const st = window.getComputedStyle(el);
                            const m = st.color.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)/);
                            const isRed = m && Number(m[1]) > 170 && Number(m[2]) < 105 && Number(m[3]) < 105;
                            if (isRed || errRe.test(txt)) {
                                msgs.push(txt);
                                if (msgs.length >= 3) break;
                            }
                        }
                    }
                    const missingFields = [];
                    for (const sc of scopes) {
                        for (const inp of sc.querySelectorAll('input[required]:not([type="hidden"]), select[required], textarea[required], [aria-required="true"], [aria-invalid="true"]')) {
                            if (!isVis(inp)) continue;
                            const val = ('value' in inp ? String(inp.value || '') : (inp.innerText || '')).trim();
                            if (val && inp.getAttribute('aria-invalid') !== 'true') continue;
                            let lbl = inp.getAttribute('aria-label') || inp.getAttribute('placeholder') || inp.getAttribute('name') || '';
                            if (!lbl && inp.labels && inp.labels[0]) lbl = inp.labels[0].innerText || '';
                            if (!lbl && inp.parentElement) {
                                const prev = inp.parentElement.querySelector('label');
                                if (prev) lbl = prev.innerText || '';
                            }
                            lbl = lbl.replace(/\\*+/g, '').replace(/\\s+/g, ' ').trim();
                            if (lbl && !missingFields.includes(lbl)) missingFields.push(lbl);
                        }
                    }
                    if (missingFields.length > 0) {
                        msgs.push('Missing/invalid fields: ' + missingFields.slice(0, 4).join(', '));
                    }
                }
                return msgs.slice(0, 3).join(' | ');
            }"""
        )
        return str(raw).strip() or None if raw else None
    except Exception:
        return None


_DIALOG_LINE_RE = re.compile(r"^(\s*)-\s+(?:dialog|alertdialog)\b")


def compact_aria_snapshot(snapshot_text: str, max_chars: int = 16_000) -> str:
    """Keep active dialog subtrees first so modal controls are never truncated out of ARIA context."""
    if len(snapshot_text) <= max_chars:
        return snapshot_text

    lines = snapshot_text.splitlines()
    dialog_chunks: list[str] = []
    other_lines: list[str] = []
    i = 0
    while i < len(lines):
        m = _DIALOG_LINE_RE.match(lines[i])
        if m:
            base_indent = len(m.group(1))
            block = [lines[i]]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.strip() == "":
                    block.append(nxt)
                    i += 1
                    continue
                cur_indent = len(nxt) - len(nxt.lstrip(" "))
                if cur_indent <= base_indent:
                    break
                block.append(nxt)
                i += 1
            dialog_chunks.append("\n".join(block))
        else:
            other_lines.append(lines[i])
            i += 1

    if not dialog_chunks:
        head_budget = max_chars * 2 // 3
        tail_budget = max(0, max_chars - head_budget - 20)
        if tail_budget > 0:
            return f"{snapshot_text[:head_budget]}\n... [truncated] ...\n{snapshot_text[-tail_budget:]}"[:max_chars]
        return snapshot_text[:max_chars]

    dialog_section = "\n".join(dialog_chunks)
    dialog_cap = max(max_chars // 2, min(len(dialog_section), int(max_chars * 0.75)))
    if len(dialog_section) > dialog_cap:
        dialog_section = dialog_section[:dialog_cap]

    remaining = max_chars - len(dialog_section) - 24
    if remaining <= 120:
        return dialog_section[:max_chars]

    other_text = "\n".join(other_lines)
    if len(other_text) <= remaining:
        return f"{dialog_section}\n\n{other_text}"
    head_len = remaining * 2 // 3
    tail_len = max(0, remaining - head_len - 20)
    context_slice = (
        f"{other_text[:head_len]}\n... [truncated] ...\n{other_text[-tail_len:]}"
        if tail_len > 0
        else other_text[:remaining]
    )
    return f"{dialog_section}\n\n{context_slice}"[:max_chars]


def _domain_from_url(target_url: str) -> str:
    host = (urlparse(target_url).hostname or "").strip().lower()
    if host and "." in host and not host.replace(".", "").isdigit():
        return host
    slug = re.sub(r"[^a-z0-9]+", "-", host).strip("-") or "app"
    return f"{slug}.local"


def _pick_dom_number(min_raw: str, max_raw: str, step_raw: str) -> str:
    rng = random.SystemRandom()
    low: float | None = None
    high: float | None = None
    with contextlib.suppress(ValueError):
        if min_raw:
            low = float(min_raw)
    with contextlib.suppress(ValueError):
        if max_raw:
            high = float(max_raw)
    if low is not None and high is not None and high >= low:
        val = low + (high - low) * 0.5
    elif low is not None:
        val = low + rng.randint(1, 20)
    elif high is not None:
        val = max(0.0, high - rng.randint(1, 10))
    else:
        val = float(rng.randint(11, 89))

    if step_raw and step_raw != "any":
        with contextlib.suppress(ValueError):
            step_num = float(step_raw)
            if step_num > 0:
                base = low or 0.0
                val = base + round((val - base) / step_num) * step_num
                if float(val).is_integer():
                    return str(int(val))
                return f"{val:.2f}".rstrip("0").rstrip(".")
    return str(int(val)) if float(val).is_integer() else f"{val:.2f}".rstrip("0").rstrip(".")


def _pick_dom_date(min_raw: str, max_raw: str) -> str:
    chosen = datetime.now(UTC).date()
    with contextlib.suppress(ValueError):
        if min_raw:
            chosen = max(chosen, date.fromisoformat(min_raw[:10]))
    with contextlib.suppress(ValueError):
        if max_raw:
            chosen = min(chosen, date.fromisoformat(max_raw[:10]))
    return chosen.isoformat()


async def infer_input_value_from_dom(
    loc: Locator,
    *,
    step_title: str = "",
    target_description: str = "",
    target_url: str = "",
) -> str | None:
    """Inspect live HTML input metadata/constraints/datalist to generate a valid non-hardcoded value."""
    try:
        meta = await loc.first.evaluate(
            """el => {
                if (!el) return null;
                let lbl = el.getAttribute('aria-label') || '';
                if (!lbl && el.labels && el.labels[0]) lbl = el.labels[0].innerText || '';
                if (!lbl && el.parentElement) {
                    const lb = el.parentElement.querySelector('label');
                    if (lb) lbl = lb.innerText || '';
                }
                const listId = el.getAttribute('list');
                const dl = listId ? document.getElementById(listId) : null;
                const datalist = dl ? [...dl.querySelectorAll('option')].map(o => String(o.value || o.textContent || '').trim()).filter(Boolean) : [];
                return {
                    tag: (el.tagName || '').toLowerCase(),
                    type: (el.getAttribute('type') || el.type || 'text').toLowerCase(),
                    name: String(el.getAttribute('name') || ''),
                    id: String(el.getAttribute('id') || ''),
                    placeholder: String(el.getAttribute('placeholder') || ''),
                    min: String(el.getAttribute('min') || ''),
                    max: String(el.getAttribute('max') || ''),
                    step: String(el.getAttribute('step') || ''),
                    minLength: Number(el.minLength > 0 ? el.minLength : 0),
                    maxLength: Number(el.maxLength > 0 && el.maxLength < 10000 ? el.maxLength : 0),
                    labelText: lbl.replace(/\\s+/g, ' ').trim(),
                    datalist: datalist.slice(0, 30),
                };
            }"""
        )
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None

    datalist = [str(v) for v in (meta.get("datalist") or []) if not _is_placeholder_option(str(v))]
    if datalist:
        return random.choice(datalist)

    input_type = str(meta.get("type") or "text").lower()
    dom_ctx = " ".join(
        str(meta.get(k) or "") for k in ("labelText", "placeholder", "name", "id")
    ).strip()
    combined = f"{dom_ctx} {step_title} {target_description}".lower()
    suffix = secrets.token_hex(2)
    rng = random.SystemRandom()
    now_dt = datetime.now(UTC)
    max_len = int(meta.get("maxLength") or 0)
    min_len = int(meta.get("minLength") or 0)

    if input_type == "url" or any(k in combined for k in ("website", "homepage", "url")):
        value = target_url or f"https://{_domain_from_url(target_url)}"
    elif input_type == "email" or "email" in combined or "e-mail" in combined:
        value = f"qa.{suffix}@{_domain_from_url(target_url)}"
    elif input_type == "date":
        value = _pick_dom_date(str(meta.get("min") or ""), str(meta.get("max") or ""))
    elif input_type == "datetime-local":
        d_str = _pick_dom_date(str(meta.get("min") or ""), str(meta.get("max") or ""))
        value = f"{d_str}T{now_dt.strftime('%H:%M')}"
    elif input_type == "month":
        value = now_dt.strftime("%Y-%m")
    elif input_type == "time":
        value = now_dt.strftime("%H:%M")
    elif input_type in {"number", "range"} or any(
        re.search(rf"\b{k}\b", combined) for k in ("price", "amount", "cost", "qty", "quantity", "count", "age", "life", "percent")
    ):
        value = _pick_dom_number(str(meta.get("min") or ""), str(meta.get("max") or ""), str(meta.get("step") or ""))
    elif input_type == "tel" or any(re.search(rf"\b{k}\b", combined) for k in ("phone", "mobile", "tel", "fax")):
        digits = "".join(str(rng.randint(2, 9)) if i in (0, 3) else str(rng.randint(0, 9)) for i in range(10))
        value = digits[: max_len or 10]
    elif "date" in combined:
        value = _pick_dom_date(str(meta.get("min") or ""), str(meta.get("max") or ""))
    else:
        raw_label = str(meta.get("labelText") or target_description or step_title or "Entry")
        words = re.findall(r"[A-Za-z0-9]+", raw_label)
        skip = {"enter", "fill", "type", "input", "provide", "the", "a", "an", "into", "field"}
        meaningful = [w for w in words if w.lower() not in skip][:3]
        base = " ".join(meaningful) if meaningful else "Entry"
        value = f"{base} {suffix}"

    if min_len > 0 and len(value) < min_len:
        value = (value + secrets.token_hex(min_len)).strip()[: max(min_len, len(value))]
    if max_len > 0 and len(value) > max_len:
        value = value[:max_len].strip() or suffix[:max_len]
    return value


def storage_state_from_dict(raw: Mapping[str, Any]) -> StorageState:
    """Typed helper converting a JSON dict back into Playwright StorageState."""
    return cast(StorageState, dict(raw))
