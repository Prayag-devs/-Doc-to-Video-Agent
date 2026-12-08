"""Runtime page condition and performance telemetry collector for Playwright exploration."""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any, Literal

from playwright.async_api import ConsoleMessage, Page, Request, Response
from pydantic import BaseModel, Field

PerformanceTier = Literal["fast", "normal", "slow", "degraded"]

_LOADING_SELECTORS = (
    '[aria-busy="true"]',
    '[role="progressbar"]',
    ".spinner",
    ".loading",
    "[data-loading='true']",
    "[data-state='loading']",
    ".animate-spin",
    ".animate-pulse",
    "[class*='spinner' i]",
    "[class*='loader' i]",
    "[class*='skeleton' i]",
)


async def detect_loading_indicator(page: Page) -> bool:
    """Return True if visible spinners, skeletons, busy regions, or short loading labels are active."""
    script = """(selectors) => {
        const isVis = (el) => {
            if (!el) return false;
            const st = window.getComputedStyle(el);
            if (st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
            const r = el.getBoundingClientRect();
            return r.width > 1 && r.height > 1;
        };
        for (const sel of selectors) {
            for (const el of document.querySelectorAll(sel)) {
                if (isVis(el)) return true;
            }
        }
        const loadingRe = /^(?:loading(?: options| data| results)?|fetching|searching|please wait|saving|submitting)(?:\\.{1,3}|…)?$/i;
        for (const el of document.querySelectorAll('span, p, div, li, small, td, button')) {
            if (el.children.length > 0 || !isVis(el)) continue;
            const txt = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
            if (txt && txt.length <= 48 && loadingRe.test(txt)) {
                return true;
            }
        }
        return false;
    }"""
    with contextlib.suppress(Exception):
        return bool(await page.evaluate(script, list(_LOADING_SELECTORS)))
    return False


async def wait_for_ui_ready(
    page: Page,
    *,
    max_wait_ms: int = 2_500,
    poll_interval_ms: int = 120,
) -> bool:
    """Poll until visible UI spinners/loading labels clear (returns immediately if already idle)."""
    deadline = time.monotonic() + (max_wait_ms / 1000.0)
    loading = await detect_loading_indicator(page)
    while loading and time.monotonic() < deadline:
        await asyncio.sleep(poll_interval_ms / 1000.0)
        loading = await detect_loading_indicator(page)
    return not loading


class PageConditionSummary(BaseModel):
    """Snapshot of page load/API performance and live UI readiness conditions."""

    url: str = ""
    load_ms: int = 0
    dom_settled_ms: int = 0
    max_api_ms: int = 0
    in_flight_requests: int = 0
    failed_requests: int = 0
    console_error_count: int = 0
    page_error_count: int = 0
    has_loading_indicator: bool = False
    performance_tier: PerformanceTier = "normal"
    recommended_wait_ms: int = Field(default=350, ge=0)
    recommended_timeout_ms: int = Field(default=10_000, ge=1000)

    def to_decision_context(self) -> dict[str, Any]:
        """Return compact dict passed into Jev decision state payloads."""
        return {
            "load_ms": self.load_ms,
            "dom_settled_ms": self.dom_settled_ms,
            "max_api_ms": self.max_api_ms,
            "in_flight_requests": self.in_flight_requests,
            "failed_requests": self.failed_requests,
            "console_error_count": self.console_error_count,
            "has_loading_indicator": self.has_loading_indicator,
            "performance_tier": self.performance_tier,
        }


def classify_performance_tier(
    *,
    load_ms: int,
    dom_settled_ms: int,
    max_api_ms: int,
    failed_requests: int,
    page_error_count: int,
    has_loading_indicator: bool,
    slow_threshold_ms: int = 1500,
) -> PerformanceTier:
    """Classify runtime condition & performance tier from observed page/network metrics."""
    if failed_requests > 0 or page_error_count > 0 or max_api_ms >= slow_threshold_ms * 2:
        return "degraded"
    if (
        has_loading_indicator
        or load_ms >= slow_threshold_ms
        or max_api_ms >= slow_threshold_ms
        or dom_settled_ms >= slow_threshold_ms
    ):
        return "slow"
    if dom_settled_ms < 350 and max_api_ms < 350 and load_ms < 700:
        return "fast"
    return "normal"


def recommend_timings(
    tier: PerformanceTier,
    *,
    measured_settle_ms: int,
    max_api_ms: int,
    base_wait_ms: int = 350,
    base_timeout_ms: int = 10_000,
) -> tuple[int, int]:
    """Derive calibrated (wait_after_ms, timeout_ms) from observed step performance."""
    peak_ms = max(measured_settle_ms, max_api_ms)
    if tier == "fast":
        return max(250, min(600, base_wait_ms)), base_timeout_ms
    if tier == "normal":
        wait_ms = max(base_wait_ms, min(2_000, int(peak_ms * 1.15)))
        timeout_ms = max(base_timeout_ms, int(peak_ms * 3) + 4_000)
        return wait_ms, timeout_ms
    if tier == "slow":
        wait_ms = max(800, min(5_000, int(peak_ms * 1.35)))
        timeout_ms = max(15_000, int(peak_ms * 4) + 5_000)
        return wait_ms, timeout_ms
    # degraded
    wait_ms = max(1_200, min(6_000, int(peak_ms * 1.5)))
    timeout_ms = max(20_000, int(peak_ms * 5) + 6_000)
    return wait_ms, timeout_ms


class PageTelemetryCollector:
    """Tracks network timing, loading indicators, and console/page errors on a Playwright Page."""

    def __init__(self, page: Page, *, slow_threshold_ms: int = 1500) -> None:
        self._page = page
        self._slow_threshold_ms = slow_threshold_ms
        self._in_flight: dict[int, float] = {}
        self._max_api_ms: int = 0
        self._failed_requests: int = 0
        self._console_error_count: int = 0
        self._page_error_count: int = 0
        self._attached = False

        self._on_request = self._handle_request
        self._on_response = self._handle_response
        self._on_request_failed = self._handle_request_failed
        self._on_console = self._handle_console
        self._on_pageerror = self._handle_pageerror

    def attach(self) -> None:
        """Attach Playwright event listeners once."""
        if self._attached:
            return
        self._page.on("request", self._on_request)
        self._page.on("response", self._on_response)
        self._page.on("requestfailed", self._on_request_failed)
        self._page.on("console", self._on_console)
        self._page.on("pageerror", self._on_pageerror)
        self._attached = True

    def detach(self) -> None:
        """Detach Playwright event listeners."""
        if not self._attached:
            return
        with contextlib.suppress(Exception):
            self._page.remove_listener("request", self._on_request)
            self._page.remove_listener("response", self._on_response)
            self._page.remove_listener("requestfailed", self._on_request_failed)
            self._page.remove_listener("console", self._on_console)
            self._page.remove_listener("pageerror", self._on_pageerror)
        self._attached = False

    def reset_step_window(self) -> None:
        """Reset per-step counters before executing the next browser action."""
        self._max_api_ms = 0
        self._failed_requests = 0
        self._console_error_count = 0
        self._page_error_count = 0

    def _handle_request(self, request: Request) -> None:
        self._in_flight[id(request)] = time.monotonic()

    def _handle_response(self, response: Response) -> None:
        started = self._in_flight.pop(id(response.request), None)
        if started is not None:
            elapsed_ms = int((time.monotonic() - started) * 1000.0)
            if elapsed_ms > self._max_api_ms:
                self._max_api_ms = elapsed_ms
        if response.status >= 400:
            self._failed_requests += 1

    def _handle_request_failed(self, request: Request) -> None:
        started = self._in_flight.pop(id(request), None)
        if started is not None:
            elapsed_ms = int((time.monotonic() - started) * 1000.0)
            if elapsed_ms > self._max_api_ms:
                self._max_api_ms = elapsed_ms
        self._failed_requests += 1

    def _handle_console(self, msg: ConsoleMessage) -> None:
        if msg.type == "error":
            self._console_error_count += 1

    def _handle_pageerror(self, _err: Any) -> None:
        self._page_error_count += 1

    async def _detect_loading_indicator(self) -> bool:
        return await detect_loading_indicator(self._page)

    async def _read_navigation_load_ms(self) -> int:
        script = """() => {
            const entries = performance.getEntriesByType('navigation');
            if (!entries || !entries.length) return 0;
            const nav = entries[0];
            const end = nav.domContentLoadedEventEnd || nav.loadEventEnd || nav.responseEnd || 0;
            return Math.max(0, Math.round(end));
        }"""
        with contextlib.suppress(Exception):
            val = await self._page.evaluate(script)
            if isinstance(val, (int, float)):
                return int(val)
        return 0

    async def wait_for_stable_state(
        self,
        *,
        max_wait_ms: int = 3_500,
        poll_interval_ms: int = 120,
    ) -> PageConditionSummary:
        """Wait for pending network calls and visible spinners to settle, returning telemetry summary."""
        started = time.monotonic()
        deadline = started + (max_wait_ms / 1000.0)
        has_loading = await self._detect_loading_indicator()
        had_pending = bool(self._in_flight) or has_loading

        while time.monotonic() < deadline:
            if len(self._in_flight) == 0 and not has_loading:
                break
            await asyncio.sleep(poll_interval_ms / 1000.0)
            has_loading = await self._detect_loading_indicator()

        if had_pending and time.monotonic() < deadline:
            await asyncio.sleep(min(0.16, max(0.0, deadline - time.monotonic())))
            while time.monotonic() < deadline:
                has_loading = await self._detect_loading_indicator()
                if len(self._in_flight) == 0 and not has_loading:
                    break
                await asyncio.sleep(poll_interval_ms / 1000.0)

        dom_settled_ms = int((time.monotonic() - started) * 1000.0)
        load_ms = await self._read_navigation_load_ms()
        tier = classify_performance_tier(
            load_ms=load_ms,
            dom_settled_ms=dom_settled_ms,
            max_api_ms=self._max_api_ms,
            failed_requests=self._failed_requests,
            page_error_count=self._page_error_count,
            has_loading_indicator=has_loading,
            slow_threshold_ms=self._slow_threshold_ms,
        )
        rec_wait, rec_timeout = recommend_timings(
            tier,
            measured_settle_ms=dom_settled_ms,
            max_api_ms=self._max_api_ms,
        )
        return PageConditionSummary(
            url=self._page.url,
            load_ms=load_ms,
            dom_settled_ms=dom_settled_ms,
            max_api_ms=self._max_api_ms,
            in_flight_requests=len(self._in_flight),
            failed_requests=self._failed_requests,
            console_error_count=self._console_error_count,
            page_error_count=self._page_error_count,
            has_loading_indicator=has_loading,
            performance_tier=tier,
            recommended_wait_ms=rec_wait,
            recommended_timeout_ms=rec_timeout,
        )
