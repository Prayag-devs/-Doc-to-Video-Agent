"""Read-only Whole-App Discovery service for mapping routes, UI summaries, and baseline performance."""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import Sequence
from typing import Any
from urllib.parse import urljoin, urlparse

from pydantic import BaseModel, Field

from app.core.allowlist import is_domain_allowed, validate_url_allowed
from app.core.logging import get_logger
from app.services.browser import BrowserService
from app.services.telemetry import PageTelemetryCollector, PerformanceTier

logger = get_logger("app_discovery")

_DESTRUCTIVE_LINK_TERMS = (
    "logout",
    "log-out",
    "log_out",
    "signout",
    "sign-out",
    "delete",
    "destroy",
    "remove",
    "reset",
    "purge",
    "danger",
    "checkout",
    "pay",
    "purchase",
    "unsubscribe",
)


class DiscoveredRoute(BaseModel):
    """Single discovered route inside the target application."""

    url: str
    path: str
    title: str = ""
    nav_label: str = ""
    load_ms: int = 0
    dom_settled_ms: int = 0
    performance_tier: PerformanceTier = "normal"
    interactive_summary: list[str] = Field(default_factory=list)
    has_forms: bool = False
    has_tables: bool = False
    requires_auth_redirect: bool = False


class AppDiscoveryMap(BaseModel):
    """Structured overview of routes and performance gathered across an app."""

    base_url: str
    routes: list[DiscoveredRoute] = Field(default_factory=list)
    avg_load_ms: int = 0
    overall_performance_tier: PerformanceTier = "normal"
    notes: list[str] = Field(default_factory=list)

    def to_prompt_summary(self) -> str:
        """Render compact route/condition summary for complex planner prompts."""
        lines = [
            f"Discovered App Base URL: {self.base_url}",
            f"Average Page Load: {self.avg_load_ms}ms (overall performance: {self.overall_performance_tier})",
            "Discovered Routes:",
        ]
        for idx, route in enumerate(self.routes, start=1):
            flags: list[str] = []
            if route.has_forms:
                flags.append("has_forms")
            if route.has_tables:
                flags.append("has_tables")
            if route.requires_auth_redirect:
                flags.append("auth_redirect")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            elements = ", ".join(route.interactive_summary[:12])
            lines.append(
                f"{idx}. {route.path} ({route.title or route.nav_label or 'Untitled'}) "
                f"- {route.load_ms}ms ({route.performance_tier}){flag_str}"
                + (f" | elements: {elements}" if elements else "")
            )
        if self.notes:
            lines.append("Notes: " + "; ".join(self.notes))
        return "\n".join(lines)


def _is_safe_navigation_href(
    href: str,
    base_url: str,
    allowed_domains: Sequence[str],
    *,
    link_text: str = "",
) -> str | None:
    stripped = href.strip()
    if not stripped or stripped.startswith(("#", "javascript:", "mailto:", "tel:")):
        return None
    resolved = urljoin(base_url, stripped)
    parsed = urlparse(resolved)
    if parsed.scheme not in {"http", "https"}:
        return None
    if not is_domain_allowed(resolved, allowed_domains):
        return None
    lowered = f"{resolved} {link_text}".lower()
    if any(term in lowered for term in _DESTRUCTIVE_LINK_TERMS):
        return None
    # Drop fragment for canonical deduplication
    return parsed._replace(fragment="").geturl()


class AppDiscoveryService:
    """Safely crawls same-domain navigation links to build an AppDiscoveryMap."""

    def __init__(
        self,
        *,
        browser: BrowserService,
        allowed_domains: Sequence[str],
        slow_threshold_ms: int = 1500,
    ) -> None:
        self._browser = browser
        self._allowed_domains = list(allowed_domains)
        self._slow_threshold_ms = slow_threshold_ms

    async def discover(
        self,
        *,
        target_url: str,
        storage_state: dict[str, Any] | None = None,
        max_routes: int = 12,
    ) -> AppDiscoveryMap:
        """Breadth-first crawl up to `max_routes` non-destructive same-domain links."""
        entry_url = validate_url_allowed(target_url, self._allowed_domains)
        context = await self._browser.new_context(
            storage_state=storage_state  # type: ignore[arg-type]
        )
        routes: list[DiscoveredRoute] = []
        notes: list[str] = []
        visited: set[str] = set()
        queue: deque[tuple[str, str]] = deque([(entry_url, "Entry")])

        try:
            page = await context.new_page()
            await self._browser.register_popup_handlers(page)
            collector = PageTelemetryCollector(page, slow_threshold_ms=self._slow_threshold_ms)
            collector.attach()

            while queue and len(routes) < max_routes:
                url, nav_label = queue.popleft()
                canonical = urlparse(url)._replace(fragment="").geturl()
                if canonical in visited:
                    continue
                visited.add(canonical)

                collector.reset_step_window()
                try:
                    await page.goto(url, wait_until="domcontentloaded", timeout=15_000)
                except Exception as exc:
                    notes.append(f"Skipped {url}: {type(exc).__name__}")
                    continue

                summary = await collector.wait_for_stable_state(max_wait_ms=2_500)
                actual_url = page.url
                actual_canon = urlparse(actual_url)._replace(fragment="").geturl()
                visited.add(actual_canon)

                redirected_auth = (
                    actual_canon != canonical
                    and any(tok in actual_url.lower() for tok in ("login", "signin", "auth"))
                )

                title = ""
                with contextlib.suppress(Exception):
                    title = (await page.title()).strip()

                _, nodes = await self._browser.get_aria_snapshot(page)
                interactive_labels: list[str] = []
                has_forms = False
                has_tables = False
                for node in nodes:
                    if node.role in {"form", "textbox", "combobox"}:
                        has_forms = True
                    if node.role in {"table", "grid"}:
                        has_tables = True
                    if node.is_interactive and node.name:
                        label = f"{node.role}:{node.name}"
                        if label not in interactive_labels:
                            interactive_labels.append(label)

                parsed_actual = urlparse(actual_url)
                routes.append(
                    DiscoveredRoute(
                        url=actual_url,
                        path=parsed_actual.path or "/",
                        title=title,
                        nav_label=nav_label,
                        load_ms=max(summary.load_ms, summary.dom_settled_ms),
                        dom_settled_ms=summary.dom_settled_ms,
                        performance_tier=summary.performance_tier,
                        interactive_summary=interactive_labels[:20],
                        has_forms=has_forms,
                        has_tables=has_tables,
                        requires_auth_redirect=redirected_auth,
                    )
                )

                # Extract same-domain links from nav/sidebar/header/body
                raw_links: list[dict[str, str]] = []
                with contextlib.suppress(Exception):
                    raw_links = await page.evaluate(
                        """() => Array.from(document.querySelectorAll('a[href]')).slice(0, 60).map(a => ({
                            href: a.getAttribute('href') || '',
                            text: (a.innerText || a.getAttribute('aria-label') || '').trim()
                        }))"""
                    )
                for link in raw_links:
                    link_label = link.get("text", "")[:40]
                    candidate = _is_safe_navigation_href(
                        link.get("href", ""),
                        actual_url,
                        self._allowed_domains,
                        link_text=link_label,
                    )
                    if candidate and candidate not in visited:
                        queue.append((candidate, link_label))

            collector.detach()
        finally:
            await context.close()

        avg_load = (
            int(sum(r.load_ms for r in routes) / len(routes))
            if routes
            else 0
        )
        tiers = {r.performance_tier for r in routes}
        overall_tier: PerformanceTier = (
            "degraded"
            if "degraded" in tiers
            else ("slow" if "slow" in tiers else ("fast" if tiers == {"fast"} else "normal"))
        )
        return AppDiscoveryMap(
            base_url=entry_url,
            routes=routes,
            avg_load_ms=avg_load,
            overall_performance_tier=overall_tier,
            notes=notes,
        )
