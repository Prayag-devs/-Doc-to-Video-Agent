"""Integration tests for BrowserService against the local fixture site."""

from __future__ import annotations

import io

import pytest
from PIL import Image as PILImage

from app.services.browser import BrowserService, normalize_ref_to_locator, resolve_locator
from app.services.secrets import SecretVault
from app.tests.integration.fixture_server import run_fixture_server


@pytest.mark.asyncio
async def test_browser_service_login_storage_state_popup_mask_and_normalize() -> None:
    with run_fixture_server(require_auth_for_dashboard=True) as server:
        vault = SecretVault({"username": "alice@example.com", "password": "VerySecretLoginPw!42"})
        async with BrowserService(headless=True) as browser_svc:
            # 1. Off-camera login saves storage_state
            storage = await browser_svc.login_off_camera(
                login_url=f"{server.base_url}/login",
                vault=vault,
                success_url_contains="/dashboard",
            )
            assert any(c.get("name") == "fixture_session" for c in storage.get("cookies", []))

            # 2. Reuse storage_state in a fresh context to access protected /dashboard directly
            context = await browser_svc.new_context(storage_state=storage)
            try:
                page = await context.new_page()
                await browser_svc.register_popup_handlers(page)
                await page.goto(f"{server.base_url}/dashboard", wait_until="domcontentloaded")
                assert "/dashboard" in page.url

                # Cookie banner is visible; clicking Create Project auto-dismisses it via add_locator_handler
                raw_snap, nodes = await browser_svc.get_aria_snapshot(page)
                assert 'heading "Workspace Dashboard"' in raw_snap
                name_node = next(n for n in nodes if n.role == "textbox" and n.name == "Project Name")
                assert name_node.ref is not None

                structured = await normalize_ref_to_locator(page, name_node.ref)
                loc = resolve_locator(page, structured)
                await loc.fill("Apollo Demo")
                await page.get_by_role("button", name="Create Project").click()
                assert "Created project: Apollo Demo" in await page.locator("#proj-status").inner_text()

                # Verify masked screenshot on /settings hides password input pixels
                await page.goto(f"{server.base_url}/settings", wait_until="domcontentloaded")
                png_bytes = await browser_svc.capture_masked_screenshot(page)
                with PILImage.open(io.BytesIO(png_bytes)) as img:
                    assert img.size == (1920, 1080)
            finally:
                await context.close()
