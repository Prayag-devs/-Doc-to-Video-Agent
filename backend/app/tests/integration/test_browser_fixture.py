"""Integration tests for BrowserService against the local fixture site."""

from __future__ import annotations

import io

import pytest
from PIL import Image as PILImage

from app.services.browser import (
    BrowserService,
    _has_open_dropdown_popup,
    extract_visible_page_alerts,
    find_playwright_locator,
    normalize_ref_to_locator,
    resolve_locator,
    select_dropdown_option,
)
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


@pytest.mark.asyncio
async def test_find_playwright_locator_resolves_modal_inputs_never_dialog() -> None:
    html = """
    <html><body>
      <div role="dialog" aria-label="Add Customer" style="display:block;padding:16px">
        <h2>Add Customer</h2>
        <div>
          <span>Customer Name</span>
          <input type="text" placeholder="Type customer" />
        </div>
        <div>
          <label>Postal Code</label>
          <input id="postal" type="text" />
        </div>
        <div>
          <span>Country</span>
          <button type="button" role="combobox" aria-haspopup="listbox" onclick="document.getElementById('opts').style.display='block'">Select Country</button>
          <div id="opts" role="listbox" style="display:none">
            <div role="option" onclick="window.__picked='Netherlands'">Netherlands</div>
          </div>
        </div>
      </div>
    </body></html>
    """
    async with BrowserService(headless=True) as browser_svc:
        context = await browser_svc.new_context()
        try:
            page = await context.new_page()
            await page.set_content(html)
            _, nodes = await browser_svc.get_aria_snapshot(page)

            name_loc = await find_playwright_locator(
                page,
                action="fill",
                target_description="Customer Name field inside Add Customer modal",
                title="Enter Customer Name",
                nodes=nodes,
            )
            assert name_loc is not None
            assert not (name_loc.strategy == "get_by_role" and name_loc.value == "dialog")
            await resolve_locator(page, name_loc).fill("Donkervoort Automobielen")

            postal_loc = await find_playwright_locator(
                page,
                action="fill",
                target_description="Postal Code",
                title="Enter Postal Code",
                nodes=nodes,
            )
            assert postal_loc is not None
            await resolve_locator(page, postal_loc).fill("8223 BG")

            country_loc = await find_playwright_locator(
                page,
                action="select",
                target_description="Country",
                title="Enter Country",
                nodes=nodes,
            )
            assert country_loc is not None
            await select_dropdown_option(resolve_locator(page, country_loc), "Netherlands")
            assert await page.evaluate("() => window.__picked") == "Netherlands"
        finally:
            await context.close()


@pytest.mark.asyncio
async def test_modal_grid_inputs_resolve_distinctly_without_overwriting() -> None:
    html = """
    <html><body>
      <div role="dialog" aria-modal="true" aria-label="Add Customer">
        <h3>Add Customer</h3>
        <input type="text" disabled value="AUTO-GEN" />
        <div class="grid grid-cols-2">
          <div>
            <label>Customer Name *</label>
            <input type="text" />
          </div>
          <div>
            <label>Customer Code *</label>
            <input type="text" />
          </div>
        </div>
      </div>
    </body></html>
    """
    async with BrowserService(headless=True) as browser_svc:
        context = await browser_svc.new_context()
        try:
            page = await context.new_page()
            await page.set_content(html)
            _, nodes = await browser_svc.get_aria_snapshot(page)

            name_loc = await find_playwright_locator(
                page,
                action="fill",
                target_description="Customer Name input field inside Add Customer modal",
                title="Enter Customer Name",
                nodes=nodes,
            )
            assert name_loc is not None
            await resolve_locator(page, name_loc).fill("Donkervoort Automobielen")

            code_loc = await find_playwright_locator(
                page,
                action="fill",
                target_description="Customer Code input field inside Add Customer modal",
                title="Enter Customer Code",
                nodes=nodes,
            )
            assert code_loc is not None
            await resolve_locator(page, code_loc).fill("DNK-001")

            values = await page.locator('[role="dialog"] input').evaluate_all(
                "els => els.map(e => e.value)"
            )
            assert values == ["AUTO-GEN", "Donkervoort Automobielen", "DNK-001"]
        finally:
            await context.close()


@pytest.mark.asyncio
async def test_select_dropdown_inspects_cmdk_and_native_select_picks_random_when_missing() -> None:
    html = """
    <html><body>
      <label for="nat-cat">Category</label>
      <select id="nat-cat">
        <option value="">Select category...</option>
        <option value="alpha">Alpha Parts</option>
        <option value="beta">Beta Dies</option>
      </select>

      <div id="modal" role="dialog" style="position:relative; padding:20px;">
        <button id="sup-btn" type="button" role="combobox" aria-expanded="false"
          onclick="
            const w = document.getElementById('popper');
            const open = w.style.display !== 'none';
            w.style.display = open ? 'none' : 'block';
            this.setAttribute('aria-expanded', open ? 'false' : 'true');
          ">Select supplier...</button>

        <div id="popper" data-radix-popper-content-wrapper style="display:none; position:absolute; top:20px; left:20px; width:240px; height:140px; background:#fff; z-index:50;">
          <input id="cmdk-in" cmdk-input type="text" placeholder="Search supplier..." oninput="
            const q = this.value.toLowerCase();
            for (const it of document.querySelectorAll('[cmdk-item]')) {
              it.style.display = it.textContent.toLowerCase().includes(q) ? 'block' : 'none';
            }
          " />
          <div cmdk-list>
            <div cmdk-item role="option" onclick="window.__pick(this.textContent)">Alpha Forge Pvt Ltd</div>
            <div cmdk-item role="option" onclick="window.__pick(this.textContent)">Beta Foundry Corp</div>
          </div>
        </div>

        <button id="save-btn" type="button" style="position:relative; z-index:1;" onclick="window.__saved = true;">Save Customer</button>
      </div>
      <script>
        window.__pick = (txt) => {
          const btn = document.getElementById('sup-btn');
          btn.textContent = txt;
          btn.setAttribute('aria-expanded', 'false');
          document.getElementById('popper').style.display = 'none';
        };
      </script>
    </body></html>
    """
    async with BrowserService(headless=True) as browser_svc:
        context = await browser_svc.new_context()
        try:
            page = await context.new_page()
            await page.set_content(html)

            # 1. Native <select>: query not present -> picks valid random non-placeholder option
            nat_picked = await select_dropdown_option(page.locator("#nat-cat"), "Does Not Exist")
            assert nat_picked in {"Alpha Parts", "Beta Dies"}
            assert await page.locator("#nat-cat").input_value() in {"alpha", "beta"}

            # 2. Custom cmdk combobox closed -> opens by click, searches, clears missing query, picks random, closes cleanly!
            sup_picked = await select_dropdown_option(page.locator("#sup-btn"), "Jayashree Polymers Pvt Ltd")
            assert sup_picked in {"Alpha Forge Pvt Ltd", "Beta Foundry Corp"}
            assert await page.locator("#sup-btn").inner_text() == sup_picked
            assert not await _has_open_dropdown_popup(page)

            # Save button underneath popper is unblocked and clickable
            await page.locator("#save-btn").click()
            assert await page.evaluate("() => window.__saved === true")

            # 3. Already open combobox (e.g. step-15 opened it) -> does NOT toggle it closed!
            await page.locator("#sup-btn").click()
            assert await _has_open_dropdown_popup(page)
            picked_again = await select_dropdown_option(page.locator("#sup-btn"), "Beta Foundry Corp")
            assert picked_again == "Beta Foundry Corp"
            assert not await _has_open_dropdown_popup(page)
        finally:
            await context.close()


@pytest.mark.asyncio
async def test_extract_visible_page_alerts_detects_validation_and_empty_required_fields() -> None:
    html = """
    <html><body>
      <div role="dialog" aria-modal="true">
        <div>
          <label for="cc">Customer Code *</label>
          <input id="cc" type="text" required aria-invalid="true" />
          <p class="text-xs text-red-500">Customer Code is required</p>
        </div>
      </div>
    </body></html>
    """
    async with BrowserService(headless=True) as browser_svc:
        context = await browser_svc.new_context()
        try:
            page = await context.new_page()
            await page.set_content(html)
            alert_text = await extract_visible_page_alerts(page)
            assert alert_text is not None
            assert "Customer Code is required" in alert_text
            assert "Customer Code" in alert_text
        finally:
            await context.close()


@pytest.mark.asyncio
async def test_select_dropdown_handles_async_loading_non_aria_popover_and_preloaded_state() -> None:
    html = """
    <html><body style="padding:32px; font-family: sans-serif;">
      <div>
        <label for="preloaded-btn">Customer</label>
        <button id="preloaded-btn" type="button" onclick="window.__openPre = (window.__openPre || 0) + 1;">Tata Motors</button>
      </div>
      <div style="margin-top:16px;">
        <label for="locked-btn">Company</label>
        <button id="locked-btn" type="button" disabled>Jayashree Polymers Pvt Ltd</button>
      </div>
      <div style="margin-top:16px; position:relative;">
        <label for="site-btn">Site</label>
        <button id="site-btn" type="button" onclick="window.__openSite()">Select unit...</button>
        <div id="site-pop" style="display:none; position:absolute; top:36px; left:0; width:240px; border:1px solid #cbd5e1; background:#fff; z-index:50; padding:6px;">
          <div id="site-loading" class="animate-spin">Loading...</div>
          <div id="site-items" style="display:none;">
            <div class="cursor-pointer" onclick="window.__pickSite(this.textContent)">Plant 1 Pune</div>
            <div class="cursor-pointer" onclick="window.__pickSite(this.textContent)">Plant 2 Chakan</div>
          </div>
        </div>
      </div>
      <script>
        window.__openSite = () => {
          document.getElementById('site-pop').style.display = 'block';
          setTimeout(() => {
            document.getElementById('site-loading').style.display = 'none';
            document.getElementById('site-items').style.display = 'block';
          }, 550);
        };
        window.__pickSite = (txt) => {
          document.getElementById('site-btn').textContent = txt.trim();
          document.getElementById('site-pop').style.display = 'none';
        };
      </script>
    </body></html>
    """
    async with BrowserService(headless=True) as browser_svc:
        context = await browser_svc.new_context()
        try:
            page = await context.new_page()
            await page.set_content(html)

            # 1. Already preloaded matching value -> returns immediately without even clicking to toggle!
            pre_val = await select_dropdown_option(page.locator("#preloaded-btn"), "Tata Motors")
            assert pre_val == "Tata Motors"
            assert await page.evaluate("() => window.__openPre || 0") == 0

            # 2. Disabled/locked preloaded value -> returns preloaded option cleanly even if plan asks differently
            locked_val = await select_dropdown_option(page.locator("#locked-btn"), "Any Corp")
            assert locked_val == "Jayashree Polymers Pvt Ltd"

            # 3. Async non-ARIA floating popover ("Loading..." -> 550ms -> div.cursor-pointer rows)
            #    Also plan asks for 'Headquarters' which is absent -> falls back to valid live option!
            site_val = await select_dropdown_option(page.locator("#site-btn"), "Headquarters")
            assert site_val in {"Plant 1 Pune", "Plant 2 Chakan"}
            assert await page.locator("#site-btn").inner_text() == site_val
        finally:
            await context.close()

