"""Rule 0 spike: verify Playwright 1.65.3 aria_snapshot(mode='ai'), normalize(), and screencast."""

from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path

from playwright.async_api import async_playwright

FIXTURE_HTML = """<!doctype html>
<html>
<head><title>Rule 0 Spike</title></head>
<body>
  <main>
    <h1>Profile</h1>
    <form aria-label="Profile Form">
      <label for="email">Email</label>
      <input id="email" type="email" placeholder="you@example.com" />
      <label for="pw">Password</label>
      <input id="pw" type="password" />
      <button type="submit">Save Changes</button>
    </form>
  </main>
</body>
</html>
"""


async def run_spike() -> None:
    """Capture ai aria_snapshot, normalize refs, and verify 1080p screencast."""
    with tempfile.TemporaryDirectory() as tmp:
        out_video = Path(tmp) / "spike.webm"
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(viewport={"width": 1920, "height": 1080})
            page = await context.new_page()
            await page.set_content(FIXTURE_HTML)

            snap = await page.aria_snapshot(mode="ai")
            print("--- ARIA SNAPSHOT (ai) ---")
            print(snap)

            refs = re.findall(r"\[ref=([^\]]+)\]", snap)
            for ref in refs:
                norm = await page.get_by_ref(ref).normalize()
                print(f"{ref} -> {str(norm)}")

            await page.screencast.start(
                path=out_video,
                size={"width": 1920, "height": 1080},
                fps=30,
            )
            await page.screencast.show_actions(cursor="pointer", position="top-right", duration=400)
            await page.screencast.show_chapter("Profile Update", description="Testing screencast", duration=300)
            await page.get_by_label("Email").fill("user@example.com")
            await page.screencast.stop()
            print(f"Video created: {out_video.exists()} ({out_video.stat().st_size} bytes)")
            await context.close()
            await browser.close()


if __name__ == "__main__":
    asyncio.run(run_spike())
