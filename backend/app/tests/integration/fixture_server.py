"""Local static/interactive fixture HTTP server for deterministic integration tests and offline demo."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

_STYLE = """
<style>
  body { font-family: system-ui, sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; }
  header { display: flex; justify-content: space-between; align-items: center; padding-bottom: 16px; border-bottom: 1px solid #cbd5e1; margin-bottom: 24px; }
  nav a { margin-right: 16px; color: #2563eb; text-decoration: none; font-weight: 600; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px; margin-bottom: 16px; max-width: 680px; }
  label { display: block; margin-top: 12px; font-weight: 600; }
  input, select { width: 100%; padding: 8px 10px; margin-top: 4px; border: 1px solid #94a3b8; border-radius: 6px; box-sizing: border-box; }
  button { margin-top: 14px; padding: 9px 16px; border-radius: 6px; border: 0; background: #2563eb; color: #fff; font-weight: 600; cursor: pointer; }
  button.secondary { background: #475569; }
  button.danger { background: #dc2626; }
  .banner { position: fixed; bottom: 20px; right: 20px; background: #1e293b; color: #fff; padding: 16px; border-radius: 10px; box-shadow: 0 8px 24px rgba(0,0,0,0.2); z-index: 50; }
  .modal-backdrop { position: fixed; inset: 0; background: rgba(15, 23, 42, 0.55); display: flex; align-items: center; justify-content: center; z-index: 60; }
  .modal { background: #fff; padding: 24px; border-radius: 10px; width: 380px; }
  .hidden { display: none; }
  .status { margin-top: 12px; padding: 10px; background: #ecfdf5; border: 1px solid #10b981; border-radius: 6px; color: #065f46; }
</style>
"""

_COOKIE_SCRIPT = """
<script>
  function initCookieBanner() {
    if (!localStorage.getItem('cookie_accepted')) {
      const el = document.getElementById('cookie-banner');
      if (el) el.classList.remove('hidden');
    }
  }
  function acceptCookies() {
    localStorage.setItem('cookie_accepted', '1');
    const el = document.getElementById('cookie-banner');
    if (el) el.classList.add('hidden');
  }
  window.addEventListener('DOMContentLoaded', initCookieBanner);
</script>
"""


def _render_login_html() -> str:
    return f"""<!doctype html>
<html>
<head><title>Fixture App - Sign In</title>{_STYLE}</head>
<body>
  <main class="card">
    <h1>Sign In</h1>
    <form aria-label="Login Form" onsubmit="event.preventDefault(); document.cookie='fixture_session=ok; path=/'; localStorage.setItem('fixture_user', document.getElementById('username').value); window.location.href='/dashboard';">
      <label for="username">Username</label>
      <input id="username" name="username" type="text" placeholder="alice@example.com" required />
      <label for="password">Password</label>
      <input id="password" name="password" type="password" required />
      <button type="submit">Sign In</button>
    </form>
  </main>
</body>
</html>"""


def _render_dashboard_html(renamed_mode: bool = False) -> str:
    save_label = "Apply Preferences" if renamed_mode else "Save Settings"
    return f"""<!doctype html>
<html>
<head><title>Fixture App - Dashboard</title>{_STYLE}{_COOKIE_SCRIPT}</head>
<body>
  <header>
    <strong>Acme Workspace</strong>
    <nav aria-label="Primary Navigation">
      <a href="/dashboard">Dashboard</a>
      <a href="/settings{'?renamed=1' if renamed_mode else ''}">Settings</a>
      <a href="/danger">Danger Zone</a>
    </nav>
  </header>
  <main>
    <h1>Workspace Dashboard</h1>
    <section class="card" aria-label="Create Project Section">
      <h2>Create Project</h2>
      <form aria-label="Create Project Form" onsubmit="event.preventDefault(); const n=document.getElementById('proj-name').value; const e=document.getElementById('proj-env').value; const out=document.getElementById('proj-status'); out.textContent='Created project: ' + n + ' (' + e + ')'; out.classList.remove('hidden');">
        <label for="proj-name">Project Name</label>
        <input id="proj-name" type="text" placeholder="Apollo Launch" />
        <label for="proj-env">Environment</label>
        <select id="proj-env">
          <option value="staging">Staging</option>
          <option value="production">Production</option>
        </select>
        <button type="submit">Create Project</button>
      </form>
      <div id="proj-status" class="status hidden"></div>
    </section>

    <section class="card" aria-label="Slow Metrics Section">
      <h2>Async Metrics</h2>
      <button type="button" onclick="setTimeout(() => {{ const m=document.getElementById('metrics-out'); m.textContent='Metrics Ready: 99.8% uptime'; m.classList.remove('hidden'); }}, 350);">Load Metrics</button>
      <div id="metrics-out" class="status hidden"></div>
    </section>

    <section class="card" aria-label="Modal Actions">
      <h2>Quick Modal</h2>
      <button type="button" class="secondary" onclick="document.getElementById('welcome-modal').classList.remove('hidden');">Open Modal</button>
      <button type="button" onclick="document.getElementById('quick-msg').textContent='Primary {save_label}';">{save_label}</button>
      <div id="quick-msg"></div>
    </section>
  </main>

  <div id="welcome-modal" role="dialog" aria-label="Welcome Modal" class="modal-backdrop hidden">
    <div class="modal">
      <h3>Confirm Action</h3>
      <p>Ready to proceed with workspace configuration?</p>
      <button type="button" onclick="document.getElementById('welcome-modal').classList.add('hidden'); document.getElementById('quick-msg').textContent='Modal confirmed';">Confirm Modal</button>
    </div>
  </div>

  <div id="cookie-banner" role="dialog" aria-label="Cookie Banner" data-testid="cookie-banner" class="banner hidden">
    <p>This app uses essential cookies.</p>
    <button type="button" onclick="acceptCookies()">Accept All</button>
  </div>
</body>
</html>"""


def _render_settings_html(renamed: bool = False) -> str:
    btn_text = "Apply Preferences" if renamed else "Save Settings"
    return f"""<!doctype html>
<html>
<head><title>Fixture App - Settings</title>{_STYLE}{_COOKIE_SCRIPT}</head>
<body>
  <header>
    <strong>Acme Workspace</strong>
    <nav aria-label="Primary Navigation">
      <a href="/dashboard">Dashboard</a>
      <a href="/settings">Settings</a>
    </nav>
  </header>
  <main class="card">
    <h1>Workspace Settings</h1>
    <form aria-label="Settings Form" onsubmit="event.preventDefault(); const out=document.getElementById('settings-saved'); out.textContent='Settings saved for ' + document.getElementById('display-name').value; out.classList.remove('hidden');">
      <label for="display-name">Display Name</label>
      <input id="display-name" type="text" placeholder="Acme Corp" />
      <label for="api-secret">API Secret</label>
      <input id="api-secret" type="password" value="secret-already-set" />
      <button type="submit">{btn_text}</button>
    </form>
    <div id="settings-saved" class="status hidden"></div>
  </main>
</body>
</html>"""


def _render_captcha_html() -> str:
    return f"""<!doctype html>
<html>
<head><title>Security Check</title>{_STYLE}</head>
<body>
  <main class="card">
    <h1>Verify you are human</h1>
    <p>Please complete the CAPTCHA challenge to continue.</p>
    <label for="captcha-input">CAPTCHA Code</label>
    <input id="captcha-input" type="text" placeholder="Enter CAPTCHA code" />
    <button type="button">Verify</button>
  </main>
</body>
</html>"""


def _render_danger_html() -> str:
    return f"""<!doctype html>
<html>
<head><title>Danger Zone</title>{_STYLE}</head>
<body>
  <main class="card">
    <h1>Danger Zone</h1>
    <button type="button" class="danger" onclick="document.getElementById('danger-out').textContent='Account deleted';">Delete Account</button>
    <div id="danger-out"></div>
  </main>
</body>
</html>"""


@dataclass
class FixtureServerHandle:
    """Running fixture server metadata."""

    base_url: str
    server: ThreadingHTTPServer
    renamed_settings: bool = False

    def set_renamed_settings(self, enabled: bool) -> None:
        """Toggle renamed button mode on `/settings` for repair/retake tests."""
        self.renamed_settings = enabled


@contextmanager
def run_fixture_server(*, require_auth_for_dashboard: bool = False) -> Iterator[FixtureServerHandle]:
    """Start a local multi-page HTTP fixture site on an ephemeral localhost port."""

    state: dict[str, bool] = {"renamed": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            cookie_hdr = self.headers.get("Cookie", "")

            if parsed.path in {"/", "/login"}:
                self._send_html(_render_login_html())
                return
            if parsed.path == "/dashboard":
                if require_auth_for_dashboard and "fixture_session=ok" not in cookie_hdr:
                    self.send_response(302)
                    self.send_header("Location", "/login")
                    self.end_headers()
                    return
                self._send_html(_render_dashboard_html(renamed_mode=state["renamed"]))
                return
            if parsed.path == "/settings":
                renamed = state["renamed"] or qs.get("renamed", ["0"])[0] == "1"
                self._send_html(_render_settings_html(renamed=renamed))
                return
            if parsed.path == "/captcha":
                self._send_html(_render_captcha_html())
                return
            if parsed.path == "/danger":
                self._send_html(_render_danger_html())
                return

            self.send_response(404)
            self.end_headers()

        def _send_html(self, html: str) -> None:
            encoded = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    class _Handle(FixtureServerHandle):
        def set_renamed_settings(self, enabled: bool) -> None:
            self.renamed_settings = enabled
            state["renamed"] = enabled

    handle = _Handle(base_url=f"http://127.0.0.1:{port}", server=httpd)
    try:
        yield handle
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)
