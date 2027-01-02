from __future__ import annotations

import glob
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import sync_playwright

PASSPHRASE = "presenter-browser-passphrase"
KEY_A = "plato-browser-secret-key-a"
KEY_B = "plato-browser-secret-key-b"
PROVISION_TOKEN = "plato-browser-provision-token"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{url}/healthz", timeout=1.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"UI server did not become ready at {url}")


def _assert_no_client_secrets(page) -> None:
    html = page.evaluate("() => document.documentElement.outerHTML")
    local_dump = page.evaluate("() => JSON.stringify(Object.entries(window.localStorage))")
    session_dump = page.evaluate("() => JSON.stringify(Object.entries(window.sessionStorage))")
    cookies = page.context.cookies()
    cookie_dump = repr(cookies)
    for secret in (KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE):
        assert secret not in html, f"Secret leaked in DOM: {secret[:8]}"
        assert secret not in local_dump, f"Secret leaked in localStorage: {secret[:8]}"
        assert secret not in session_dump, f"Secret leaked in sessionStorage: {secret[:8]}"
        assert secret not in cookie_dump, f"Secret leaked in cookies: {secret[:8]}"


@pytest.fixture
def live_ui_server(fake_gateway):
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "GATEWAY_URL": fake_gateway.url,
        "DEMO_PASSPHRASE": PASSPHRASE,
        "DEMO_TENANT_A_KEY": KEY_A,
        "DEMO_TENANT_B_KEY": KEY_B,
        "DEMO_PROVISION_TOKEN": PROVISION_TOKEN,
        "COOKIE_SECURE": "false",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "ui.main:app", "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_ready(base_url)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _launch_chromium(playwright):
    candidates = [
        *sorted(
            glob.glob(str(Path.home() / ".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell")),
            reverse=True,
        ),
        *sorted(
            glob.glob(str(Path.home() / ".cache/ms-playwright/chromium-*/chrome-linux*/chrome")),
            reverse=True,
        ),
        "/usr/bin/chromium",
    ]
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return playwright.chromium.launch(headless=True, executable_path=path)
    return playwright.chromium.launch(headless=True)


def test_evidence_workspace_browser_smoke(live_ui_server, fake_gateway):
    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            ctx_a = browser.new_context()
            ctx_b = browser.new_context()
            page_a = ctx_a.new_page()
            console_errors: list[str] = []
            page_a.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page_a.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page_a.goto(live_ui_server, wait_until="networkidle")

            # Unauthenticated state shows sign-in form and blocks workspace.
            assert page_a.locator("#auth-view").is_visible()
            assert not page_a.locator("#workspace-view").is_visible()
            assert page_a.locator("#passphrase-input").is_visible()
            _assert_no_client_secrets(page_a)

            # Sign in -> Evidence workspace renders without prototype chrome.
            page_a.fill("#passphrase-input", PASSPHRASE)
            page_a.click("#login-btn")
            page_a.locator("#workspace-view").wait_for(state="visible")
            assert page_a.locator("#step-nav button").count() == 4
            assert page_a.locator("#active-panel").is_visible()
            assert page_a.locator("#evidence-sidebar").is_visible()
            page_a.locator("#evidence-sidebar .spend-zero").wait_for(state="visible")
            assert "Verified zero" in page_a.locator("#evidence-sidebar").inner_text()
            body_text = page_a.locator("body").inner_text()
            assert "Sample data only" not in body_text
            assert "Prototype layout switcher" not in body_text
            assert "Demo Run #1" in body_text

            # Run chat for Tenant A.
            page_a.fill("#prompt-input", "Browser smoke test prompt A")
            page_a.click("#run-chat-btn")
            page_a.locator("#chat-result .result-output").filter(
                has_text="Fake reply for tenant A using local-llama3"
            ).wait_for(state="visible")
            assert "req-fake-A-1" in page_a.locator("#evidence-sidebar").inner_text()
            assert "0123456789abcdef0123456789abcd0A" in page_a.locator("#evidence-sidebar").inner_text()

            # Switch to Tenant B and run chat.
            page_a.click('button[data-tenant="B"]')
            page_a.locator("#position").filter(has_text="Tenant B").wait_for(state="visible")
            page_a.fill("#prompt-input", "Browser smoke test prompt B")
            page_a.click("#run-chat-btn")
            page_a.locator("#chat-result .result-output").filter(
                has_text="Fake reply for tenant B using local-llama3-simulated"
            ).wait_for(state="visible")
            sidebar_b = page_a.locator("#evidence-sidebar").inner_text()
            assert "Simulated price" in sidebar_b
            assert "req-fake-B-1" in sidebar_b

            # Verify fake gateway received distinct keys and expected models.
            assert len(fake_gateway.state.requests) == 2
            assert fake_gateway.state.requests[0].headers["x-api-key"] == KEY_A
            assert fake_gateway.state.requests[0].body["model"] == "local-llama3"
            assert fake_gateway.state.requests[1].headers["x-api-key"] == KEY_B
            assert fake_gateway.state.requests[1].body["model"] == "local-llama3-simulated"

            # Verify step navigation works (no dead mock results).
            page_a.click('button[data-step="1"]')
            assert page_a.locator("#active-title").inner_text() == "Policies"
            page_a.click('button[data-step="2"]')
            assert page_a.locator("#active-title").inner_text() == "Retrieval"
            page_a.click('button[data-step="3"]')
            assert page_a.locator("#active-title").inner_text() == "Evidence"
            page_a.click('button[data-step="0"]')
            assert page_a.locator("#active-title").inner_text() == "Chat"

            _assert_no_client_secrets(page_a)

            # Second browser context sees session-locked notice and cannot take over.
            page_b = ctx_b.new_page()
            page_b.goto(live_ui_server, wait_until="networkidle")
            assert page_b.locator("#auth-view").is_visible()
            assert page_b.locator("#auth-locked-notice").is_visible()
            page_b.fill("#passphrase-input", PASSPHRASE)
            page_b.click("#login-btn")
            page_b.locator("#login-error").wait_for(state="visible")
            assert "active" in page_b.locator("#login-error").inner_text().lower()
            assert not page_b.locator("#workspace-view").is_visible()
            _assert_no_client_secrets(page_b)

            # Sign out from browser A, then browser B can sign in.
            page_a.click("#logout-btn")
            page_a.locator("#auth-view").wait_for(state="visible")
            page_b.fill("#passphrase-input", PASSPHRASE)
            page_b.click("#login-btn")
            page_b.locator("#workspace-view").wait_for(state="visible")
            _assert_no_client_secrets(page_b)

            assert not console_errors, f"Browser console/page errors: {console_errors}"
        finally:
            browser.close()
