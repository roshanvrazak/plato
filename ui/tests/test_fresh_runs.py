from __future__ import annotations

import glob
import json
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

from ui.main import create_app
from ui.settings import Settings

PASSPHRASE = "presenter-fresh-passphrase"
KEY_A = "plato-initial-secret-key-a"
KEY_B = "plato-initial-secret-key-b"
PROVISION_TOKEN = "plato-fresh-provision-token"


@dataclass
class ProvRecordedRequest:
    path: str
    headers: dict[str, str]
    body: dict[str, Any] | None


class ProvisioningFakeGateway:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[ProvRecordedRequest] = []
        self.provision_calls: list[dict[str, Any]] = []
        self.chat_calls: list[dict[str, Any]] = []
        self.key_labels: dict[str, str] = {
            KEY_A: "initial-A",
            KEY_B: "initial-B",
        }
        self.all_provisioned_keys: list[str] = []
        self.counter = 0
        self.last_minted_key: str | None = None

        # Failure injection
        self.fail_role_once: dict[str, tuple[int, str]] = {}
        self.fail_role_always: dict[str, tuple[int, str]] = {}
        self.bad_payload_role_once: str | None = None

        # Deterministic concurrency gates
        self.chat_entered = threading.Event()
        self.chat_release = threading.Event()
        self.chat_release.set()

        self.provision_entered = threading.Event()
        self.provision_release = threading.Event()
        self.provision_release.set()

        gw = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send(self, status: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/v1/usage/summary":
                    self._send(404, {"detail": "not found"})
                    return
                self._send(
                    200,
                    {
                        "tenant_id": "tenant-fresh",
                        "tenant_name": "demo-fresh",
                        "window": "europe_london_day",
                        "day_start_utc": "2026-01-15T00:00:00+00:00",
                        "currency": "GBP_pence",
                        "spent_today_pence": "0.0000",
                        "daily_budget_pence": "100.0000",
                        "request_count": 0,
                        "simulated_request_count": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "latest_request_id": None,
                        "has_simulated_usage": False,
                        "pricing_note": "Simulated local spend only; zero provider billing.",
                    },
                )

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    parsed = json.loads(raw.decode("utf-8")) if raw else None
                except json.JSONDecodeError:
                    parsed = None
                headers = {k.lower(): v for k, v in self.headers.items()}

                with gw.lock:
                    gw.requests.append(ProvRecordedRequest(path=self.path, headers=headers, body=parsed))

                if self.path == "/internal/demo/tenants":
                    token = headers.get("x-demo-provision-token", "")
                    if token != PROVISION_TOKEN:
                        self._send(401, {"detail": "Invalid demo provision token"})
                        return

                    role = parsed.get("role") if isinstance(parsed, dict) else ""
                    run_id = parsed.get("run_id") if isinstance(parsed, dict) else ""

                    gw.provision_entered.set()
                    gw.provision_release.wait(timeout=10.0)

                    with gw.lock:
                        gw.provision_calls.append({"role": role, "run_id": run_id, "token": token})
                        if gw.bad_payload_role_once == role:
                            gw.bad_payload_role_once = None
                            self._send(201, {"role": role, "run_id": run_id})
                            return
                        if role in gw.fail_role_once:
                            code, msg = gw.fail_role_once.pop(role)
                            if gw.last_minted_key:
                                msg = f"{msg} (leaked={gw.last_minted_key})"
                            self._send(code, {"detail": msg})
                            return
                        if role in gw.fail_role_always:
                            code, msg = gw.fail_role_always[role]
                            if gw.last_minted_key:
                                msg = f"{msg} (leaked={gw.last_minted_key})"
                            self._send(code, {"detail": msg})
                            return

                        gw.counter += 1
                        seq = gw.counter
                        tid = f"tid-{run_id}-{role}-{seq}"
                        name = f"demo-{run_id}-{role.lower()}-{seq:04x}"
                        api_key = f"plato_prov_{run_id}_{role}_{seq}"
                        label = f"prov-{run_id}-{role}-{seq}"
                        gw.key_labels[api_key] = label
                        gw.all_provisioned_keys.append(api_key)
                        gw.last_minted_key = api_key

                    self._send(
                        201,
                        {
                            "tenant_id": tid,
                            "name": name,
                            "role": role,
                            "run_id": run_id,
                            "api_key": api_key,
                            "allowed_models": ["local-llama3"] if role == "A" else ["local-llama3", "local-llama3-simulated"],
                            "daily_budget_pence": "100.0000" if role == "A" else "0.3500",
                            "req_capacity": 20,
                            "token_capacity": 450 if role == "A" else 10000,
                        },
                    )
                    return

                if self.path == "/v1/chat/completions":
                    api_key = headers.get("x-api-key", "")
                    model = parsed.get("model") if isinstance(parsed, dict) else "unknown"
                    with gw.lock:
                        label = gw.key_labels.get(api_key, "unknown")
                        gw.chat_calls.append({"api_key": api_key, "label": label, "model": model})
                    gw.chat_entered.set()
                    gw.chat_release.wait(timeout=10.0)
                    self._send(
                        200,
                        {
                            "id": f"chatcmpl-{label}",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": f"Reply from {label} using {model}",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                        },
                        extra_headers={
                            "X-Request-Id": f"req-{label}",
                            "X-Trace-Id": f"trace-{label}",
                        },
                    )
                    return

                self._send(404, {"detail": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self.chat_release.set()
        self.provision_release.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def prov_gateway():
    gw = ProvisioningFakeGateway()
    gw.start()
    try:
        yield gw
    finally:
        gw.stop()


def make_settings(gateway_url: str, *, provision_token: str | None = PROVISION_TOKEN) -> Settings:
    return Settings(
        _env_file=None,
        gateway_url=gateway_url,
        demo_passphrase=PASSPHRASE,
        demo_tenant_a_key=KEY_A,
        demo_tenant_b_key=KEY_B,
        demo_provision_token=provision_token,
        cookie_secure=False,
    )


def assert_no_leaks(text: str, prov_gateway: ProvisioningFakeGateway) -> None:
    secrets_to_check = [KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE, *prov_gateway.all_provisioned_keys]
    for s in secrets_to_check:
        assert s not in text, f"Secret leaked: {s[:12]}..."


def test_fresh_run_requires_auth_same_origin_and_provision_token(prov_gateway: ProvisioningFakeGateway):
    app = create_app(make_settings(prov_gateway.url, provision_token=None))
    with TestClient(app) as client:
        assert client.post("/api/runs/fresh").status_code == 401

        login = client.post("/api/login", json={"passphrase": PASSPHRASE})
        assert login.status_code == 200

        cross = client.post("/api/runs/fresh", headers={"Origin": "https://evil.example"})
        assert cross.status_code == 403

        unconf = client.post("/api/runs/fresh")
        assert unconf.status_code == 503
        assert_no_leaks(unconf.text, prov_gateway)

        # Previous run remains intact and usable (not stuck in reset_in_progress).
        st = client.get("/api/session").json()
        assert st["run_id"] == "run-1"
        assert st["run_number"] == 1
        assert st["busy"] is False
        assert st["reset_in_progress"] is False
        chat = client.post("/api/chat", json={"tenant": "A", "run_id": "run-1", "prompt": "Still works"})
        assert chat.status_code == 200
        assert "initial-A" in chat.json()["content"]


def test_fresh_run_swaps_pair_atomically_and_rejects_old_run(prov_gateway: ProvisioningFakeGateway):
    app = create_app(make_settings(prov_gateway.url))
    with TestClient(app) as client:
        login = client.post("/api/login", json={"passphrase": PASSPHRASE})
        assert login.status_code == 200
        assert login.json()["run_id"] == "run-1"

        # Switch to Tenant B and chat under run-1.
        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200
        old_chat = client.post("/api/chat", json={"tenant": "B", "run_id": "run-1", "prompt": "Old run"})
        assert old_chat.status_code == 200
        assert "initial-B" in old_chat.json()["content"]

        # Start fresh run -> swaps A and B atomically to run-2, active tenant resets to A.
        fresh = client.post("/api/runs/fresh")
        assert fresh.status_code == 200
        assert_no_leaks(fresh.text, prov_gateway)
        data = fresh.json()
        assert data["authenticated"] is True
        assert data["run_id"] == "run-2"
        assert data["run_number"] == 2
        assert data["active_tenant"] == "A"
        assert data["busy"] is False
        assert data["reset_in_progress"] is False

        assert len(prov_gateway.provision_calls) == 2
        assert prov_gateway.provision_calls[0] == {"role": "A", "run_id": "run-2", "token": PROVISION_TOKEN}
        assert prov_gateway.provision_calls[1] == {"role": "B", "run_id": "run-2", "token": PROVISION_TOKEN}

        # Stale run-1 requests are rejected without contacting gateway.
        calls_before = len(prov_gateway.chat_calls)
        stale = client.post("/api/chat", json={"tenant": "A", "run_id": "run-1", "prompt": "Stale"})
        assert stale.status_code == 409
        assert len(prov_gateway.chat_calls) == calls_before

        # New run-2 requests use the NEWLY provisioned keys.
        new_a = client.post("/api/chat", json={"tenant": "A", "run_id": "run-2", "prompt": "New A"})
        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200
        new_b = client.post("/api/chat", json={"tenant": "B", "run_id": "run-2", "prompt": "New B"})
        assert new_a.status_code == 200
        assert new_b.status_code == 200
        assert_no_leaks(new_a.text, prov_gateway)
        assert_no_leaks(new_b.text, prov_gateway)

        new_key_a, new_key_b = prov_gateway.all_provisioned_keys
        assert new_key_a != KEY_A
        assert new_key_b != KEY_B
        assert prov_gateway.chat_calls[-2]["api_key"] == new_key_a
        assert prov_gateway.chat_calls[-1]["api_key"] == new_key_b
        assert "prov-run-2-A-" in new_a.json()["content"]
        assert "prov-run-2-B-" in new_b.json()["content"]


def test_fresh_run_partial_failure_keeps_previous_run_and_permits_retry(prov_gateway: ProvisioningFakeGateway):
    app = create_app(make_settings(prov_gateway.url))
    with TestClient(app) as client:
        assert client.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200
        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200

        # Tenant A succeeds (201), Tenant B fails (500) echoing Tenant A's new key.
        prov_gateway.fail_role_once["B"] = (500, "simulated Tenant B failure")
        failed = client.post("/api/runs/fresh")
        assert failed.status_code == 502
        assert_no_leaks(failed.text, prov_gateway)
        assert len(prov_gateway.all_provisioned_keys) == 1
        aborted_key_a = prov_gateway.all_provisioned_keys[0]
        assert aborted_key_a not in failed.text

        # Previous run-1 and active tenant B stay intact and usable.
        st = client.get("/api/session").json()
        assert st["run_id"] == "run-1"
        assert st["run_number"] == 1
        assert st["active_tenant"] == "B"
        assert st["busy"] is False
        assert st["reset_in_progress"] is False

        still_b = client.post("/api/chat", json={"tenant": "B", "run_id": "run-1", "prompt": "Still B"})
        assert client.post("/api/tenant", json={"tenant": "A"}).status_code == 200
        still_a = client.post("/api/chat", json={"tenant": "A", "run_id": "run-1", "prompt": "Still A"})
        assert still_a.status_code == 200
        assert still_b.status_code == 200
        assert prov_gateway.chat_calls[-2]["api_key"] == KEY_B
        assert prov_gateway.chat_calls[-1]["api_key"] == KEY_A

        # Retry succeeds and activates a fresh pair distinct from the aborted Tenant A key.
        retried = client.post("/api/runs/fresh")
        assert retried.status_code == 200
        assert_no_leaks(retried.text, prov_gateway)
        assert retried.json()["run_id"] == "run-2"
        assert retried.json()["run_number"] == 2
        assert retried.json()["active_tenant"] == "A"

        new_chat_a = client.post("/api/chat", json={"tenant": "A", "run_id": "run-2", "prompt": "Retry A"})
        assert new_chat_a.status_code == 200
        assert prov_gateway.chat_calls[-1]["api_key"] != KEY_A
        assert prov_gateway.chat_calls[-1]["api_key"] != aborted_key_a


def test_fresh_run_rejects_bad_provision_payload(prov_gateway: ProvisioningFakeGateway):
    app = create_app(make_settings(prov_gateway.url))
    with TestClient(app) as client:
        assert client.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200
        prov_gateway.bad_payload_role_once = "B"
        failed = client.post("/api/runs/fresh")
        assert failed.status_code == 502
        assert_no_leaks(failed.text, prov_gateway)
        st = client.get("/api/session").json()
        assert st["run_id"] == "run-1"
        assert st["reset_in_progress"] is False


def test_fresh_run_rejects_during_active_chat_and_concurrent_reset(prov_gateway: ProvisioningFakeGateway):
    app = create_app(make_settings(prov_gateway.url))
    with TestClient(app) as client:
        assert client.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200

        # 1) Active chat blocks reset with 409.
        prov_gateway.chat_entered.clear()
        prov_gateway.chat_release.clear()
        chat_result: dict[str, int] = {}

        def do_chat() -> None:
            r = client.post("/api/chat", json={"tenant": "A", "run_id": "run-1", "prompt": "Slow chat"})
            chat_result["status"] = r.status_code

        t_chat = threading.Thread(target=do_chat)
        t_chat.start()
        try:
            assert prov_gateway.chat_entered.wait(timeout=5.0)
            busy_reset = client.post("/api/runs/fresh")
            assert busy_reset.status_code == 409
        finally:
            prov_gateway.chat_release.set()
            t_chat.join(timeout=5.0)
        assert chat_result["status"] == 200

        # 2) Active reset blocks concurrent reset, tenant switch, and chat with 409.
        prov_gateway.provision_entered.clear()
        prov_gateway.provision_release.clear()
        reset_result: dict[str, Any] = {}

        def do_reset() -> None:
            r = client.post("/api/runs/fresh")
            reset_result["status"] = r.status_code
            reset_result["body"] = r.json()

        t_reset = threading.Thread(target=do_reset)
        t_reset.start()
        try:
            assert prov_gateway.provision_entered.wait(timeout=5.0)
            assert client.post("/api/runs/fresh").status_code == 409
            assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 409
            assert client.post("/api/chat", json={"tenant": "A", "run_id": "run-1", "prompt": "Blocked"}).status_code == 409
        finally:
            prov_gateway.provision_release.set()
            t_reset.join(timeout=5.0)
        assert reset_result["status"] == 200
        assert reset_result["body"]["run_id"] == "run-2"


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


def _assert_no_browser_leaks(page, prov_gateway: ProvisioningFakeGateway) -> None:
    html = page.evaluate("() => document.documentElement.outerHTML")
    local_dump = page.evaluate("() => JSON.stringify(Object.entries(window.localStorage))")
    session_dump = page.evaluate("() => JSON.stringify(Object.entries(window.sessionStorage))")
    cookie_dump = repr(page.context.cookies())
    for secret in (KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE, *prov_gateway.all_provisioned_keys):
        assert secret not in html, f"Secret leaked in DOM: {secret[:12]}"
        assert secret not in local_dump, f"Secret leaked in localStorage: {secret[:12]}"
        assert secret not in session_dump, f"Secret leaked in sessionStorage: {secret[:12]}"
        assert secret not in cookie_dump, f"Secret leaked in cookies: {secret[:12]}"


@pytest.fixture
def live_prov_ui(prov_gateway: ProvisioningFakeGateway):
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "GATEWAY_URL": prov_gateway.url,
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


def test_browser_fresh_run_success_clears_old_results_and_swaps_keys(
    live_prov_ui: str,
    prov_gateway: ProvisioningFakeGateway,
):
    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_context().new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(live_prov_ui, wait_until="networkidle")
            page.fill("#passphrase-input", PASSPHRASE)
            page.click("#login-btn")
            page.locator("#workspace-view").wait_for(state="visible")

            # Run chat on Tenant A and Tenant B in Run #1.
            page.fill("#prompt-input", "Run 1 prompt A")
            page.click("#run-chat-btn")
            page.locator("#chat-result .result-output").filter(has_text="initial-A").wait_for(state="visible")

            page.click('button[data-tenant="B"]')
            page.locator("#position").filter(has_text="Tenant B").wait_for(state="visible")
            page.fill("#prompt-input", "Run 1 prompt B")
            page.click("#run-chat-btn")
            page.locator("#chat-result .result-output").filter(has_text="initial-B").wait_for(state="visible")

            # Navigate away to Step 04 so we also confirm reset returns to Step 01.
            page.click('button[data-step="3"]')
            assert page.locator("#active-title").inner_text() == "Evidence"

            # Click Start fresh run.
            page.click("#fresh-run-btn")
            page.locator("#run-badge").filter(has_text="Demo Run #2").wait_for(state="visible")
            page.locator("#run-notice").filter(has_text="Demo Run #2").wait_for(state="visible")

            assert page.locator("#active-title").inner_text() == "Chat"
            assert "TENANT A" in page.locator("#position").inner_text().upper()
            body_text = page.locator("body").inner_text()
            assert "initial-A" not in body_text
            assert "initial-B" not in body_text
            assert "req-initial-A" not in body_text
            assert "req-initial-B" not in body_text

            # New chats use the newly provisioned keys for BOTH A and B.
            page.click("#run-chat-btn")
            page.locator("#chat-result .result-output").filter(has_text="prov-run-2-A-").wait_for(state="visible")
            page.click('button[data-tenant="B"]')
            page.locator("#position").filter(has_text="Tenant B").wait_for(state="visible")
            page.click("#run-chat-btn")
            page.locator("#chat-result .result-output").filter(has_text="prov-run-2-B-").wait_for(state="visible")

            new_key_a, new_key_b = prov_gateway.all_provisioned_keys
            assert prov_gateway.chat_calls[-2]["api_key"] == new_key_a
            assert prov_gateway.chat_calls[-1]["api_key"] == new_key_b

            _assert_no_browser_leaks(page, prov_gateway)
            assert not console_errors, f"Console/page errors: {console_errors}"
        finally:
            browser.close()


def test_browser_fresh_run_partial_failure_and_retry(
    live_prov_ui: str,
    prov_gateway: ProvisioningFakeGateway,
):
    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_context().new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(live_prov_ui, wait_until="networkidle")
            page.fill("#passphrase-input", PASSPHRASE)
            page.click("#login-btn")
            page.locator("#workspace-view").wait_for(state="visible")

            page.click('button[data-tenant="B"]')
            page.locator("#position").filter(has_text="Tenant B").wait_for(state="visible")
            page.click("#run-chat-btn")
            page.locator("#chat-result .result-output").filter(has_text="initial-B").wait_for(state="visible")

            # Fail Tenant B provisioning once after Tenant A succeeds.
            prov_gateway.fail_role_once["B"] = (500, "Tenant B provisioning exploded")
            page.click("#fresh-run-btn")
            page.locator("#run-notice.error").wait_for(state="visible")

            # Previous run, tenant B, and old results remain intact.
            assert "Demo Run #1" in page.locator("#run-badge").inner_text()
            assert "TENANT B" in page.locator("#position").inner_text().upper()
            assert "initial-B" in page.locator("#chat-result").inner_text()
            assert "previous run is still active" in page.locator("#run-notice").inner_text().lower()
            assert not page.locator("#fresh-run-btn").is_disabled()
            assert len(prov_gateway.all_provisioned_keys) == 1
            aborted_key_a = prov_gateway.all_provisioned_keys[0]
            _assert_no_browser_leaks(page, prov_gateway)

            # Retry succeeds and switches to Run #2 / Tenant A with fresh credentials.
            page.click("#fresh-run-btn")
            page.locator("#run-badge").filter(has_text="Demo Run #2").wait_for(state="visible")
            assert "TENANT A" in page.locator("#position").inner_text().upper()
            assert "initial-B" not in page.locator("#workspace-view").inner_text()

            page.click("#run-chat-btn")
            page.locator("#chat-result .result-output").filter(has_text="prov-run-2-A-").wait_for(state="visible")
            assert prov_gateway.chat_calls[-1]["api_key"] != KEY_A
            assert prov_gateway.chat_calls[-1]["api_key"] != aborted_key_a

            _assert_no_browser_leaks(page, prov_gateway)
            unexpected = [
                msg for msg in console_errors
                if "status of 502 (Bad Gateway)" not in msg
            ]
            assert not unexpected, f"Unexpected console/page errors: {unexpected}"
        finally:
            browser.close()


def test_browser_concurrent_reset_guard_during_chat_and_reset(
    live_prov_ui: str,
    prov_gateway: ProvisioningFakeGateway,
):
    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_context().new_page()
            console_errors: list[str] = []
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(live_prov_ui, wait_until="networkidle")
            page.fill("#passphrase-input", PASSPHRASE)
            page.click("#login-btn")
            page.locator("#workspace-view").wait_for(state="visible")

            # 1) During an active chat request, Start fresh run is disabled and server returns 409.
            prov_gateway.chat_entered.clear()
            prov_gateway.chat_release.clear()
            try:
                page.click("#run-chat-btn")
                assert prov_gateway.chat_entered.wait(timeout=5.0)
                assert page.locator("#fresh-run-btn").is_disabled()
                status_during_chat = page.evaluate(
                    "async () => (await fetch('/api/runs/fresh', {method: 'POST', credentials: 'same-origin'})).status"
                )
                assert status_during_chat == 409
            finally:
                prov_gateway.chat_release.set()

            page.locator("#chat-result .result-output").filter(has_text="initial-A").wait_for(state="visible")
            assert not page.locator("#fresh-run-btn").is_disabled()

            # 2) During an active reset, Start fresh run is disabled and a concurrent POST returns 409.
            prov_gateway.provision_entered.clear()
            prov_gateway.provision_release.clear()
            try:
                page.click("#fresh-run-btn")
                assert prov_gateway.provision_entered.wait(timeout=5.0)
                assert page.locator("#fresh-run-btn").is_disabled()
                assert "Preparing" in page.locator("#fresh-run-btn").inner_text()
                assert page.locator('button[data-tenant="B"]').is_disabled()
                assert page.locator("#run-chat-btn").is_disabled()
                status_during_reset = page.evaluate(
                    "async () => (await fetch('/api/runs/fresh', {method: 'POST', credentials: 'same-origin'})).status"
                )
                assert status_during_reset == 409
            finally:
                prov_gateway.provision_release.set()

            page.locator("#run-badge").filter(has_text="Demo Run #2").wait_for(state="visible")
            assert not page.locator("#fresh-run-btn").is_disabled()
            assert not page.locator('button[data-tenant="B"]').is_disabled()
            assert not page.locator("#run-chat-btn").is_disabled()

            _assert_no_browser_leaks(page, prov_gateway)
            assert not console_errors, f"Page errors: {console_errors}"
        finally:
            browser.close()
