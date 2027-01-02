from __future__ import annotations

import glob
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

from ui.main import create_app
from ui.settings import Settings

PASSPHRASE = "evidence-passphrase"
KEY_A = "plato-evidence-secret-a"
KEY_B = "plato-evidence-secret-b"
PROVISION_TOKEN = "plato-evidence-provision-token"


class EvidenceFakeGateway:
    """Controlled fake gateway supporting chat, SSE streaming, provisioning, and usage summary."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.usage_by_key: dict[str, dict[str, Any]] = {}
        self.usage_override: dict[str, tuple[int, dict[str, Any] | str]] = {}
        self.usage_delay_by_key: dict[str, float] = {}
        self.usage_entered_by_key: dict[str, threading.Event] = {}
        self.usage_release_by_key: dict[str, threading.Event] = {}
        self.usage_calls: list[dict[str, str]] = []
        self.omit_trace_headers = False
        self.stream_usage_increment: tuple[int, int, str] | None = None
        self.provision_counter = 0
        self.run_key_to_role: dict[str, str] = {KEY_A: "A", KEY_B: "B"}

        self.reset_usage(KEY_A, "tenant-a", "demo-a", "100.0000")
        self.reset_usage(KEY_B, "tenant-b", "demo-b", "0.3500")

        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, obj: dict[str, Any], headers: dict[str, str] | None = None) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def _send_text(self, code: int, text: str) -> None:
                raw = text.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/v1/usage/summary":
                    self._send_json(404, {"detail": "not found"})
                    return

                api_key = self.headers.get("X-API-Key", "")
                with outer.lock:
                    outer.usage_calls.append({"path": self.path, "api_key": api_key})
                    entered = outer.usage_entered_by_key.get(api_key)
                    release = outer.usage_release_by_key.get(api_key)
                    delay = outer.usage_delay_by_key.get(api_key, 0.0)
                    override = outer.usage_override.get(api_key)
                    summary = dict(outer.usage_by_key.get(api_key, {})) if api_key in outer.usage_by_key else None

                if entered is not None:
                    entered.set()
                if release is not None:
                    release.wait(timeout=10.0)
                if delay > 0:
                    time.sleep(delay)

                if override is not None:
                    code, payload = override
                    if isinstance(payload, dict):
                        self._send_json(code, payload)
                    else:
                        self._send_text(code, payload)
                    return

                if summary is None:
                    self._send_json(401, {"detail": "Invalid API key"})
                    return

                self._send_json(200, summary)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                body = json.loads(raw.decode("utf-8") or "{}")
                api_key = self.headers.get("X-API-Key", "")

                if self.path == "/internal/demo/tenants":
                    if self.headers.get("X-Demo-Provision-Token") != PROVISION_TOKEN:
                        self._send_json(401, {"detail": "Invalid token"})
                        return
                    role = body.get("role", "A")
                    run_id = body.get("run_id", "run-2")
                    with outer.lock:
                        outer.provision_counter += 1
                        new_key = f"plato-run-key-{role.lower()}-{outer.provision_counter}"
                        tid = f"tenant-{role.lower()}-{outer.provision_counter}"
                        name = f"demo-{role.lower()}-{run_id}"
                        budget = "100.0000" if role == "A" else "0.3500"
                        outer.run_key_to_role[new_key] = role
                        outer.reset_usage(new_key, tid, name, budget)
                    self._send_json(
                        201,
                        {
                            "tenant_id": tid,
                            "name": name,
                            "role": role,
                            "run_id": run_id,
                            "api_key": new_key,
                        },
                    )
                    return

                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"detail": "not found"})
                    return

                role = outer.run_key_to_role.get(api_key, "?")
                model = body.get("model", "local-llama3")
                req_id = f"req-ev-{role}-1"
                trace_id = f"1111222233334444555566667777880{role if role in ('A', 'B') else '0'}"
                headers = {} if outer.omit_trace_headers else {
                    "X-Request-Id": req_id,
                    "X-Trace-Id": trace_id,
                }

                if not body.get("stream"):
                    self._send_json(
                        200,
                        {
                            "id": f"chatcmpl-{role}",
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": f"Reply for {role}"},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                        },
                        headers=headers,
                    )
                    return

                stream_headers = {
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    **headers,
                }
                self.send_response(200)
                for k, v in stream_headers.items():
                    self.send_header(k, v)
                self.end_headers()

                def send_evt(obj: dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                send_evt({
                    "id": "c1",
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": "Streamed "}, "finish_reason": None}],
                })
                send_evt({
                    "id": "c1",
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": "reply"}, "finish_reason": "stop"}],
                })

                with outer.lock:
                    inc = outer.stream_usage_increment
                    if inc is not None and api_key in outer.usage_by_key:
                        in_tok, out_tok, cost_str = inc
                        u = outer.usage_by_key[api_key]
                        u["request_count"] += 1
                        if model == "local-llama3-simulated":
                            u["simulated_request_count"] += 1
                            u["has_simulated_usage"] = True
                        u["input_tokens"] += in_tok
                        u["output_tokens"] += out_tok
                        u["spent_today_pence"] = cost_str
                        u["latest_request_id"] = None if outer.omit_trace_headers else req_id

                send_evt({
                    "id": "c1",
                    "model": model,
                    "choices": [],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def reset_usage(self, api_key: str, tenant_id: str, tenant_name: str, budget_pence: str) -> None:
        self.usage_by_key[api_key] = {
            "tenant_id": tenant_id,
            "tenant_name": tenant_name,
            "window": "europe_london_day",
            "day_start_utc": "2026-01-15T00:00:00+00:00",
            "currency": "GBP_pence",
            "spent_today_pence": "0.0000",
            "daily_budget_pence": budget_pence,
            "request_count": 0,
            "simulated_request_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "latest_request_id": None,
            "has_simulated_usage": False,
            "pricing_note": "Simulated local spend only; zero provider billing.",
        }

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _make_settings(gateway_url: str, **extra: Any) -> Settings:
    return Settings(
        gateway_url=gateway_url,
        demo_passphrase=PASSPHRASE,
        demo_tenant_a_key=KEY_A,
        demo_tenant_b_key=KEY_B,
        demo_provision_token=PROVISION_TOKEN,
        cookie_secure=False,
        **extra,
    )


def test_evidence_spend_auth_and_mismatch_guards():
    gw = EvidenceFakeGateway()
    gw.start()
    try:
        app = create_app(_make_settings(gw.url))
        with TestClient(app) as client:
            assert client.get("/api/evidence/spend?tenant=A&run_id=run-1").status_code == 401

            login = client.post("/api/login", json={"passphrase": PASSPHRASE})
            assert login.status_code == 200
            assert len(gw.usage_calls) == 0

            # Tenant mismatch -> 409, no upstream call
            wrong_tenant = client.get("/api/evidence/spend?tenant=B&run_id=run-1")
            assert wrong_tenant.status_code == 409
            assert wrong_tenant.json()["status"] == "unavailable"
            assert len(gw.usage_calls) == 0

            # Run mismatch -> 409, no upstream call
            wrong_run = client.get("/api/evidence/spend?tenant=A&run_id=run-99")
            assert wrong_run.status_code == 409
            assert wrong_run.json()["status"] == "unavailable"
            assert len(gw.usage_calls) == 0
    finally:
        gw.stop()


def test_evidence_spend_verified_zero_and_recorded_spend_and_redaction():
    gw = EvidenceFakeGateway()
    gw.start()
    try:
        app = create_app(_make_settings(gw.url))
        with TestClient(app) as client:
            assert client.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200

            # Tenant A returns verified zero
            resp_a = client.get("/api/evidence/spend?tenant=A&run_id=run-1")
            assert resp_a.status_code == 200
            data_a = resp_a.json()
            assert KEY_A not in resp_a.text and KEY_B not in resp_a.text
            assert data_a["ok"] is True
            assert data_a["status"] == "available"
            assert data_a["tenant"] == "A"
            assert data_a["run_id"] == "run-1"
            assert data_a["spent_today_pence"] == "0.0000"
            assert data_a["daily_budget_pence"] == "100.0000"
            assert data_a["request_count"] == 0
            assert data_a["simulated_request_count"] == 0
            assert data_a["input_tokens"] == 0
            assert data_a["output_tokens"] == 0
            assert data_a["latest_request_id"] is None
            assert data_a["has_simulated_usage"] is False

            # Switch to Tenant B with recorded spend and secret embedded in pricing_note
            gw.usage_by_key[KEY_B].update({
                "spent_today_pence": "0.1234",
                "request_count": 2,
                "simulated_request_count": 2,
                "input_tokens": 60,
                "output_tokens": 31,
                "latest_request_id": "req-b-latest-42",
                "has_simulated_usage": True,
                "pricing_note": f"Simulated only (leak={KEY_B})",
            })
            assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200

            resp_b = client.get("/api/evidence/spend?tenant=B&run_id=run-1")
            assert resp_b.status_code == 200
            data_b = resp_b.json()
            assert KEY_B not in resp_b.text
            assert "[REDACTED]" in data_b["pricing_note"]
            assert data_b["ok"] is True
            assert data_b["status"] == "available"
            assert data_b["tenant"] == "B"
            assert data_b["spent_today_pence"] == "0.1234"
            assert data_b["daily_budget_pence"] == "0.3500"
            assert data_b["request_count"] == 2
            assert data_b["simulated_request_count"] == 2
            assert data_b["input_tokens"] == 60
            assert data_b["output_tokens"] == 31
            assert data_b["latest_request_id"] == "req-b-latest-42"
            assert data_b["has_simulated_usage"] is True
    finally:
        gw.stop()


def test_evidence_spend_unavailable_on_error_bad_payload_or_unreachable():
    gw = EvidenceFakeGateway()
    gw.start()
    try:
        app = create_app(_make_settings(gw.url))
        with TestClient(app) as client:
            assert client.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200

            # Upstream 500
            gw.usage_override[KEY_A] = (500, {"detail": f"db error {KEY_A}"})
            r500 = client.get("/api/evidence/spend?tenant=A&run_id=run-1")
            assert r500.status_code == 502
            body500 = r500.json()
            assert KEY_A not in r500.text
            assert body500["ok"] is False
            assert body500["status"] == "unavailable"
            assert body500["status_code"] == 500
            assert "spent_today_pence" not in body500

            # Upstream 401 should NOT return 401 to browser (avoids false session logout)
            gw.usage_override[KEY_A] = (401, {"detail": "Invalid API key"})
            r401 = client.get("/api/evidence/spend?tenant=A&run_id=run-1")
            assert r401.status_code == 502
            assert r401.json()["status"] == "unavailable"

            # Upstream 200 missing spent_today_pence
            gw.usage_override[KEY_A] = (200, {"request_count": 0})
            rmiss = client.get("/api/evidence/spend?tenant=A&run_id=run-1")
            assert rmiss.status_code == 502
            assert rmiss.json()["status"] == "unavailable"

            # Upstream 200 non-numeric spent_today_pence
            gw.usage_override[KEY_A] = (200, {"spent_today_pence": "not-a-number"})
            rbad = client.get("/api/evidence/spend?tenant=A&run_id=run-1")
            assert rbad.status_code == 502
            assert rbad.json()["status"] == "unavailable"
    finally:
        gw.stop()

    # Unreachable gateway
    unreachable_app = create_app(_make_settings("http://127.0.0.1:1"))
    with TestClient(unreachable_app) as client:
        assert client.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200
        down = client.get("/api/evidence/spend?tenant=A&run_id=run-1")
        assert down.status_code == 502
        body = down.json()
        assert body["ok"] is False
        assert body["status"] == "unavailable"
        assert body["error"] == "Gateway unavailable"
        assert "spent_today_pence" not in body


def test_evidence_spend_rejects_response_if_tenant_switched_mid_flight():
    gw = EvidenceFakeGateway()
    entered = threading.Event()
    release = threading.Event()
    gw.usage_entered_by_key[KEY_A] = entered
    gw.usage_release_by_key[KEY_A] = release
    gw.start()
    try:
        app = create_app(_make_settings(gw.url))
        with TestClient(app) as client:
            assert client.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200

            result: dict[str, Any] = {}

            def fetch_a() -> None:
                result["resp"] = client.get("/api/evidence/spend?tenant=A&run_id=run-1")

            t = threading.Thread(target=fetch_a)
            t.start()
            assert entered.wait(timeout=5.0)
            assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200
            release.set()
            t.join(timeout=5.0)

            resp = result["resp"]
            assert resp.status_code == 409
            assert resp.json()["status"] == "unavailable"
    finally:
        release.set()
        gw.stop()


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


def _assert_no_secrets(page) -> None:
    html = page.evaluate("() => document.documentElement.outerHTML")
    ls = page.evaluate("() => JSON.stringify(Object.entries(window.localStorage))")
    ss = page.evaluate("() => JSON.stringify(Object.entries(window.sessionStorage))")
    cookies = repr(page.context.cookies())
    for secret in (KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE):
        assert secret not in html
        assert secret not in ls
        assert secret not in ss
        assert secret not in cookies


def _start_ui_server(gateway_url: str, **extra_env: str):
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "GATEWAY_URL": gateway_url,
        "DEMO_PASSPHRASE": PASSPHRASE,
        "DEMO_TENANT_A_KEY": KEY_A,
        "DEMO_TENANT_B_KEY": KEY_B,
        "DEMO_PROVISION_TOKEN": PROVISION_TOKEN,
        "COOKIE_SECURE": "false",
        **extra_env,
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "ui.main:app", "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_ready(base_url)
    return proc, base_url


def _stop_ui_server(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def test_browser_spend_states_pending_zero_unavailable_stream_and_links():
    gw = EvidenceFakeGateway()
    entered_a = threading.Event()
    release_a = threading.Event()
    gw.usage_entered_by_key[KEY_A] = entered_a
    gw.usage_release_by_key[KEY_A] = release_a
    gw.stream_usage_increment = (40, 20, "0.0800")
    gw.start()
    proc, ui_url = _start_ui_server(
        gw.url,
        GRAFANA_URL="https://grafana.internal.example/d/plato",
        TEMPO_URL="https://tempo.internal.example/explore",
    )
    try:
        with sync_playwright() as p:
            browser = _launch_chromium(p)
            try:
                page = browser.new_page()
                console_errors: list[str] = []
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda exc: console_errors.append(str(exc)))

                page.goto(ui_url, wait_until="networkidle")
                page.fill("#passphrase-input", PASSPHRASE)
                page.click("#login-btn")
                page.locator("#workspace-view").wait_for(state="visible")

                # 1. Pending state while initial spend read is in flight.
                assert entered_a.wait(timeout=5.0)
                pending_el = page.locator("#evidence-sidebar .spend-pending")
                pending_el.wait_for(state="visible")
                assert "Pending" in pending_el.inner_text()
                assert "0.0000p" not in page.locator("#evidence-sidebar").inner_text()

                # 2. Release -> verified zero state.
                release_a.set()
                zero_el = page.locator("#evidence-sidebar .spend-zero")
                zero_el.wait_for(state="visible")
                sidebar_text = page.locator("#evidence-sidebar").inner_text()
                assert "0.0000p" in sidebar_text
                assert "Verified zero" in sidebar_text
                assert "Europe/London day" in sidebar_text
                assert "simulated spend only" in sidebar_text.lower()

                # Private telemetry links + separate auth warning present.
                assert "Grafana (authenticated)" in sidebar_text
                assert "Tempo (authenticated)" in sidebar_text
                assert "separate authenticated private access" in sidebar_text.lower()
                assert "anonymous admin" in sidebar_text.lower()

                # Clear hold gates before switching to Tenant B and streaming.
                with gw.lock:
                    gw.usage_entered_by_key.clear()
                    gw.usage_release_by_key.clear()

                page.click('button[data-tenant="B"]')
                page.locator("#position").filter(has_text="Tenant B").wait_for(state="visible")
                page.locator("#evidence-sidebar .spend-zero").wait_for(state="visible")

                # Run streaming chat on Tenant B -> spend refreshes from gateway summary after completion.
                page.click("#run-stream-chat-btn")
                page.locator("#chat-result .status").filter(has_text="Stream complete").wait_for(state="visible")
                recorded_el = page.locator("#evidence-sidebar .spend-recorded")
                recorded_el.wait_for(state="visible")
                sidebar_b = page.locator("#evidence-sidebar").inner_text()
                assert "0.0800p" in sidebar_b
                assert "req-ev-B-1" in sidebar_b
                assert "1111222233334444555566667777880B" in sidebar_b

                # Navigate to Step 04 Evidence and inspect full breakdown table.
                page.click('button[data-step="3"]')
                page.locator("#active-title").filter(has_text="Evidence").wait_for(state="visible")
                page.locator("#active-panel .spend-recorded").wait_for(state="visible")
                panel_text = page.locator("#active-panel").inner_text()
                assert "0.0800p" in panel_text
                assert "0.3500p" in panel_text
                assert "2026-01-15T00:00:00+00:00" in panel_text
                assert "req-ev-B-1" in panel_text
                assert "1111222233334444555566667777880B" in panel_text
                assert "40" in panel_text
                assert "20" in panel_text
                assert "separate authenticated private access" in panel_text.lower()
                assert page.locator("#refresh-evidence-btn").is_visible()

                # 3. Gateway failure -> Unavailable (distinct from zero).
                with gw.lock:
                    gw.usage_override[KEY_B] = (500, {"detail": "summary down"})
                page.click("#refresh-evidence-btn")
                unavail_el = page.locator("#evidence-sidebar .spend-unavailable")
                unavail_el.wait_for(state="visible")
                assert "Unavailable" in unavail_el.inner_text()
                assert "0.0000p" not in page.locator("#evidence-sidebar").inner_text()
                assert "Verified zero" not in page.locator("#evidence-sidebar").inner_text()
                panel_unavail = page.locator("#active-panel .spend-unavailable")
                panel_unavail.wait_for(state="visible")
                assert "Not a verified zero" in page.locator("#active-panel").inner_text()

                _assert_no_secrets(page)
                unexpected = [e for e in console_errors if "502 (Bad Gateway)" not in e]
                assert not unexpected, f"Unexpected console/page errors: {unexpected}"
            finally:
                browser.close()
    finally:
        release_a.set()
        _stop_ui_server(proc)
        gw.stop()


def test_browser_delayed_tenant_and_run_reads_never_overwrite_new_view():
    gw = EvidenceFakeGateway()
    entered_a = threading.Event()
    release_a = threading.Event()
    gw.usage_entered_by_key[KEY_A] = entered_a
    gw.usage_release_by_key[KEY_A] = release_a
    gw.usage_by_key[KEY_A]["spent_today_pence"] = "9.9999"
    gw.usage_by_key[KEY_B]["spent_today_pence"] = "0.2222"
    gw.start()
    proc, ui_url = _start_ui_server(gw.url)
    try:
        with sync_playwright() as p:
            browser = _launch_chromium(p)
            try:
                page = browser.new_page()
                console_errors: list[str] = []
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda exc: console_errors.append(str(exc)))

                page.goto(ui_url, wait_until="networkidle")
                page.fill("#passphrase-input", PASSPHRASE)
                page.click("#login-btn")
                page.locator("#workspace-view").wait_for(state="visible")

                # Tenant A read is held in flight returning 9.9999p.
                assert entered_a.wait(timeout=5.0)
                page.click('button[data-tenant="B"]')
                page.locator("#evidence-sidebar .spend-recorded").filter(has_text="0.2222p").wait_for(state="visible")

                # Release Tenant A's delayed read -> MUST NOT overwrite Tenant B's view.
                release_a.set()
                page.wait_for_timeout(300)
                assert "0.2222p" in page.locator("#evidence-sidebar").inner_text()
                assert "9.9999p" not in page.locator("#evidence-sidebar").inner_text()

                page.click('button[data-step="3"]')
                page.locator("#active-panel .spend-recorded").filter(has_text="0.2222p").wait_for(state="visible")
                assert "9.9999p" not in page.locator("#active-panel").inner_text()

                # Now hold a Run 1 Tenant B refresh returning 7.7777p, then start fresh Run 2.
                entered_b = threading.Event()
                release_b = threading.Event()
                with gw.lock:
                    gw.usage_by_key[KEY_B]["spent_today_pence"] = "7.7777"
                    gw.usage_entered_by_key.clear()
                    gw.usage_release_by_key.clear()
                    gw.usage_entered_by_key[KEY_B] = entered_b
                    gw.usage_release_by_key[KEY_B] = release_b

                page.click("#refresh-evidence-btn")
                assert entered_b.wait(timeout=5.0)

                page.click("#fresh-run-btn")
                page.locator("#run-badge").filter(has_text="Demo Run #2").wait_for(state="visible")
                page.locator("#evidence-sidebar .spend-zero").wait_for(state="visible")

                # Release Run 1 delayed read -> MUST NOT overwrite Run 2's view.
                release_b.set()
                page.wait_for_timeout(300)
                sidebar_run2 = page.locator("#evidence-sidebar").inner_text()
                assert "0.0000p" in sidebar_run2
                assert "7.7777p" not in sidebar_run2

                _assert_no_secrets(page)
                # Expected 409 when Run 1's delayed read finishes after tenant/run switch is fine.
                unexpected = [e for e in console_errors if "409 (Conflict)" not in e]
                assert not unexpected, f"Unexpected console/page errors: {unexpected}"
            finally:
                browser.close()
    finally:
        release_a.set()
        _stop_ui_server(proc)
        gw.stop()


def test_browser_omits_missing_ids_and_unconfigured_telemetry_links():
    gw = EvidenceFakeGateway()
    gw.omit_trace_headers = True
    gw.start()
    proc, ui_url = _start_ui_server(gw.url)
    try:
        with sync_playwright() as p:
            browser = _launch_chromium(p)
            try:
                page = browser.new_page()
                console_errors: list[str] = []
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda exc: console_errors.append(str(exc)))

                page.goto(ui_url, wait_until="networkidle")
                page.fill("#passphrase-input", PASSPHRASE)
                page.click("#login-btn")
                page.locator("#evidence-sidebar .spend-zero").wait_for(state="visible")

                page.click("#run-chat-btn")
                page.locator("#chat-result .result-output").filter(has_text="Reply for A").wait_for(state="visible")

                sidebar = page.locator("#evidence-sidebar").inner_text()
                assert "Request ID" not in sidebar
                assert "Trace ID" not in sidebar
                assert "Grafana" not in sidebar
                assert "Tempo" not in sidebar
                assert "anonymous admin" not in sidebar.lower()

                page.click('button[data-step="3"]')
                page.locator("#active-title").filter(has_text="Evidence").wait_for(state="visible")
                page.locator("#active-panel .spend-zero").wait_for(state="visible")
                panel = page.locator("#active-panel").inner_text()
                assert "Request ID" not in panel
                assert "Trace ID" not in panel
                assert "Latest recorded request ID" not in panel
                assert "Grafana" not in panel
                assert "Tempo" not in panel

                _assert_no_secrets(page)
                assert not console_errors, f"Console/page errors: {console_errors}"
            finally:
                browser.close()
    finally:
        _stop_ui_server(proc)
        gw.stop()
