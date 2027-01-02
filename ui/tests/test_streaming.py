from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import threading
import time
import os

import httpx
import pytest
from playwright.sync_api import sync_playwright

from ui.main import create_app
from ui.settings import Settings
from ui.tests.conftest import StreamScript
from ui.tests.test_browser_smoke import _launch_chromium

PASSPHRASE = "presenter-stream-passphrase"
KEY_A = "plato-stream-secret-key-a"
KEY_B = "plato-stream-secret-key-b"
PROVISION_TOKEN = "plato-stream-provision-token"


def _sse_delta(content: str) -> bytes:
    payload = {"id": "chatcmpl-stream-1", "choices": [{"index": 0, "delta": {"content": content}}]}
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _sse_done(prompt_tokens: int = 10, completion_tokens: int = 6) -> bytes:
    usage = {
        "id": "chatcmpl-stream-1",
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode("utf-8")


def _make_settings(gateway_url: str) -> Settings:
    return Settings(
        _env_file=None,
        gateway_url=gateway_url,
        demo_passphrase=PASSPHRASE,
        demo_tenant_a_key=KEY_A,
        demo_tenant_b_key=KEY_B,
        demo_provision_token=PROVISION_TOKEN,
        cookie_secure=False,
    )


def _assert_no_secrets(text: str) -> None:
    for secret in (KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE):
        assert secret not in text, f"Secret leaked: {secret[:8]}..."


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


@pytest.fixture
def live_stream_ui_server(fake_gateway):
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


def test_stream_passes_through_incrementally_before_completion(live_stream_ui_server, fake_gateway):
    gate_chunk_2 = threading.Event()
    script = StreamScript(
        chunks=[
            (_sse_delta("First "), None),
            (_sse_delta("Second"), gate_chunk_2),
            (_sse_done(), None),
        ],
        headers={
            "X-Request-Id": "req-inc-1",
            "X-Trace-Id": "trace-inc-1",
        },
    )
    fake_gateway.state.next_stream = script

    with httpx.Client(base_url=live_stream_ui_server, timeout=10.0) as client:
        login = client.post("/api/login", json={"passphrase": PASSPHRASE})
        assert login.status_code == 200
        run_id = login.json()["run_id"]

        with client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "tenant": "A",
                "run_id": run_id,
                "prompt": "Stream test",
                "api_key": "attacker-key",
                "model": "anthropic/claude-3-5-sonnet-20241022",
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            assert resp.headers.get("cache-control") == "no-cache"
            assert resp.headers.get("x-accel-buffering") == "no"
            assert resp.headers.get("x-request-id") == "req-inc-1"
            assert resp.headers.get("x-trace-id") == "trace-inc-1"
            assert resp.headers.get("x-plato-tenant") == "A"
            assert resp.headers.get("x-plato-run-id") == run_id

            lines_iter = resp.iter_lines()
            first_line = next(line for line in lines_iter if line.startswith("data:"))
            assert "First " in first_line
            # Crucially, chunk 1 arrived BEFORE gate_chunk_2 was released!
            assert not gate_chunk_2.is_set()
            assert script.chunks_sent == 1

            # Busy flag should reflect the active streaming operation.
            assert client.get("/api/session").json()["busy"] is True

            gate_chunk_2.set()
            rest = [line for line in lines_iter if line.startswith("data:")]
            combined = "\n".join([first_line, *rest])
            assert "Second" in combined
            assert "data: [DONE]" in combined
            _assert_no_secrets(combined)

        # Wait briefly for generator teardown to release active_ops.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if client.get("/api/session").json()["busy"] is False:
                break
            time.sleep(0.02)
        assert client.get("/api/session").json()["busy"] is False

    assert len(fake_gateway.state.requests) == 1
    req = fake_gateway.state.requests[0]
    assert req.path == "/v1/chat/completions"
    assert req.headers["x-api-key"] == KEY_A
    assert req.body["model"] == "local-llama3"
    assert req.body["max_tokens"] == 128
    assert req.body["stream"] is True
    assert req.body["stream_options"] == {"include_usage": True}


def test_stream_auth_tenant_run_and_reset_guards(fake_gateway):
    from fastapi.testclient import TestClient

    app = create_app(_make_settings(fake_gateway.url))
    with TestClient(app) as client:
        # Unauthenticated -> 401
        unauth = client.post(
            "/api/chat/stream",
            json={"tenant": "A", "run_id": "run-1", "prompt": "Hello"},
        )
        assert unauth.status_code == 401

        login = client.post("/api/login", json={"passphrase": PASSPHRASE})
        run_id = login.json()["run_id"]

        # Tenant mismatch -> 409 (active tenant is A)
        mismatch = client.post(
            "/api/chat/stream",
            json={"tenant": "B", "run_id": run_id, "prompt": "Wrong tenant"},
        )
        assert mismatch.status_code == 409

        # Stale run_id -> 409
        stale = client.post(
            "/api/chat/stream",
            json={"tenant": "A", "run_id": "run-stale", "prompt": "Old run"},
        )
        assert stale.status_code == 409

        # Blank prompt -> 422
        blank = client.post(
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "   "},
        )
        assert blank.status_code == 422

        # reset_in_progress -> 409
        app.state.sessions._session.reset_in_progress = True
        try:
            busy = client.post(
                "/api/chat/stream",
                json={"tenant": "A", "run_id": run_id, "prompt": "During reset"},
            )
            assert busy.status_code == 409
        finally:
            app.state.sessions._session.reset_in_progress = False

        assert len(fake_gateway.state.requests) == 0


def test_stream_preserves_prestream_429_retry_after_and_redacts_secrets(live_stream_ui_server, fake_gateway):
    with httpx.Client(base_url=live_stream_ui_server, timeout=10.0) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]

        fake_gateway.state.next_status = 429
        fake_gateway.state.next_headers = {
            "Retry-After": "42",
            "X-Request-Id": "req-stream-429",
            "X-Trace-Id": "trace-stream-429",
        }
        fake_gateway.state.next_body = {
            "error": {
                "type": "rate_limit_exceeded",
                "bucket": "tokens",
                "message": f"Token bucket exhausted for {KEY_A} and {PROVISION_TOKEN}",
            }
        }
        resp = client.post(
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "Too big"},
        )
        assert resp.status_code == 429
        assert resp.headers.get("retry-after") == "42"
        assert resp.headers.get("x-request-id") == "req-stream-429"
        assert resp.headers.get("x-trace-id") == "trace-stream-429"
        _assert_no_secrets(resp.text)
        data = resp.json()
        assert data["ok"] is False
        assert data["status_code"] == 429
        assert data["retry_after"] == "42"
        assert data["request_id"] == "req-stream-429"
        assert data["trace_id"] == "trace-stream-429"
        assert "Token bucket exhausted" in data["error"]
        assert "[REDACTED]" in data["error"]
        assert "[REDACTED]" in data["raw_detail"]
        assert client.get("/api/session").json()["busy"] is False

        # Secrets inside SSE chunks on a 200 stream are also redacted.
        fake_gateway.state.next_stream = StreamScript(
            chunks=[
                (_sse_delta(f"leak={KEY_A} tok={PROVISION_TOKEN}"), None),
                (_sse_done(), None),
            ],
        )
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "Echo secrets"},
        ) as sresp:
            assert sresp.status_code == 200
            body_text = "".join(sresp.iter_text())
            _assert_no_secrets(body_text)
            assert "[REDACTED]" in body_text


def test_stream_gateway_unreachable_returns_502_and_releases_active_ops():
    from fastapi.testclient import TestClient

    app = create_app(_make_settings("http://127.0.0.1:1"))
    with TestClient(app) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]
        resp = client.post(
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "Hello?"},
        )
        assert resp.status_code == 502
        _assert_no_secrets(resp.text)
        data = resp.json()
        assert data["ok"] is False
        assert data["error"] == "Gateway unavailable"
        assert client.get("/api/session").json()["busy"] is False


def test_stream_tenant_switch_cancels_upstream_and_releases_active_ops(live_stream_ui_server, fake_gateway):
    gate_chunk_2 = threading.Event()
    script = StreamScript(
        chunks=[
            (_sse_delta("Tenant A part 1"), None),
            (_sse_delta("Tenant A LATE"), gate_chunk_2),
            (_sse_done(), None),
        ],
    )
    fake_gateway.state.next_stream = script

    with httpx.Client(base_url=live_stream_ui_server, timeout=10.0) as client:
        login = client.post("/api/login", json={"passphrase": PASSPHRASE})
        run_id = login.json()["run_id"]

        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "Slow A stream"},
        ) as resp:
            assert resp.status_code == 200
            lines_iter = resp.iter_lines()
            first = next(line for line in lines_iter if line.startswith("data:"))
            assert "Tenant A part 1" in first

            # Switch tenant mid-stream!
            sw = client.post("/api/tenant", json={"tenant": "B"})
            assert sw.status_code == 200
            assert sw.json()["active_tenant"] == "B"

            # Upstream socket must close immediately even though gate_chunk_2 is NOT set.
            assert script.closed.wait(timeout=3.0), "Upstream stream was not cancelled on tenant switch"
            assert script.aborted is True
            assert script.chunks_sent == 1

            # Stream should end without delivering the late chunk.
            rest = "\n".join(lines_iter)
            assert "Tenant A LATE" not in rest

        # active_ops must be released promptly.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if client.get("/api/session").json()["busy"] is False:
                break
            time.sleep(0.02)
        assert client.get("/api/session").json()["busy"] is False


def test_stream_client_disconnect_cancels_upstream_and_releases_active_ops(live_stream_ui_server, fake_gateway):
    gate_chunk_2 = threading.Event()
    script = StreamScript(
        chunks=[
            (_sse_delta("Part 1"), None),
            (_sse_delta("Should never send"), gate_chunk_2),
            (_sse_done(), None),
        ],
    )
    fake_gateway.state.next_stream = script

    with httpx.Client(base_url=live_stream_ui_server, timeout=10.0) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]

        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "Disconnect test"},
        ) as resp:
            assert resp.status_code == 200
            first = next(line for line in resp.iter_lines() if line.startswith("data:"))
            assert "Part 1" in first
            # Exiting the `with` block closes the client TCP socket abruptly.

        assert script.closed.wait(timeout=3.0), "Upstream stream was not cancelled on client disconnect"
        assert script.aborted is True
        assert script.chunks_sent == 1

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if client.get("/api/session").json()["busy"] is False:
                break
            time.sleep(0.02)
        assert client.get("/api/session").json()["busy"] is False


def test_stream_logout_cancels_active_stream(live_stream_ui_server, fake_gateway):
    gate_chunk_2 = threading.Event()
    script = StreamScript(
        chunks=[
            (_sse_delta("Before logout"), None),
            (_sse_delta("After logout"), gate_chunk_2),
            (_sse_done(), None),
        ],
    )
    fake_gateway.state.next_stream = script

    with httpx.Client(base_url=live_stream_ui_server, timeout=10.0) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]

        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "Logout test"},
        ) as resp:
            assert resp.status_code == 200
            first = next(line for line in resp.iter_lines() if line.startswith("data:"))
            assert "Before logout" in first

            out = client.post("/api/logout")
            assert out.status_code == 200
            assert out.json()["authenticated"] is False

            assert script.closed.wait(timeout=3.0), "Upstream stream was not cancelled on logout"
            assert script.aborted is True
            assert script.chunks_sent == 1


def test_stream_handles_midstream_http_error_and_releases_active_ops(fake_gateway):
    from fastapi.testclient import TestClient

    class _FailingStreamResponse:
        status_code = 200

        def __init__(self) -> None:
            self.closed = False

        async def aiter_bytes(self):
            yield _sse_delta("First chunk ")
            raise httpx.ReadError(f"upstream reset for {KEY_A}")

        async def aclose(self) -> None:
            self.closed = True

    app = create_app(_make_settings(fake_gateway.url))
    failing_resp = _FailingStreamResponse()

    async def _fake_open_chat_stream(*, api_key: str, body: dict):
        return failing_resp, "req-mid-err", "trace-mid-err", None

    with TestClient(app) as client:
        app.state.gateway.open_chat_stream = _fake_open_chat_stream
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]
        resp = client.post(
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "Trigger read error"},
        )
        assert resp.status_code == 200
        assert "First chunk " in resp.text
        _assert_no_secrets(resp.text)
        assert failing_resp.closed is True
        assert client.get("/api/session").json()["busy"] is False


def test_stream_client_disconnect_while_upstream_silent_cancels_promptly(live_stream_ui_server, fake_gateway):
    gate_chunk_2 = threading.Event()
    script = StreamScript(
        chunks=[
            (_sse_delta("Silent after this"), None),
            (_sse_delta("Never arrives"), gate_chunk_2),
            (_sse_done(), None),
        ],
    )
    fake_gateway.state.next_stream = script

    with httpx.Client(base_url=live_stream_ui_server, timeout=10.0) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"tenant": "A", "run_id": run_id, "prompt": "Silent upstream test"},
        ) as resp:
            assert resp.status_code == 200
            first = next(line for line in resp.iter_lines() if line.startswith("data:"))
            assert "Silent after this" in first
            # Pause so server enters chunk_iter.__anext__() and blocks on silent upstream.
            time.sleep(0.25)

        # Must cancel well before StreamScript's 10s gate timeout.
        assert script.closed.wait(timeout=2.0), "Upstream stream was not cancelled promptly while silent"
        assert script.aborted is True
        assert script.chunks_sent == 1

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if client.get("/api/session").json()["busy"] is False:
                break
            time.sleep(0.02)
        assert client.get("/api/session").json()["busy"] is False


def _assert_browser_no_secrets(page) -> None:
    html = page.evaluate("() => document.documentElement.outerHTML")
    local_dump = page.evaluate("() => JSON.stringify(Object.entries(window.localStorage))")
    session_dump = page.evaluate("() => JSON.stringify(Object.entries(window.sessionStorage))")
    cookie_dump = repr(page.context.cookies())
    for secret in (KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE):
        assert secret not in html
        assert secret not in local_dump
        assert secret not in session_dump
        assert secret not in cookie_dump


def test_browser_delayed_multichunk_stream_updates_dom_incrementally(live_stream_ui_server, fake_gateway):
    gate_2 = threading.Event()
    gate_3 = threading.Event()
    script = StreamScript(
        chunks=[
            (_sse_delta("Alpha "), None),
            (_sse_delta("Beta "), gate_2),
            (_sse_delta("Gamma"), gate_3),
            (_sse_done(), None),
        ],
        headers={
            "X-Request-Id": "req-dom-stream-1",
            "X-Trace-Id": "trace-dom-stream-1",
        },
    )
    fake_gateway.state.next_stream = script

    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_context().new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(live_stream_ui_server, wait_until="networkidle")
            page.fill("#passphrase-input", PASSPHRASE)
            page.click("#login-btn")
            page.locator("#workspace-view").wait_for(state="visible")

            page.fill("#prompt-input", "Show incremental chunks")
            page.click("#run-stream-chat-btn")

            # First chunk MUST appear BEFORE gate_2 is released!
            page.locator("#chat-result .result-output").filter(has_text="Alpha ").wait_for(state="visible")
            assert not gate_2.is_set()
            assert "Streaming" in page.locator("#chat-result .status").inner_text()
            assert "Beta" not in page.locator("#chat-result .result-output").inner_text()

            # Second chunk MUST appear BEFORE gate_3 is released!
            gate_2.set()
            page.locator("#chat-result .result-output").filter(has_text="Alpha Beta ").wait_for(state="visible")
            assert not gate_3.is_set()
            assert "Gamma" not in page.locator("#chat-result .result-output").inner_text()

            # Release final chunk + [DONE].
            gate_3.set()
            page.locator("#chat-result .result-output").filter(has_text="Alpha Beta Gamma").wait_for(state="visible")
            page.locator("#chat-result .status").filter(has_text="200 Stream complete").wait_for(state="visible")

            sidebar = page.locator("#evidence-sidebar").inner_text()
            assert "req-dom-stream-1" in sidebar
            assert "trace-dom-stream-1" in sidebar
            _assert_browser_no_secrets(page)
            assert not console_errors, f"Console/page errors: {console_errors}"
        finally:
            browser.close()


def test_browser_tenant_switch_mid_stream_prevents_bleed_and_marks_stopped(live_stream_ui_server, fake_gateway):
    gate_late = threading.Event()
    script_a = StreamScript(
        chunks=[
            (_sse_delta("TenantA-chunk1 "), None),
            (_sse_delta("TenantA-LATE-LEAK"), gate_late),
            (_sse_done(), None),
        ],
        headers={
            "X-Request-Id": "req-switch-A-1",
            "X-Trace-Id": "trace-switch-A-1",
        },
    )
    fake_gateway.state.next_stream = script_a

    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_context().new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(live_stream_ui_server, wait_until="networkidle")
            page.fill("#passphrase-input", PASSPHRASE)
            page.click("#login-btn")
            page.locator("#workspace-view").wait_for(state="visible")

            page.click("#run-stream-chat-btn")
            page.locator("#chat-result .result-output").filter(has_text="TenantA-chunk1").wait_for(state="visible")

            # Switch to Tenant B while Tenant A's stream is still pending.
            page.click('button[data-tenant="B"]')
            page.locator("#position").filter(has_text="Tenant B").wait_for(state="visible")

            # Upstream Tenant A stream must be cancelled promptly.
            assert script_a.closed.wait(timeout=3.0), "Tenant A upstream stream was not cancelled on switch"

            # Now release gate_late (even if anything were still buffered/in-flight).
            gate_late.set()
            page.wait_for_timeout(150)

            b_text = page.locator("#chat-result").inner_text()
            b_sidebar = page.locator("#evidence-sidebar").inner_text()
            assert "TenantA-chunk1" not in b_text
            assert "TenantA-LATE-LEAK" not in b_text
            assert "req-switch-A-1" not in b_sidebar

            # Switch back to Tenant A: must show stopped status and never contain late chunk.
            page.click('button[data-tenant="A"]')
            page.locator("#position").filter(has_text="Tenant A").wait_for(state="visible")
            a_status = page.locator("#chat-result .status").inner_text()
            a_output = page.locator("#chat-result .result-output").inner_text()
            assert "stopped" in a_status.lower()
            assert "TenantA-chunk1" in a_output
            assert "TenantA-LATE-LEAK" not in a_output

            _assert_browser_no_secrets(page)
            assert not console_errors, f"Console/page errors: {console_errors}"
        finally:
            browser.close()


def test_browser_prestream_429_preserves_status_details_and_retry_after(live_stream_ui_server, fake_gateway):
    fake_gateway.state.next_status = 429
    fake_gateway.state.next_headers = {
        "Retry-After": "42",
        "X-Request-Id": "req-browser-429",
        "X-Trace-Id": "trace-browser-429",
    }
    fake_gateway.state.next_body = {
        "error": {
            "type": "rate_limit_exceeded",
            "bucket": "tokens",
            "message": "Token bucket exhausted for this tenant",
        }
    }

    with sync_playwright() as p:
        browser = _launch_chromium(p)
        try:
            page = browser.new_context().new_page()
            console_errors: list[str] = []
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: console_errors.append(str(exc)))

            page.goto(live_stream_ui_server, wait_until="networkidle")
            page.fill("#passphrase-input", PASSPHRASE)
            page.click("#login-btn")
            page.locator("#workspace-view").wait_for(state="visible")

            page.click("#run-stream-chat-btn")
            page.locator("#chat-result .status.rejected").filter(has_text="429").wait_for(state="visible")

            result_text = page.locator("#chat-result").inner_text()
            assert "Token bucket exhausted for this tenant" in result_text
            assert "42" in result_text

            sidebar_text = page.locator("#evidence-sidebar").inner_text()
            assert "req-browser-429" in sidebar_text
            assert "trace-browser-429" in sidebar_text
            assert "42s" in sidebar_text

            _assert_browser_no_secrets(page)
            unexpected = [
                err for err in console_errors
                if "status of 429" not in err
            ]
            assert not unexpected, f"Unexpected console/page errors: {unexpected}"
        finally:
            browser.close()


