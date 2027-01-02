from __future__ import annotations

import glob
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

from ui.main import create_app
from ui.settings import Settings

PASSPHRASE = "presenter-policy-passphrase"
KEY_A = "plato-policy-secret-key-a"
KEY_B = "plato-policy-secret-key-b"
PROVISION_TOKEN = "plato-policy-provision-token"


def _make_settings(gateway_url: str) -> Settings:
    return Settings(
        gateway_url=gateway_url,
        demo_passphrase=PASSPHRASE,
        demo_tenant_a_key=KEY_A,
        demo_tenant_b_key=KEY_B,
        demo_provision_token=PROVISION_TOKEN,
        cookie_secure=False,
    )


def _login(client: TestClient) -> dict[str, Any]:
    resp = client.post("/api/login", json={"passphrase": PASSPHRASE})
    assert resp.status_code == 200
    return resp.json()


def test_policy_guards_and_invalid_preset(fake_gateway) -> None:
    app = create_app(_make_settings(fake_gateway.url))
    with TestClient(app) as client:
        # Unauthenticated
        r = client.post(
            "/api/policy/deny-model",
            json={"tenant": "A", "run_id": "run-1"},
        )
        assert r.status_code == 401
        assert fake_gateway.state.requests == []

        session = _login(client)
        run_id = session["run_id"]

        # Invalid preset rejected
        r_bad = client.post(
            "/api/policy/not-a-preset",
            json={"tenant": "A", "run_id": run_id},
        )
        assert r_bad.status_code == 404
        assert fake_gateway.state.requests == []

        # Tenant mismatch rejected
        r_tenant = client.post(
            "/api/policy/deny-model",
            json={"tenant": "B", "run_id": run_id},
        )
        assert r_tenant.status_code == 409
        assert fake_gateway.state.requests == []

        # Stale run rejected
        r_run = client.post(
            "/api/policy/deny-model",
            json={"tenant": "A", "run_id": "run-999"},
        )
        assert r_run.status_code == 409
        assert fake_gateway.state.requests == []

        # Reset in progress rejected
        cookie_name = app.state.settings.cookie_name
        sess = app.state.sessions.require_session(client.cookies.get(cookie_name))
        app.state.sessions.begin_reset(client.cookies.get(cookie_name))
        try:
            r_reset = client.post(
                "/api/policy/deny-model",
                json={"tenant": "A", "run_id": run_id},
            )
            assert r_reset.status_code == 409
            assert fake_gateway.state.requests == []
        finally:
            app.state.sessions.abort_reset(sess)


def test_policy_ignores_client_overrides_and_redacts_secrets(fake_gateway) -> None:
    app = create_app(_make_settings(fake_gateway.url))
    fake_gateway.state.next_status = 403
    fake_gateway.state.next_body = {
        "detail": f"Model 'anthropic/claude-3-5-sonnet-20241022' not permitted for tenant 'demo-a' key={KEY_A}"
    }
    with TestClient(app) as client:
        session = _login(client)
        resp = client.post(
            "/api/policy/deny-model",
            json={
                "tenant": "A",
                "run_id": session["run_id"],
                "api_key": "attacker-key",
                "model": "evil-model",
                "max_tokens": 999999,
            },
        )
        assert resp.status_code == 403
        data = resp.json()
        assert data["ok"] is False
        assert data["preset"] == "deny-model"
        assert data["status_code"] == 403
        assert data["model"] == "anthropic/claude-3-5-sonnet-20241022"
        assert data["policy_type"] == "model_denied"
        assert data["simulated_price"] is False
        assert data["request_id"] is None
        assert data["trace_id"] is None
        assert KEY_A not in resp.text
        assert "[REDACTED]" in data["policy_fields"]["detail"]

        assert len(fake_gateway.state.requests) == 1
        recorded = fake_gateway.state.requests[0]
        assert recorded.path == "/v1/chat/completions"
        assert recorded.headers["x-api-key"] == KEY_A
        assert recorded.body == {
            "model": "anthropic/claude-3-5-sonnet-20241022",
            "messages": [{"role": "user", "content": "Policy check: unpermitted model."}],
            "max_tokens": 32,
            "stream": False,
        }


def test_policy_token_limit_and_spend_budget_fields(fake_gateway) -> None:
    app = create_app(_make_settings(fake_gateway.url))
    with TestClient(app) as client:
        session = _login(client)
        run_id = session["run_id"]

        # Token rate limit (429) on Tenant A
        fake_gateway.state.next_status = 429
        fake_gateway.state.next_headers = {"Retry-After": "1421"}
        fake_gateway.state.next_body = {
            "error": {
                "type": "rate_limit_exceeded",
                "bucket": "tokens",
                "tokens_remaining": 450.0,
                "retry_after_seconds": 1420.0,
            }
        }
        r_tok = client.post(
            "/api/policy/token-limit",
            json={"tenant": "A", "run_id": run_id},
        )
        assert r_tok.status_code == 429
        assert r_tok.headers.get("retry-after") == "1421"
        tok = r_tok.json()
        assert tok["ok"] is False
        assert tok["preset"] == "token-limit"
        assert tok["model"] == "local-llama3"
        assert tok["simulated_price"] is False
        assert tok["policy_type"] == "token_rate_limit"
        assert tok["retry_after"] == "1421"
        assert tok["policy_fields"] == {
            "type": "rate_limit_exceeded",
            "bucket": "tokens",
            "tokens_remaining": 450.0,
            "retry_after_seconds": 1420.0,
        }
        assert fake_gateway.state.requests[-1].body["max_tokens"] == 512

        # Switch to Tenant B and check spend budget (429)
        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200
        fake_gateway.state.next_status = 429
        fake_gateway.state.next_headers = {"Retry-After": "43210"}
        fake_gateway.state.next_body = {
            "error": {
                "type": "daily_budget_exceeded",
                "reason": "budget_exhausted",
                "spent_today_pence": 0.1234,
                "budget_pence": 0.35,
                "estimated_cost_pence": 0.523,
                "retry_after_seconds": 43210,
            }
        }
        r_budget = client.post(
            "/api/policy/spend-budget",
            json={"tenant": "B", "run_id": run_id},
        )
        assert r_budget.status_code == 429
        assert r_budget.headers.get("retry-after") == "43210"
        bud = r_budget.json()
        assert bud["ok"] is False
        assert bud["preset"] == "spend-budget"
        assert bud["model"] == "local-llama3-simulated"
        assert bud["simulated_price"] is True
        assert bud["policy_type"] == "spend_budget_exceeded"
        assert bud["retry_after"] == "43210"
        assert bud["policy_fields"] == {
            "type": "daily_budget_exceeded",
            "reason": "budget_exhausted",
            "spent_today_pence": 0.1234,
            "budget_pence": 0.35,
            "estimated_cost_pence": 0.523,
            "retry_after_seconds": 43210,
        }
        assert fake_gateway.state.requests[-1].headers["x-api-key"] == KEY_B
        assert fake_gateway.state.requests[-1].body["max_tokens"] == 256


def test_policy_reports_unexpected_200_honestly_as_allowed(fake_gateway) -> None:
    app = create_app(_make_settings(fake_gateway.url))
    with TestClient(app) as client:
        session = _login(client)
        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200
        resp = client.post(
            "/api/policy/token-limit",
            json={"tenant": "B", "run_id": session["run_id"]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["status_code"] == 200
        assert data["policy_type"] == "allowed"
        assert data["policy_fields"] == {}
        assert data["request_id"] == "req-fake-B-1"
        assert data["trace_id"] is not None
        assert data["error"] is None
        assert data["content"]


def test_policy_upstream_unavailable_and_no_fabricated_retry_after(fake_gateway) -> None:
    app = create_app(_make_settings(fake_gateway.url))
    with TestClient(app) as client:
        session = _login(client)
        run_id = session["run_id"]

        # 429 without Retry-After header must not fabricate one
        fake_gateway.state.next_status = 429
        fake_gateway.state.next_body = {
            "error": {
                "type": "rate_limit_exceeded",
                "bucket": "requests",
                "tokens_remaining": 0.0,
                "retry_after_seconds": 1.0,
            }
        }
        r_req = client.post(
            "/api/policy/token-limit",
            json={"tenant": "A", "run_id": run_id},
        )
        assert r_req.status_code == 429
        assert "retry-after" not in r_req.headers
        req_data = r_req.json()
        assert req_data["policy_type"] == "request_rate_limit"
        assert req_data["retry_after"] is None
        assert req_data["policy_fields"]["bucket"] == "requests"
        assert req_data["request_id"] is None
        assert req_data["trace_id"] is None

    # Unreachable gateway -> 502
    bad_app = create_app(_make_settings("http://127.0.0.1:1"))
    with TestClient(bad_app) as client:
        session = _login(client)
        r_down = client.post(
            "/api/policy/deny-model",
            json={"tenant": "A", "run_id": session["run_id"]},
        )
        assert r_down.status_code == 502
        down = r_down.json()
        assert down["ok"] is False
        assert down["policy_type"] == "gateway_unavailable"
        assert down["error"] == "Gateway unavailable"
        assert down["request_id"] is None
        assert down["trace_id"] is None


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
    raise RuntimeError(f"Server did not become ready at {url}")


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


def _start_ui_process(gateway_url: str, *, provision_token: str = PROVISION_TOKEN) -> tuple[subprocess.Popen, str]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "GATEWAY_URL": gateway_url,
        "DEMO_PASSPHRASE": PASSPHRASE,
        "DEMO_TENANT_A_KEY": KEY_A,
        "DEMO_TENANT_B_KEY": KEY_B,
        "DEMO_PROVISION_TOKEN": provision_token,
        "COOKIE_SECURE": "false",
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


def test_policies_ui_browser_badges_xss_and_pending_guards(fake_gateway) -> None:
    proc, base_url = _start_ui_process(fake_gateway.url)
    try:
        with sync_playwright() as p:
            browser = _launch_chromium(p)
            page = browser.new_page()
            xss_fired: list[bool] = []
            page.on("dialog", lambda d: (xss_fired.append(True), d.dismiss()))
            page.expose_function("_markXss", lambda: xss_fired.append(True))

            page.goto(base_url, wait_until="networkidle")
            page.fill("#passphrase-input", PASSPHRASE)
            page.click("#login-btn")
            page.wait_for_selector("#workspace-view:not([hidden])")

            # Open Step 02 Policies
            page.click('button[data-step="1"]')
            page.wait_for_selector("#policy-deny-model-btn")
            assert page.is_visible("#policy-token-limit-btn")
            assert page.is_visible("#policy-spend-budget-btn")
            panel_text = page.inner_text("#active-panel")
            assert "Tenant A" in panel_text and "Tenant B" in panel_text
            assert "local-llama3-simulated" in panel_text

            # 1) 403 Model denied with XSS payload
            fake_gateway.state.next_status = 403
            fake_gateway.state.next_body = {
                "detail": "Model 'anthropic/claude-3-5-sonnet-20241022' not permitted for tenant '<img src=x onerror=window._markXss()>'"
            }
            page.click("#policy-deny-model-btn")
            page.wait_for_selector('#policy-card-deny-model .status:has-text("403 Model denied")')
            assert not xss_fired
            assert page.locator("#policy-card-deny-model img").count() == 0
            assert "<img src=x" in page.inner_text("#policy-card-deny-model")
            assert "403 Model denied" in page.inner_text("#evidence-content")
            assert "Request ID" not in page.inner_text("#evidence-content")

            # 2) 429 Token rate limit with delayed response to check freshRunBtn disabled during policyPending
            fake_gateway.state.delay_seconds = 0.6
            fake_gateway.state.next_status = 429
            fake_gateway.state.next_headers = {"Retry-After": "1421"}
            fake_gateway.state.next_body = {
                "error": {
                    "type": "rate_limit_exceeded",
                    "bucket": "tokens",
                    "tokens_remaining": 450.0,
                    "retry_after_seconds": 1420.0,
                }
            }
            page.click("#policy-token-limit-btn")
            page.wait_for_timeout(120)
            assert page.is_disabled("#fresh-run-btn")
            assert page.is_disabled("#policy-deny-model-btn")
            page.wait_for_selector('#policy-card-token-limit .status:has-text("429 Rate limited (tokens)")')
            tok_text = page.inner_text("#policy-card-token-limit")
            assert "rate_limit_exceeded" in tok_text
            assert "tokens" in tok_text
            assert "450" in tok_text
            assert "1421s" in tok_text
            assert "1421s" in page.inner_text("#evidence-content")
            # Previous 403 card remains visible on Tenant A
            assert page.is_visible("#policy-card-deny-model")

            # 3) Switch to Tenant B: Tenant A policy cards are NOT shown; run spend-budget
            page.click('button[data-tenant="B"]')
            page.wait_for_selector('#position:has-text("Tenant B")')
            assert page.locator("#policy-card-deny-model").count() == 0
            assert page.locator("#policy-card-token-limit").count() == 0

            fake_gateway.state.next_status = 429
            fake_gateway.state.next_headers = {"Retry-After": "43210"}
            fake_gateway.state.next_body = {
                "error": {
                    "type": "daily_budget_exceeded",
                    "reason": "budget_exhausted",
                    "spent_today_pence": 0.1234,
                    "budget_pence": 0.35,
                    "estimated_cost_pence": 0.523,
                    "retry_after_seconds": 43210,
                }
            }
            page.click("#policy-spend-budget-btn")
            page.wait_for_selector('#policy-card-spend-budget .status:has-text("429 Spend budget exceeded")')
            bud_text = page.inner_text("#policy-card-spend-budget")
            assert "daily_budget_exceeded" in bud_text
            assert "budget_exhausted" in bud_text
            assert "0.1234" in bud_text
            assert "0.35" in bud_text
            assert "0.523" in bud_text
            assert "43210s" in bud_text
            assert "Europe/London" in bud_text

            # 4) Unexpected 200 shown honestly as 200 Allowed
            page.click("#policy-token-limit-btn")
            page.wait_for_selector('#policy-card-token-limit .status:has-text("200 Allowed")')
            assert "200 Allowed" in page.inner_text("#evidence-content")
            assert "req-fake-B-" in page.inner_text("#evidence-content")

            # 5) Stale response dropped on tenant switch
            fake_gateway.state.delay_seconds = 0.5
            fake_gateway.state.next_status = 403
            fake_gateway.state.next_body = {"detail": "Model 'x' not permitted for tenant 'stale'"}
            page.click("#policy-deny-model-btn")
            page.wait_for_timeout(100)
            page.click('button[data-tenant="A"]')
            page.wait_for_selector('#position:has-text("Tenant A")')
            page.wait_for_timeout(650)
            assert "stale" not in page.inner_text("#active-panel")
            page.click('button[data-tenant="B"]')
            page.wait_for_selector('#position:has-text("Tenant B")')
            assert page.locator("#policy-card-deny-model").count() == 0

            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _docker_ok() -> bool:
    if not shutil.which("docker"):
        return False
    res = subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0


def _wait_pg_ready(container: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["docker", "exec", container, "pg_isready", "-h", "127.0.0.1", "-U", "plato", "-d", "plato"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0:
            chk = subprocess.run(
                [
                    "docker", "exec", container, "psql",
                    "-h", "127.0.0.1", "-U", "plato", "-d", "plato",
                    "-c", "SELECT 1 FROM tenants LIMIT 1;",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if chk.returncode == 0:
                return
        time.sleep(0.3)
    raise RuntimeError(f"Postgres container {container} did not become ready")


def _wait_redis_ready(container: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["docker", "exec", container, "redis-cli", "ping"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and "PONG" in res.stdout:
            return
        time.sleep(0.2)
    raise RuntimeError(f"Redis container {container} did not become ready")


def _provision_real_tenant(gateway_url: str, role: str, run_id: str) -> dict[str, Any]:
    r = httpx.post(
        f"{gateway_url}/internal/demo/tenants",
        headers={"X-Demo-Provision-Token": PROVISION_TOKEN},
        json={"role": role, "run_id": run_id},
        timeout=10.0,
    )
    assert r.status_code == 201, r.text
    return r.json()


@pytest.mark.skipif(not _docker_ok(), reason="Docker not available")
def test_policies_real_gateway_two_consecutive_runs() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    suffix = secrets.token_hex(4)
    net_name = f"plato-pol-test-{suffix}"
    pg_name = f"plato-pol-pg-{suffix}"
    redis_name = f"plato-pol-redis-{suffix}"
    gw_name = f"plato-pol-gw-{suffix}"
    gw_image = f"plato-pol-gw-img:{suffix}"
    gw_port = _free_port()
    gw_url = f"http://127.0.0.1:{gw_port}"
    ui_proc: subprocess.Popen | None = None

    try:
        subprocess.run(
            ["docker", "build", "-t", gw_image, str(repo_root / "gateway")],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(["docker", "network", "create", net_name], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", pg_name, "--network", net_name,
                "--network-alias", "postgres",
                "-e", "POSTGRES_USER=plato",
                "-e", "POSTGRES_PASSWORD=plato",
                "-e", "POSTGRES_DB=plato",
                "-v", f"{repo_root / 'infra' / 'docker-compose' / 'postgres-init'}:/docker-entrypoint-initdb.d:ro",
                "pgvector/pgvector:pg16",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", redis_name, "--network", net_name,
                "--network-alias", "redis",
                "redis:7-alpine",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        _wait_pg_ready(pg_name)
        _wait_redis_ready(redis_name)

        subprocess.run(
            [
                "docker", "run", "-d", "--rm", "--name", gw_name, "--network", net_name,
                "-p", f"127.0.0.1:{gw_port}:8000",
                "-e", "DATABASE_URL=postgresql://plato:plato@postgres:5432/plato",
                "-e", "REDIS_URL=redis://redis:6379/0",
                "-e", f"DEMO_PROVISION_TOKEN={PROVISION_TOKEN}",
                gw_image,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        _wait_ready(gw_url, timeout=25.0)

        # Provision initial Demo Run #1 tenants with real gateway profiles
        t_a = _provision_real_tenant(gw_url, "A", "run-1")
        t_b = _provision_real_tenant(gw_url, "B", "run-1")

        # Start UI pointing at real gateway
        ui_port = _free_port()
        ui_url = f"http://127.0.0.1:{ui_port}"
        env = {
            **os.environ,
            "GATEWAY_URL": gw_url,
            "DEMO_PASSPHRASE": PASSPHRASE,
            "DEMO_TENANT_A_KEY": t_a["api_key"],
            "DEMO_TENANT_B_KEY": t_b["api_key"],
            "DEMO_PROVISION_TOKEN": PROVISION_TOKEN,
            "COOKIE_SECURE": "false",
        }
        ui_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "ui.main:app", "--host", "127.0.0.1", "--port", str(ui_port)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _wait_ready(ui_url)

        with sync_playwright() as p:
            browser = _launch_chromium(p)
            page = browser.new_page()
            page.goto(ui_url, wait_until="networkidle")
            page.fill("#passphrase-input", PASSPHRASE)
            page.click("#login-btn")
            page.wait_for_selector("#workspace-view:not([hidden])")

            for expected_run in (1, 2):
                page.wait_for_selector(f'#run-badge:has-text("Demo Run #{expected_run}")')

                # Step 02 Policies — Tenant A
                page.click('button[data-step="1"]')
                page.wait_for_selector("#policy-deny-model-btn")
                assert page.locator("#policy-card-deny-model").count() == 0
                assert page.locator("#policy-card-token-limit").count() == 0
                assert page.locator("#policy-card-spend-budget").count() == 0

                # 1) Model allowlist denial (403)
                page.click("#policy-deny-model-btn")
                page.wait_for_selector('#policy-card-deny-model .status:has-text("403 Model denied")')
                deny_text = page.inner_text("#policy-card-deny-model")
                assert "anthropic/claude-3-5-sonnet-20241022" in deny_text
                assert f"demo-run-{expected_run}-a-" in deny_text

                # 2) Token rate limit (429, bucket: tokens, Retry-After)
                page.click("#policy-token-limit-btn")
                page.wait_for_selector('#policy-card-token-limit .status:has-text("429 Rate limited (tokens)")')
                tok_text = page.inner_text("#policy-card-token-limit")
                assert "rate_limit_exceeded" in tok_text
                assert "tokens" in tok_text
                assert "Retry after" in tok_text

                # 3) Shared request bucket MUST remain usable for Retrieval (404 index_not_found, NOT 429)
                page.click('button[data-step="2"]')
                page.wait_for_selector("#rag-search-btn")
                page.click("#rag-search-btn")
                page.wait_for_selector('#rag-query-result .status:has-text("404 Index not found")')

                # 4) Tenant B spend budget (429 daily_budget_exceeded, reason: budget_exhausted, Retry-After)
                page.click('button[data-tenant="B"]')
                page.wait_for_selector('#position:has-text("Tenant B")')
                page.click('button[data-step="1"]')
                page.wait_for_selector("#policy-spend-budget-btn")
                page.click("#policy-spend-budget-btn")
                page.wait_for_selector('#policy-card-spend-budget .status:has-text("429 Spend budget exceeded")')
                bud_text = page.inner_text("#policy-card-spend-budget")
                assert "daily_budget_exceeded" in bud_text
                assert "budget_exhausted" in bud_text
                assert "0.35" in bud_text
                assert "0.523" in bud_text
                assert "Europe/London" in bud_text

                # Verify no secrets leaked in DOM/storage/cookies
                html = page.evaluate("() => document.documentElement.outerHTML")
                for secret in (t_a["api_key"], t_b["api_key"], PROVISION_TOKEN, PASSPHRASE):
                    assert secret not in html

                if expected_run == 1:
                    # Start fresh run immediately WITHOUT waiting for refill
                    page.click("#fresh-run-btn")
                    page.wait_for_selector('#run-badge:has-text("Demo Run #2")')
                    # Run 2 switches back to Tenant A and resets step to 0; open Step 02 to confirm cleared
                    page.click('button[data-step="1"]')
                    page.wait_for_selector("#policy-deny-model-btn")
                    assert page.locator("#policy-card-deny-model").count() == 0
                    assert page.locator("#policy-card-token-limit").count() == 0
                    assert page.locator("#policy-card-spend-budget").count() == 0

            browser.close()
    finally:
        if ui_proc is not None:
            ui_proc.terminate()
            try:
                ui_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ui_proc.kill()
                ui_proc.wait(timeout=5)
        for name in (gw_name, redis_name, pg_name):
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "network", "rm", net_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "rmi", "-f", gw_image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
