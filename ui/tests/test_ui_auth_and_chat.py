from __future__ import annotations

from fastapi.testclient import TestClient

from ui.main import create_app
from ui.settings import Settings

PASSPHRASE = "presenter-test-passphrase"
KEY_A = "plato-secret-key-tenant-a"
KEY_B = "plato-secret-key-tenant-b"
PROVISION_TOKEN = "plato-secret-provision-token"


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_settings(gateway_url: str, *, idle_timeout: int = 3600, cookie_secure: bool = False) -> Settings:
    return Settings(
        _env_file=None,
        gateway_url=gateway_url,
        demo_passphrase=PASSPHRASE,
        demo_tenant_a_key=KEY_A,
        demo_tenant_b_key=KEY_B,
        demo_provision_token=PROVISION_TOKEN,
        session_idle_timeout_seconds=idle_timeout,
        cookie_secure=cookie_secure,
    )


def assert_no_secrets(text: str) -> None:
    for secret in (KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE):
        assert secret not in text, f"Secret leaked in response: {secret[:8]}..."


def test_healthz_and_unauthenticated_endpoints(fake_gateway):
    app = create_app(make_settings(fake_gateway.url))
    with TestClient(app) as client:
        r = client.get("/healthz")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}

        s = client.get("/api/session")
        assert s.status_code == 200
        data = s.json()
        assert data["authenticated"] is False
        assert data["session_locked"] is False
        assert_no_secrets(s.text)

        assert client.post("/api/logout").status_code == 401
        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 401
        assert (
            client.post(
                "/api/chat",
                json={"tenant": "A", "run_id": "run-1", "prompt": "Hello"},
            ).status_code
            == 401
        )


def test_login_cookie_flags_and_single_active_session(fake_gateway):
    app = create_app(make_settings(fake_gateway.url, cookie_secure=True))
    with (
        TestClient(app, base_url="https://testserver") as client_a,
        TestClient(app, base_url="https://testserver") as client_b,
    ):
        bad = client_a.post("/api/login", json={"passphrase": "wrong-passphrase"})
        assert bad.status_code == 401
        assert_no_secrets(bad.text)

        login_a = client_a.post("/api/login", json={"passphrase": PASSPHRASE})
        assert login_a.status_code == 200
        set_cookie = login_a.headers.get("set-cookie", "").lower()
        assert "httponly" in set_cookie
        assert "samesite=lax" in set_cookie
        assert "secure" in set_cookie
        assert_no_secrets(login_a.text)
        data_a = login_a.json()
        assert data_a["authenticated"] is True
        assert data_a["session_locked"] is False
        assert data_a["active_tenant"] == "A"
        assert data_a["run_id"] == "run-1"
        assert data_a["run_number"] == 1

        # Second browser sees locked state and cannot log in, switch tenant, chat, or logout.
        session_b = client_b.get("/api/session")
        assert session_b.status_code == 200
        assert session_b.json()["authenticated"] is False
        assert session_b.json()["session_locked"] is True
        assert_no_secrets(session_b.text)

        login_b = client_b.post("/api/login", json={"passphrase": PASSPHRASE})
        assert login_b.status_code == 409

        # Even with a forged cookie value, second browser is blocked.
        client_b.cookies.set("plato_demo_session", "forged-token-value")
        assert client_b.post("/api/tenant", json={"tenant": "B"}).status_code == 409
        assert (
            client_b.post(
                "/api/chat",
                json={"tenant": "A", "run_id": "run-1", "prompt": "Hijack"},
            ).status_code
            == 409
        )
        assert client_b.post("/api/logout").status_code == 401
        client_b.cookies.clear()

        # First browser can still switch tenant and log out.
        sw = client_a.post("/api/tenant", json={"tenant": "B"})
        assert sw.status_code == 200
        assert sw.json()["active_tenant"] == "B"
        assert_no_secrets(sw.text)

        out_a = client_a.post("/api/logout")
        assert out_a.status_code == 200
        assert out_a.json()["authenticated"] is False
        assert out_a.json()["session_locked"] is False

        # Now second browser can sign in cleanly.
        login_b2 = client_b.post("/api/login", json={"passphrase": PASSPHRASE})
        assert login_b2.status_code == 200
        assert login_b2.json()["authenticated"] is True
        assert login_b2.json()["active_tenant"] == "A"


def test_idle_timeout_expires_session_and_allows_new_login(fake_gateway):
    clock = FakeClock()
    app = create_app(make_settings(fake_gateway.url, idle_timeout=60), clock=clock)
    with TestClient(app) as client_a, TestClient(app) as client_b:
        assert client_a.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200

        # Activity before expiry keeps session alive.
        clock.advance(50)
        assert client_a.get("/api/session").json()["authenticated"] is True
        assert client_a.post("/api/tenant", json={"tenant": "B"}).status_code == 200

        # Wait past idle timeout with no requests.
        clock.advance(61)
        assert client_a.get("/api/session").json()["authenticated"] is False
        assert client_a.post("/api/tenant", json={"tenant": "A"}).status_code == 401

        assert client_b.post("/api/login", json={"passphrase": PASSPHRASE}).status_code == 200


def test_chat_maps_tenants_to_distinct_keys_models_and_ignores_overrides(fake_gateway):
    app = create_app(make_settings(fake_gateway.url))
    with TestClient(app) as client:
        login = client.post("/api/login", json={"passphrase": PASSPHRASE})
        assert login.status_code == 200
        run_id = login.json()["run_id"]

        # Attempt to inject api_key, model, url, gateway_url — all must be ignored.
        res_a = client.post(
            "/api/chat",
            json={
                "tenant": "A",
                "run_id": run_id,
                "prompt": "Why rate limit?",
                "api_key": "attacker-key",
                "model": "anthropic/claude-3-5-sonnet-20241022",
                "url": "http://127.0.0.1:9999/evil",
                "gateway_url": "http://127.0.0.1:9999",
            },
        )
        assert res_a.status_code == 200
        assert_no_secrets(res_a.text)
        body_a = res_a.json()
        assert body_a["ok"] is True
        assert body_a["tenant"] == "A"
        assert body_a["run_id"] == run_id
        assert body_a["model"] == "local-llama3"
        assert body_a["simulated_price"] is False
        assert body_a["request_id"] == "req-fake-A-1"
        assert body_a["trace_id"] == "0123456789abcdef0123456789abcd0A"
        assert "Fake reply for tenant A using local-llama3" in body_a["content"]

        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200
        res_b = client.post(
            "/api/chat",
            json={"tenant": "B", "run_id": run_id, "prompt": "Explain budgets"},
        )
        assert res_b.status_code == 200
        assert_no_secrets(res_b.text)
        body_b = res_b.json()
        assert body_b["ok"] is True
        assert body_b["tenant"] == "B"
        assert body_b["model"] == "local-llama3-simulated"
        assert body_b["simulated_price"] is True
        assert "Fake reply for tenant B using local-llama3-simulated" in body_b["content"]

        reqs = fake_gateway.state.requests
        assert len(reqs) == 2
        assert reqs[0].path == "/v1/chat/completions"
        assert reqs[0].headers["x-api-key"] == KEY_A
        assert reqs[0].body["model"] == "local-llama3"
        assert reqs[0].body["max_tokens"] == 128
        assert reqs[0].body["stream"] is False

        assert reqs[1].path == "/v1/chat/completions"
        assert reqs[1].headers["x-api-key"] == KEY_B
        assert reqs[1].body["model"] == "local-llama3-simulated"
        assert reqs[1].body["max_tokens"] == 64
        assert reqs[1].body["stream"] is False

        # Rejects non-active tenant, stale run_id, invalid tenant, and blank prompt without calling gateway.
        assert (
            client.post(
                "/api/chat",
                json={"tenant": "A", "run_id": run_id, "prompt": "Wrong active tenant"},
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/api/chat",
                json={"tenant": "B", "run_id": "run-old", "prompt": "Hello"},
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/api/chat",
                json={"tenant": "C", "run_id": run_id, "prompt": "Hello"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/chat",
                json={"tenant": "B", "run_id": run_id, "prompt": "   "},
            ).status_code
            == 422
        )
        assert len(fake_gateway.state.requests) == 2


def test_chat_preserves_upstream_error_retry_after_and_redacts_secrets(fake_gateway):
    app = create_app(make_settings(fake_gateway.url))
    with TestClient(app) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]

        fake_gateway.state.next_status = 429
        fake_gateway.state.next_headers = {
            "Retry-After": "17",
            "X-Request-Id": "req-err-429",
            "X-Trace-Id": "trace-err-429",
        }
        fake_gateway.state.next_body = {
            "error": {
                "type": "rate_limit_exceeded",
                "bucket": "tokens",
                "message": f"Limit hit for key {KEY_A} and {PROVISION_TOKEN}",
            }
        }
        err = client.post(
            "/api/chat",
            json={"tenant": "A", "run_id": run_id, "prompt": "Too big"},
        )
        assert err.status_code == 429
        assert err.headers.get("retry-after") == "17"
        assert_no_secrets(err.text)
        data = err.json()
        assert data["ok"] is False
        assert data["status_code"] == 429
        assert data["retry_after"] == "17"
        assert data["request_id"] == "req-err-429"
        assert data["trace_id"] == "trace-err-429"
        assert "[REDACTED]" in data["error"]
        assert "[REDACTED]" in data["raw_detail"]

        # Even if upstream echoes secret in a 200 completion, redact it.
        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200
        fake_gateway.state.next_status = 200
        fake_gateway.state.next_body = {
            "choices": [{"message": {"content": f"Oops {KEY_B} {PASSPHRASE}"}}]
        }
        ok = client.post(
            "/api/chat",
            json={"tenant": "B", "run_id": run_id, "prompt": "Echo"},
        )
        assert ok.status_code == 200
        assert_no_secrets(ok.text)
        assert "[REDACTED]" in ok.json()["content"]


def test_chat_rejects_non_active_tenant_with_409(fake_gateway):
    app = create_app(make_settings(fake_gateway.url))
    with TestClient(app) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]
        resp = client.post(
            "/api/chat",
            json={"tenant": "B", "run_id": run_id, "prompt": "Wrong tenant"},
        )
        assert resp.status_code == 409
        assert len(fake_gateway.state.requests) == 0


def test_chat_redacts_retry_after_header(fake_gateway):
    app = create_app(make_settings(fake_gateway.url))
    with TestClient(app) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]
        fake_gateway.state.next_status = 429
        fake_gateway.state.next_headers = {"Retry-After": f"wait-{KEY_A}"}
        fake_gateway.state.next_body = {"error": {"type": "rate_limit_exceeded"}}
        resp = client.post(
            "/api/chat",
            json={"tenant": "A", "run_id": run_id, "prompt": "Rate limited"},
        )
        assert resp.status_code == 429
        assert_no_secrets(resp.headers.get("retry-after", ""))
        assert_no_secrets(resp.text)
        assert "[REDACTED]" in resp.headers.get("retry-after", "")


def test_redact_handles_overlapping_secrets_longest_first():
    from ui.session import SessionManager

    mgr = SessionManager(
        passphrase="short",
        tenant_a_key="abc",
        tenant_b_key="abcdef",
        provision_token="abcdefghi",
    )
    assert mgr.redact("prefix abcdefghi abcdef abc suffix") == "prefix [REDACTED] [REDACTED] [REDACTED] suffix"
    assert mgr.known_secrets()[0] == "abcdefghi"
    # Also ensure overlapping extra secret longer than a known secret is redacted completely.
    assert mgr.redact("val=abc-extra-tail", extra=("abc-extra-tail",)) == "val=[REDACTED]"


def test_security_headers_and_same_origin_protection(fake_gateway):
    app = create_app(make_settings(fake_gateway.url))
    with TestClient(app) as client:
        health = client.get("/healthz")
        assert "default-src 'self'" in health.headers["content-security-policy"]
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["referrer-policy"] == "no-referrer"

        cross = client.post(
            "/api/login",
            json={"passphrase": PASSPHRASE},
            headers={"Origin": "https://evil.example"},
        )
        assert cross.status_code == 403

        same = client.post(
            "/api/login",
            json={"passphrase": PASSPHRASE},
            headers={"Origin": "http://testserver"},
        )
        assert same.status_code == 200
        assert same.headers["cache-control"] == "no-store"


def test_gateway_unreachable_returns_502_json():
    app = create_app(make_settings("http://127.0.0.1:1"))
    with TestClient(app) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]
        resp = client.post(
            "/api/chat",
            json={"tenant": "A", "run_id": run_id, "prompt": "Hello?"},
        )
        assert resp.status_code == 502
        assert_no_secrets(resp.text)
        data = resp.json()
        assert data["ok"] is False
        assert data["status_code"] == 502
        assert data["error"] == "Gateway unavailable"


def test_static_assets_serve_cleanly_without_secrets_or_prototype_chrome(fake_gateway):
    app = create_app(make_settings(fake_gateway.url))
    with TestClient(app) as client:
        for path in ("/", "/static/styles.css", "/static/app.js"):
            r = client.get(path)
            assert r.status_code == 200
            assert_no_secrets(r.text)
            assert "Prototype layout switcher" not in r.text
            assert "Sample data only" not in r.text
            assert "fixture-banner" not in r.text
            assert "default-src 'self'" in r.headers["content-security-policy"]


