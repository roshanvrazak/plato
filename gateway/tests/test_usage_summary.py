"""Integration tests for GET /v1/usage/summary against real Postgres, Redis,
and packaged gateway container.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import httpx

from gateway.budget import start_of_day_london_utc


def test_usage_summary_requires_authentication(gateway_env):
    resp = httpx.get(f"{gateway_env.gateway_url}/v1/usage/summary", timeout=10.0)
    assert resp.status_code == 401

    bad = httpx.get(
        f"{gateway_env.gateway_url}/v1/usage/summary",
        headers={"X-API-Key": "plato_invalid_key"},
        timeout=10.0,
    )
    assert bad.status_code == 401


def test_usage_summary_fresh_tenant_verified_zero(gateway_env):
    tenant_id, api_key = gateway_env.create_tenant(
        "summary-zero",
        models=["local-llama3", "local-llama3-simulated"],
        daily_budget_pence="0.35",
    )

    resp = httpx.get(
        f"{gateway_env.gateway_url}/v1/usage/summary",
        headers={"X-API-Key": api_key},
        timeout=10.0,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert api_key not in resp.text

    expected_start = start_of_day_london_utc(datetime.now(timezone.utc))
    parsed_start = datetime.fromisoformat(body["day_start_utc"])
    assert parsed_start == expected_start

    assert body["tenant_id"] == tenant_id
    assert body["tenant_name"] == "summary-zero"
    assert body["window"] == "europe_london_day"
    assert body["currency"] == "GBP_pence"
    assert body["spent_today_pence"] == "0.0000"
    assert body["daily_budget_pence"] == "0.3500"
    assert body["request_count"] == 0
    assert body["simulated_request_count"] == 0
    assert body["input_tokens"] == 0
    assert body["output_tokens"] == 0
    assert body["latest_request_id"] is None
    assert body["has_simulated_usage"] is False
    assert "simulated" in body["pricing_note"].lower()
    assert "zero" in body["pricing_note"].lower()


def test_usage_summary_reconciles_chat_stream_isolation_and_excludes_errors(gateway_env):
    tenant_a_id, key_a = gateway_env.create_tenant(
        "summary-a",
        models=["local-llama3"],
        daily_budget_pence="100.00",
    )
    tenant_b_id, key_b = gateway_env.create_tenant(
        "summary-b",
        models=["local-llama3", "local-llama3-simulated"],
        daily_budget_pence="5.00",
    )

    # Tenant A: 1 free local completion (100 in, 50 out -> 0.0000p)
    gateway_env.configure_upstream(
        next_usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
    )
    chat_a = httpx.post(
        f"{gateway_env.gateway_url}/v1/chat/completions",
        headers={"X-API-Key": key_a},
        json={
            "model": "local-llama3",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
        },
        timeout=10.0,
    )
    assert chat_a.status_code == 200
    req_a_id = chat_a.headers.get("x-request-id")
    assert req_a_id

    # Tenant B: 1 non-stream simulated chat (200 in, 100 out -> 0.20 + 0.20 = 0.4000p)
    gateway_env.configure_upstream(
        next_usage={"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300}
    )
    chat_b = httpx.post(
        f"{gateway_env.gateway_url}/v1/chat/completions",
        headers={"X-API-Key": key_b},
        json={
            "model": "local-llama3-simulated",
            "messages": [{"role": "user", "content": "hi b"}],
            "max_tokens": 100,
        },
        timeout=10.0,
    )
    assert chat_b.status_code == 200
    assert chat_b.headers.get("x-request-id")

    # Tenant B: 1 streaming simulated chat (50 in, 25 out -> 0.05 + 0.05 = 0.1000p)
    gateway_env.configure_upstream(
        next_mode="stream_split_usage",
        next_usage={"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75},
    )
    with httpx.stream(
        "POST",
        f"{gateway_env.gateway_url}/v1/chat/completions",
        headers={"X-API-Key": key_b},
        json={
            "model": "local-llama3-simulated",
            "messages": [{"role": "user", "content": "stream b"}],
            "max_tokens": 50,
            "stream": True,
        },
        timeout=10.0,
    ) as stream_b:
        assert stream_b.status_code == 200
        stream_b_req_id = stream_b.headers.get("x-request-id")
        stream_b_trace_id = stream_b.headers.get("x-trace-id")
        payload_text = stream_b.read().decode("utf-8")
    assert stream_b_req_id
    assert stream_b_trace_id
    assert "data: [DONE]" in payload_text

    # Tenant B: 1 failed upstream 500 error (must NOT count in spend, counts, tokens, or latest_request_id)
    gateway_env.configure_upstream(next_mode="http_error", next_status=500)
    err_b = httpx.post(
        f"{gateway_env.gateway_url}/v1/chat/completions",
        headers={"X-API-Key": key_b},
        json={
            "model": "local-llama3-simulated",
            "messages": [{"role": "user", "content": "fail b"}],
            "max_tokens": 50,
        },
        timeout=10.0,
    )
    assert err_b.status_code == 500

    # Verify DB usage rows reconcile exactly.
    rows_b = gateway_env.usage_rows(tenant_b_id)
    ok_rows_b = [r for r in rows_b if r["status_code"] < 400]
    err_rows_b = [r for r in rows_b if r["status_code"] >= 400]
    assert len(ok_rows_b) == 2
    assert len(err_rows_b) == 1
    db_sum_b = sum(Decimal(r["cost_pence"]) for r in ok_rows_b)
    assert db_sum_b == Decimal("0.5000")

    # Tenant A summary is strictly isolated from Tenant B.
    sum_a_resp = httpx.get(
        f"{gateway_env.gateway_url}/v1/usage/summary",
        headers={"X-API-Key": key_a},
        timeout=10.0,
    )
    assert sum_a_resp.status_code == 200
    sum_a = sum_a_resp.json()
    assert key_a not in sum_a_resp.text and key_b not in sum_a_resp.text
    assert sum_a["tenant_id"] == tenant_a_id
    assert sum_a["spent_today_pence"] == "0.0000"
    assert sum_a["daily_budget_pence"] == "100.0000"
    assert sum_a["request_count"] == 1
    assert sum_a["simulated_request_count"] == 0
    assert sum_a["input_tokens"] == 100
    assert sum_a["output_tokens"] == 50
    assert sum_a["latest_request_id"] == req_a_id
    assert sum_a["has_simulated_usage"] is False

    # Tenant B summary reconciles exact stored usage and points to the completed stream request ID.
    sum_b_resp = httpx.get(
        f"{gateway_env.gateway_url}/v1/usage/summary",
        headers={"X-API-Key": key_b},
        timeout=10.0,
    )
    assert sum_b_resp.status_code == 200
    sum_b = sum_b_resp.json()
    assert key_a not in sum_b_resp.text and key_b not in sum_b_resp.text
    assert sum_b["tenant_id"] == tenant_b_id
    assert sum_b["spent_today_pence"] == "0.5000"
    assert Decimal(sum_b["spent_today_pence"]) == db_sum_b
    assert sum_b["daily_budget_pence"] == "5.0000"
    assert sum_b["request_count"] == 2
    assert sum_b["simulated_request_count"] == 2
    assert sum_b["input_tokens"] == 250
    assert sum_b["output_tokens"] == 125
    assert sum_b["latest_request_id"] == stream_b_req_id
    assert sum_b["has_simulated_usage"] is True
