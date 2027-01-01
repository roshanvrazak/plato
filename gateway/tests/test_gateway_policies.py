from datetime import datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import httpx

LONDON = ZoneInfo("Europe/London")


def _chat(url: str, api_key: str | None, body: dict) -> httpx.Response:
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["X-API-Key"] = api_key
    return httpx.post(f"{url}/v1/chat/completions", headers=headers, json=body, timeout=15.0)


def test_auth_rejections_do_not_contact_upstream(clean_env):
    r_missing = _chat(clean_env.gateway_url, None, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}]})
    r_invalid = _chat(clean_env.gateway_url, "plato_bad_key", {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}]})
    assert r_missing.status_code == 401
    assert r_invalid.status_code == 401
    assert clean_env.upstream_stats()["count"] == 0


def test_disallowed_model_returns_403_without_consuming_bucket_or_upstream(clean_env):
    _, key_a = clean_env.create_tenant(
        "tenant-a",
        models=["local-llama3"],
        req_capacity=1,
        req_refill_per_sec="0.01",
    )
    # Disallowed model rejected twice must still return 403 and must NOT drain req_capacity=1
    for _ in range(2):
        r = _chat(clean_env.gateway_url, key_a, {"model": "anthropic/claude-3-5-sonnet-20241022", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
        assert r.status_code == 403
    assert clean_env.upstream_stats()["count"] == 0

    # Allowed request still succeeds because disallowed requests didn't consume the bucket
    r_ok = _chat(clean_env.gateway_url, key_a, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
    assert r_ok.status_code == 200
    assert clean_env.upstream_stats()["count"] == 1


def test_request_and_token_buckets_independent_and_isolated(clean_env):
    # Request-bucket tenant: req_capacity=1, plenty of tokens
    _, key_req = clean_env.create_tenant(
        "tenant-req",
        req_capacity=1,
        req_refill_per_sec="0.01",
        token_capacity=5000,
        token_refill_per_sec="100",
    )
    # Token-bucket tenant: plenty of requests, tight token_capacity
    _, key_tok = clean_env.create_tenant(
        "tenant-tok",
        req_capacity=10,
        req_refill_per_sec="1",
        token_capacity=50,
        token_refill_per_sec="0.01",
    )

    assert _chat(clean_env.gateway_url, key_req, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}).status_code == 200
    r_req_429 = _chat(clean_env.gateway_url, key_req, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
    assert r_req_429.status_code == 429
    assert int(r_req_429.headers["Retry-After"]) >= 1
    assert r_req_429.json()["error"]["type"] == "rate_limit_exceeded"
    assert r_req_429.json()["error"]["bucket"] == "requests"
    assert clean_env.upstream_stats()["count"] == 1

    # Tenant B (token bucket) is completely unaffected by tenant-req's rejection
    r_tok_429 = _chat(clean_env.gateway_url, key_tok, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100})
    assert r_tok_429.status_code == 429
    assert int(r_tok_429.headers["Retry-After"]) >= 1
    assert r_tok_429.json()["error"]["type"] == "rate_limit_exceeded"
    assert r_tok_429.json()["error"]["bucket"] == "tokens"
    assert clean_env.upstream_stats()["count"] == 1

    # Smaller request within token_capacity succeeds for tenant-tok
    r_tok_ok = _chat(clean_env.gateway_url, key_tok, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
    assert r_tok_ok.status_code == 200
    assert clean_env.upstream_stats()["count"] == 2


def test_free_and_simulated_aliases_and_distinct_spend_rejection(clean_env):
    tid_a, key_a = clean_env.create_tenant(
        "tenant-spend-a",
        models=["local-llama3", "local-llama3-simulated"],
        budget=100000,
        daily_budget_pence="0.30",
        req_capacity=20,
        token_capacity=10000,
    )
    tid_b, key_b = clean_env.create_tenant(
        "tenant-free-b",
        models=["local-llama3", "local-llama3-simulated"],
        budget=100000,
        daily_budget_pence="10.00",
        req_capacity=20,
        token_capacity=10000,
    )

    clean_env.configure_upstream(next_usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150})
    # Free alias records zero cost
    r_free = _chat(clean_env.gateway_url, key_a, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50})
    assert r_free.status_code == 200

    # Simulated alias: 100 * 1.00/1k + 50 * 2.00/1k = 0.2000 pence
    r_sim = _chat(clean_env.gateway_url, key_a, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20})
    assert r_sim.status_code == 200

    # Next request's preflight estimate pushes spent (0.20) + est (0.101) > 0.30 -> daily_budget_exceeded
    r_budget = _chat(clean_env.gateway_url, key_a, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50})
    assert r_budget.status_code == 429
    assert int(r_budget.headers["Retry-After"]) >= 1
    err = r_budget.json()["error"]
    assert err["type"] == "daily_budget_exceeded"
    assert err["reason"] == "budget_exhausted"
    assert Decimal(str(err["spent_today_pence"])) == Decimal("0.2")
    assert Decimal(str(err["budget_pence"])) == Decimal("0.3")
    assert clean_env.upstream_stats()["count"] == 2

    # Tenant B is completely unaffected
    r_b = _chat(clean_env.gateway_url, key_b, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50})
    assert r_b.status_code == 200
    assert clean_env.upstream_stats()["count"] == 3

    rows_a = clean_env.usage_rows(tid_a)
    assert [(r["model"], r["cost_pence"], r["status_code"]) for r in rows_a] == [
        ("local-llama3", "0.0000", 200),
        ("local-llama3-simulated", "0.2000", 200),
    ]
    rows_b = clean_env.usage_rows(tid_b)
    assert [(r["model"], r["cost_pence"], r["status_code"]) for r in rows_b] == [
        ("local-llama3-simulated", "0.2000", 200),
    ]


def test_rolling_token_allowance_vs_london_day_boundary(clean_env):
    tid, key = clean_env.create_tenant(
        "tenant-window",
        models=["local-llama3", "local-llama3-simulated"],
        budget=100,
        daily_budget_pence="0.50",
        req_capacity=20,
        token_capacity=10000,
    )
    now_london = datetime.now(LONDON)
    london_midnight_utc = now_london.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    # 5 minutes before London midnight is YESTERDAY in London, yet within the rolling 24h window!
    just_before_midnight = london_midnight_utc - timedelta(minutes=5)
    # 25 hours ago is outside both windows
    older_than_24h = datetime.now(timezone.utc) - timedelta(hours=25)

    # Older than 24h: counts toward NEITHER rolling tokens NOR London-day spend
    clean_env.psql(
        "INSERT INTO usage_log (tenant_id, model, input_tokens, output_tokens, cost_pence, status_code, created_at) "
        f"VALUES ('{tid}', 'local-llama3-simulated', 500, 500, 10.0000, 200, '{older_than_24h.isoformat()}');"
    )
    r_ok = _chat(clean_env.gateway_url, key, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
    assert r_ok.status_code == 200

    # Insert a row 5 minutes before today's London midnight: cost=10.00p (yesterday!), tokens=100 (within rolling 24h!)
    clean_env.psql(
        "INSERT INTO usage_log (tenant_id, model, input_tokens, output_tokens, cost_pence, status_code, created_at) "
        f"VALUES ('{tid}', 'local-llama3-simulated', 60, 40, 10.0000, 200, '{just_before_midnight.isoformat()}');"
    )
    # Hits rolling token allowance (distinct from rate_limit_exceeded and daily_budget_exceeded)
    r_tok_allow = _chat(clean_env.gateway_url, key, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
    assert r_tok_allow.status_code == 429
    assert int(r_tok_allow.headers["Retry-After"]) >= 1
    assert r_tok_allow.json()["error"]["type"] == "token_allowance_exceeded"
    assert r_tok_allow.json()["error"]["reason"] == "rolling_token_budget_exhausted"

    # Raising rolling token budget lets a request through even though yesterday's 10.00p row is < 24h old!
    clean_env.psql(f"UPDATE tenants SET daily_token_budget = 100000 WHERE id = '{tid}';")
    r_after_raise = _chat(clean_env.gateway_url, key, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
    assert r_after_raise.status_code == 200
