import json
import time
from decimal import Decimal

import httpx


def _wait_for_log(clean_env, predicate, timeout: float = 5.0) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events = []
        for line in clean_env.gateway_logs().splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        if any(predicate(e) for e in events):
            return events
        time.sleep(0.1)
    raise AssertionError(f"Expected log event not found within {timeout}s.\nLogs:\n{clean_env.gateway_logs()}")


def _wait_for_rows(clean_env, tenant_id: str, expected: int, timeout: float = 5.0) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rows = clean_env.usage_rows(tenant_id)
        if len(rows) >= expected:
            return rows
        time.sleep(0.1)
    return clean_env.usage_rows(tenant_id)


def _stream_post(url: str, api_key: str | None, body: dict) -> httpx.Response:
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["X-API-Key"] = api_key
    return httpx.post(f"{url}/v1/chat/completions", headers=headers, json={**body, "stream": True}, timeout=15.0)


def test_streaming_success_exact_framing_and_single_usage_row(clean_env):
    tid, key = clean_env.create_tenant(
        "stream-ok",
        models=["local-llama3-simulated"],
        daily_budget_pence="10.00",
    )
    clean_env.configure_upstream(next_usage={"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160})

    with httpx.stream(
        "POST",
        f"{clean_env.gateway_url}/v1/chat/completions",
        headers={"Content-Type": "application/json", "X-API-Key": key},
        json={"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        timeout=15.0,
    ) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]
        req_id = r.headers.get("X-Request-Id")
        assert req_id
        body = r.read().decode("utf-8")

    # Verify complete SSE framing and single [DONE]
    assert "data: [DONE]" in body
    assert body.count("data: [DONE]") == 1
    assert '"content": "hel"' in body or '"content":"hel"' in body
    assert '"content": "lo"' in body or '"content":"lo"' in body

    # Verify upstream received stream=True and stream_options.include_usage=True
    up_reqs = clean_env.upstream_stats()["requests"]
    assert len(up_reqs) == 1
    assert up_reqs[0]["stream"] is True
    assert up_reqs[0]["stream_options"] == {"include_usage": True}

    # Verify exactly one Postgres usage row with exact simulated decimal pence:
    # 120 * 1.00/1k + 40 * 2.00/1k = 0.1200 + 0.0800 = 0.2000
    rows = clean_env.usage_rows(tid)
    assert len(rows) == 1
    assert rows[0] == {
        "model": "local-llama3-simulated",
        "input_tokens": 120,
        "output_tokens": 40,
        "cost_pence": "0.2000",
        "status_code": 200,
    }
    stored_req_id = clean_env.psql(f"SELECT request_id FROM usage_log WHERE tenant_id = '{tid}';")
    assert stored_req_id == req_id


def test_streaming_shared_policies_reject_before_stream_and_upstream(clean_env):
    # 401 missing/invalid key
    assert _stream_post(clean_env.gateway_url, None, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}]}).status_code == 401
    assert _stream_post(clean_env.gateway_url, "plato_invalid", {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}]}).status_code == 401

    # 403 disallowed model (does not consume bucket)
    tid_a, key_a = clean_env.create_tenant(
        "stream-pol-a",
        models=["local-llama3", "local-llama3-simulated"],
        req_capacity=1,
        req_refill_per_sec="0.01",
    )
    r_403 = _stream_post(clean_env.gateway_url, key_a, {"model": "anthropic/claude-3-5-sonnet-20241022", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
    assert r_403.status_code == 403
    assert "application/json" in r_403.headers["content-type"]

    # 429 request bucket
    assert _stream_post(clean_env.gateway_url, key_a, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}).status_code == 200
    r_req = _stream_post(clean_env.gateway_url, key_a, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10})
    assert r_req.status_code == 429
    assert "application/json" in r_req.headers["content-type"]
    assert r_req.json()["error"]["type"] == "rate_limit_exceeded"
    assert r_req.json()["error"]["bucket"] == "requests"
    assert int(r_req.headers["Retry-After"]) >= 1

    # 429 token bucket
    _, key_tok = clean_env.create_tenant(
        "stream-pol-tok",
        models=["local-llama3"],
        req_capacity=10,
        token_capacity=20,
        token_refill_per_sec="0.01",
    )
    r_tok = _stream_post(clean_env.gateway_url, key_tok, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100})
    assert r_tok.status_code == 429
    assert r_tok.json()["error"]["type"] == "rate_limit_exceeded"
    assert r_tok.json()["error"]["bucket"] == "tokens"

    # 429 rolling token allowance
    tid_allow, key_allow = clean_env.create_tenant("stream-pol-allow", models=["local-llama3"], budget=10)
    clean_env.psql(
        "INSERT INTO usage_log (tenant_id, model, input_tokens, output_tokens, cost_pence, status_code) "
        f"VALUES ('{tid_allow}', 'local-llama3', 10, 5, 0, 200);"
    )
    r_allow = _stream_post(clean_env.gateway_url, key_allow, {"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5})
    assert r_allow.status_code == 429
    assert r_allow.json()["error"]["type"] == "token_allowance_exceeded"
    assert int(r_allow.headers["Retry-After"]) >= 1

    # 429 London-day spend budget
    tid_spend, key_spend = clean_env.create_tenant("stream-pol-spend", models=["local-llama3-simulated"], daily_budget_pence="0.05")
    r_spend = _stream_post(clean_env.gateway_url, key_spend, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100})
    assert r_spend.status_code == 429
    assert "application/json" in r_spend.headers["content-type"]
    assert r_spend.json()["error"]["type"] == "daily_budget_exceeded"
    assert int(r_spend.headers["Retry-After"]) >= 1

    # Only the single authorized stream_pol_a request ever reached the upstream
    assert clean_env.upstream_stats()["count"] == 1
    assert len(clean_env.usage_rows(tid_a)) == 1


def test_streaming_split_usage_line_parsed_accurately(clean_env):
    tid, key = clean_env.create_tenant("stream-split", models=["local-llama3-simulated"], daily_budget_pence="10.00")
    clean_env.configure_upstream(
        next_mode="stream_split_usage",
        next_usage={"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
    )
    r = _stream_post(clean_env.gateway_url, key, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert r.text.count("data: [DONE]") == 1
    # Verify the split JSON line was NOT duplicated on the wire
    assert r.text.count('"prompt_tokens"') == 1
    rows = clean_env.usage_rows(tid)
    assert len(rows) == 1
    # 200 * 1.00/1k + 100 * 2.00/1k = 0.4000 pence
    assert rows[0]["input_tokens"] == 200
    assert rows[0]["output_tokens"] == 100
    assert rows[0]["cost_pence"] == "0.4000"


def test_streaming_duplicate_terminal_events_record_once(clean_env):
    tid, key = clean_env.create_tenant("stream-dup", models=["local-llama3-simulated"], daily_budget_pence="10.00")
    clean_env.configure_upstream(
        next_mode="stream_duplicate_usage",
        next_usage={"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
    )
    r = _stream_post(clean_env.gateway_url, key, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    # Exactly one [DONE] forwarded to client
    assert r.text.count("data: [DONE]") == 1
    # Exactly one usage row written (no double counting!)
    rows = clean_env.usage_rows(tid)
    assert len(rows) == 1
    assert rows[0]["input_tokens"] == 80
    assert rows[0]["output_tokens"] == 20
    assert rows[0]["cost_pence"] == "0.1200"


def test_streaming_upstream_http_error_before_start(clean_env):
    tid, key = clean_env.create_tenant("stream-err-http", models=["local-llama3-simulated"], daily_budget_pence="10.00")
    clean_env.configure_upstream(next_mode="http_error", next_status=503)
    r = _stream_post(clean_env.gateway_url, key, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503
    assert "text/event-stream" not in r.headers.get("content-type", "")
    rows = clean_env.usage_rows(tid)
    assert len(rows) == 1
    assert rows[0]["status_code"] == 503
    assert rows[0]["input_tokens"] == 0
    assert rows[0]["output_tokens"] == 0
    assert Decimal(rows[0]["cost_pence"]) == Decimal("0")
    _wait_for_log(
        clean_env,
        lambda e: e.get("event") == "plato.stream.error" and e.get("has_final_usage") is False,
    )


def test_streaming_upstream_drop_midway_emits_telemetry_without_estimated_spend(clean_env):
    tid, key = clean_env.create_tenant("stream-drop", models=["local-llama3-simulated"], daily_budget_pence="10.00")
    clean_env.configure_upstream(next_mode="stream_error_midway")
    try:
        r = _stream_post(clean_env.gateway_url, key, {"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}]})
        _ = r.text
    except httpx.HTTPError:
        pass
    _wait_for_log(
        clean_env,
        lambda e: e.get("event") in ("plato.stream.error", "plato.stream.interrupted")
        and e.get("tenant") == "stream-drop"
        and e.get("has_final_usage") is False,
    )
    rows = clean_env.usage_rows(tid)
    assert all(Decimal(row["cost_pence"]) == Decimal("0") for row in rows)
    assert all(row["status_code"] >= 400 for row in rows)


def test_client_disconnect_before_final_totals_adds_no_spend(clean_env):
    tid, key = clean_env.create_tenant("stream-disc-before", models=["local-llama3-simulated"], daily_budget_pence="10.00")
    clean_env.configure_upstream(next_mode="stream_slow_no_usage")

    with httpx.stream(
        "POST",
        f"{clean_env.gateway_url}/v1/chat/completions",
        headers={"Content-Type": "application/json", "X-API-Key": key},
        json={"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        timeout=15.0,
    ) as r:
        assert r.status_code == 200
        for chunk in r.iter_bytes():
            if b"part" in chunk:
                break  # disconnect before final totals arrive

    _wait_for_log(
        clean_env,
        lambda e: e.get("event") == "plato.stream.interrupted"
        and e.get("tenant") == "stream-disc-before"
        and e.get("reason") == "client_disconnect"
        and e.get("has_final_usage") is False,
    )
    assert clean_env.usage_rows(tid) == []


def test_client_disconnect_after_final_totals_records_exact_usage_once(clean_env):
    tid, key = clean_env.create_tenant("stream-disc-after", models=["local-llama3-simulated"], daily_budget_pence="10.00")
    clean_env.configure_upstream(
        next_mode="stream_slow_after_usage",
        next_usage={"prompt_tokens": 150, "completion_tokens": 75, "total_tokens": 225},
    )

    with httpx.stream(
        "POST",
        f"{clean_env.gateway_url}/v1/chat/completions",
        headers={"Content-Type": "application/json", "X-API-Key": key},
        json={"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        timeout=15.0,
    ) as r:
        assert r.status_code == 200
        seen = b""
        for chunk in r.iter_bytes():
            seen += chunk
            if b'"completion_tokens": 75' in seen or b'"completion_tokens":75' in seen:
                break  # disconnect AFTER final totals arrived, BEFORE [DONE]

    rows = _wait_for_rows(clean_env, tid, expected=1)
    assert len(rows) == 1
    # 150 * 1.00/1k + 75 * 2.00/1k = 0.1500 + 0.1500 = 0.3000 pence
    assert rows[0] == {
        "model": "local-llama3-simulated",
        "input_tokens": 150,
        "output_tokens": 75,
        "cost_pence": "0.3000",
        "status_code": 200,
    }
    _wait_for_log(
        clean_env,
        lambda e: e.get("event") == "plato.stream.interrupted"
        and e.get("tenant") == "stream-disc-after"
        and e.get("reason") == "client_disconnect_after_usage"
        and e.get("has_final_usage") is True,
    )
