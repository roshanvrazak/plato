"""Integration tests for issue #25: shared request allowance, embedding admission
caps, deadlines (504), upstream failures (503), and telemetry hygiene.
"""
from __future__ import annotations

import asyncio
import secrets
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from conftest import GatewayEnv, _free_port, _run, _wait_http


def _upload(
    base_url: str,
    api_key: str,
    index: str,
    filename: str,
    content: bytes,
    content_type: str = "text/plain",
) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/rag/indices/{index}/documents",
        headers={"X-API-Key": api_key},
        files={"file": (filename, content, content_type)},
        timeout=30.0,
    )


def test_rag_shares_request_allowance_and_leaves_chat_accounting_unchanged(gateway_env: GatewayEnv):
    id_a, key_a = gateway_env.create_tenant(
        "tenant-a",
        req_capacity=2,
        req_refill_per_sec="0.01",
        token_capacity=5000,
        daily_budget_pence="0.50",
    )

    # First RAG request: upload (consumes 1 request token)
    r1 = _upload(gateway_env.gateway_url, key_a, "handbook", "a.txt", b"Alpha policy text.")
    assert r1.status_code == 201, r1.text

    # Second RAG request: query (consumes 2nd request token)
    r2 = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "Alpha policy"},
    )
    assert r2.status_code == 200, r2.text

    # Third request (RAG query) hits the exact shared 429 response
    r3 = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "Alpha policy"},
    )
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1
    assert r3.json()["error"]["type"] == "rate_limit_exceeded"
    assert r3.json()["error"]["bucket"] == "requests"

    # Chat request from the same Tenant is also blocked by the same exhausted request bucket
    r_chat = httpx.post(
        f"{gateway_env.gateway_url}/v1/chat/completions",
        headers={"X-API-Key": key_a},
        json={"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_chat.status_code == 429
    assert r_chat.json()["error"]["type"] == "rate_limit_exceeded"
    assert r_chat.json()["error"]["bucket"] == "requests"

    # RAG did not touch chat usage_log or token bucket
    assert gateway_env.usage_rows(id_a) == []
    tok_bucket = _run(["docker", "exec", gateway_env.redis_container, "redis-cli", "EXISTS", f"rl:tok:{id_a}"]).stdout.strip()
    assert tok_bucket == "0"


def test_embedding_admission_caps_1_per_tenant_and_2_per_gateway_and_releases(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a", req_capacity=20)
    _, key_b = gateway_env.create_tenant("tenant-b", req_capacity=20)
    _, key_c = gateway_env.create_tenant("tenant-c", req_capacity=20)

    # Seed one document per Tenant first
    for key, label in ((key_a, "alpha"), (key_b, "bravo"), (key_c, "charlie")):
        assert _upload(gateway_env.gateway_url, key, "idx", "doc.txt", f"{label} content".encode()).status_code == 201

    gateway_env.reset_upstream()
    gateway_env.configure_upstream(embed_delay_s=0.8)

    def do_query(key: str) -> tuple[int, str, float]:
        t0 = time.monotonic()
        r = httpx.post(
            f"{gateway_env.gateway_url}/v1/rag/indices/idx/query",
            headers={"X-API-Key": key},
            json={"q": "content"},
            timeout=15.0,
        )
        return r.status_code, r.text, time.monotonic() - t0

    # Same Tenant concurrent burst: exactly 1 admitted, 1 immediately rejected with 503 (no queue)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(do_query, key_a)
        time.sleep(0.1)
        f2 = pool.submit(do_query, key_a)
        res1, res2 = f1.result(), f2.result()

    statuses = sorted([res1[0], res2[0]])
    assert statuses == [200, 503], (res1, res2)
    rejected = res1 if res1[0] == 503 else res2
    assert "embedding_saturated" in rejected[1]
    assert rejected[2] < 0.5, f"Expected immediate no-queue rejection, got {rejected[2]:.2f}s"

    # Three different Tenants simultaneously: exactly 2 admitted, 1 immediately rejected with 503
    gateway_env.reset_upstream()
    gateway_env.configure_upstream(embed_delay_s=0.8)
    with ThreadPoolExecutor(max_workers=3) as pool:
        fa = pool.submit(do_query, key_a)
        fb = pool.submit(do_query, key_b)
        time.sleep(0.1)
        fc = pool.submit(do_query, key_c)
        ra, rb, rc = fa.result(), fb.result(), fc.result()

    tri = sorted([ra[0], rb[0], rc[0]])
    assert tri == [200, 200, 503], (ra, rb, rc)
    assert gateway_env.upstream_stats()["embed_max_active"] <= 2

    # Capacity released after completion: follow-up succeeds for all Tenants
    gateway_env.configure_upstream(embed_delay_s=0.0)
    assert do_query(key_a)[0] == 200
    assert do_query(key_b)[0] == 200
    assert do_query(key_c)[0] == 200


def test_embedding_upstream_failures_return_503_and_release_capacity(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a", req_capacity=20)
    assert _upload(gateway_env.gateway_url, key_a, "idx", "doc.txt", b"Stable data.").status_code == 201

    for cfg in (
        {"embed_mode": "http_error", "embed_status": 500},
        {"embed_mode": "bad_dim"},
        {"embed_mode": "bad_count"},
        {"embed_mode": "bad_json"},
    ):
        gateway_env.configure_upstream(**cfg)
        r = httpx.post(
            f"{gateway_env.gateway_url}/v1/rag/indices/idx/query",
            headers={"X-API-Key": key_a},
            json={"q": "stable"},
        )
        assert r.status_code == 503, (cfg, r.text)
        assert r.json()["detail"]["code"] == "embedding_unavailable"

    # Slot must have been released after every failure
    gateway_env.configure_upstream(embed_mode="ok")
    r_ok = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/idx/query",
        headers={"X-API-Key": key_a},
        json={"q": "stable"},
    )
    assert r_ok.status_code == 200


def test_embedding_gate_releases_on_cancellation():
    from gateway.rag import EmbeddingGate

    gate = EmbeddingGate(max_per_tenant=1, max_per_gateway=2)

    async def cancel_holder():
        async with gate.slot("t1"):
            assert gate.active_total == 1
            assert gate.active_for("t1") == 1
            await asyncio.sleep(10)

    async def run():
        task = asyncio.create_task(cancel_holder())
        await asyncio.sleep(0.02)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        assert gate.active_total == 0
        assert gate.active_for("t1") == 0
        assert gate.try_acquire("t1") is True
        gate.release("t1")

    asyncio.run(run())


def test_upload_and_query_deadlines_return_504_and_release_slot(gateway_env: GatewayEnv):
    # Verify documented defaults first
    from gateway.settings import Settings
    defaults = Settings()
    assert defaults.rag_upload_timeout_seconds == 60.0
    assert defaults.rag_query_timeout_seconds == 15.0

    # Launch a temporary gateway container with short deadlines on the same test network
    img = _run(["docker", "inspect", "-f", "{{.Config.Image}}", gateway_env.gateway_container]).stdout.strip()
    net = _run(["docker", "inspect", "-f", "{{range $k, $v := .NetworkSettings.Networks}}{{$k}}{{end}}", gateway_env.gateway_container]).stdout.strip()
    gw_env_list = _run(["docker", "inspect", "-f", "{{range .Config.Env}}{{println .}}{{end}}", gateway_env.gateway_container]).stdout.splitlines()
    env_map = dict(line.split("=", 1) for line in gw_env_list if "=" in line)

    short_gw = f"plato-test-gw-to-{secrets.token_hex(3)}"
    port = _free_port()
    try:
        _run([
            "docker", "run", "-d", "--rm", "--name", short_gw, "--network", net,
            "-p", f"127.0.0.1:{port}:8000",
            "-e", f"DATABASE_URL={env_map['DATABASE_URL']}",
            "-e", f"REDIS_URL={env_map['REDIS_URL']}",
            "-e", f"LITELLM_URL={env_map['LITELLM_URL']}",
            "-e", f"LITELLM_API_KEY={env_map['LITELLM_API_KEY']}",
            "-e", f"OLLAMA_URL={env_map['OLLAMA_URL']}",
            "-e", "OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317",
            "-e", "RAG_UPLOAD_TIMEOUT_SECONDS=0.5",
            "-e", "RAG_QUERY_TIMEOUT_SECONDS=0.5",
            img,
        ])
        short_url = f"http://127.0.0.1:{port}"
        _wait_http(f"{short_url}/healthz")

        _, key_a = gateway_env.create_tenant("tenant-deadline", req_capacity=20)

        # Upload deadline -> 504, no index created
        gateway_env.configure_upstream(embed_delay_s=1.2)
        ru = _upload(short_url, key_a, "timeout-idx", "slow.txt", b"Timeout upload content.")
        assert ru.status_code == 504, ru.text
        assert ru.json()["detail"]["code"] == "rag_deadline_exceeded"
        assert gateway_env.psql("SELECT COUNT(*) FROM rag_indices;") == "0"

        # Slot released: fast upload succeeds immediately after timeout
        gateway_env.configure_upstream(embed_delay_s=0.0)
        r_ok = _upload(short_url, key_a, "timeout-idx", "fast.txt", b"Fast indexed content.")
        assert r_ok.status_code == 201, r_ok.text

        # Query deadline -> 504
        gateway_env.configure_upstream(embed_delay_s=1.2)
        rq = httpx.post(
            f"{short_url}/v1/rag/indices/timeout-idx/query",
            headers={"X-API-Key": key_a},
            json={"q": "fast indexed"},
            timeout=10.0,
        )
        assert rq.status_code == 504, rq.text
        assert rq.json()["detail"]["code"] == "rag_deadline_exceeded"

        # Slot released: fast query succeeds immediately after timeout
        gateway_env.configure_upstream(embed_delay_s=0.0)
        rq_ok = httpx.post(
            f"{short_url}/v1/rag/indices/timeout-idx/query",
            headers={"X-API-Key": key_a},
            json={"q": "fast indexed"},
            timeout=10.0,
        )
        assert rq_ok.status_code == 200
    finally:
        _run(["docker", "rm", "-f", short_gw], check=False)


def test_telemetry_excludes_document_contents_filenames_and_queries(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-telemetry", req_capacity=30)

    secret_filename = "SECRET_FILENAME_9X7K.txt"
    secret_content = "CONFIDENTIAL_BODY_TOKEN_M84Q payload for testing telemetry."
    secret_query = "PRIVATE_QUERY_MARKER_Z29W"

    # Success upload + query
    assert _upload(gateway_env.gateway_url, key_a, "tel-idx", secret_filename, secret_content.encode()).status_code == 201
    assert httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/tel-idx/query",
        headers={"X-API-Key": key_a},
        json={"q": secret_query},
    ).status_code == 200

    # Rejected upload (415, 422) and failed upload (503)
    assert _upload(
        gateway_env.gateway_url, key_a, "tel-idx", "SECRET_UNSUP_NAME_U91.png", b"\x89PNG", "image/png"
    ).status_code == 415
    assert _upload(
        gateway_env.gateway_url, key_a, "tel-idx", "SECRET_BAD_PDF_NAME.pdf", b"not a pdf", "application/pdf"
    ).status_code == 422
    gateway_env.configure_upstream(embed_mode="http_error", embed_status=500)
    assert _upload(
        gateway_env.gateway_url, key_a, "tel-idx", "SECRET_FAIL_NAME_R12.txt",
        b"SECRET_FAIL_BODY_K55P",
    ).status_code == 503
    assert httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/tel-idx/query",
        headers={"X-API-Key": key_a},
        json={"q": "SECRET_FAIL_QUERY_J88V"},
    ).status_code == 503

    logs = gateway_env.gateway_logs()
    for sentinel in (
        secret_filename,
        "CONFIDENTIAL_BODY_TOKEN_M84Q",
        secret_query,
        "SECRET_UNSUP_NAME_U91.png",
        "SECRET_BAD_PDF_NAME.pdf",
        "SECRET_FAIL_NAME_R12.txt",
        "SECRET_FAIL_BODY_K55P",
        "SECRET_FAIL_QUERY_J88V",
    ):
        assert sentinel not in logs, f"Sensitive sentinel leaked to gateway logs: {sentinel}"
