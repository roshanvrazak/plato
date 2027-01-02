"""Integration tests for POST /internal/demo/tenants scoped demo provisioning."""
from __future__ import annotations

import json
import secrets
import subprocess
import time
from typing import Iterator

import httpx
import pytest

from conftest import GatewayEnv, _free_port, _run, _wait_http

PROVISION_TOKEN = "demo-provision-test-secret-token"


@pytest.fixture(scope="module")
def provision_gateway(gateway_env: GatewayEnv) -> Iterator[tuple[str, str]]:
    """Start a sibling gateway container sharing gateway_env's DB/Redis/upstream
    with DEMO_PROVISION_TOKEN enabled.
    """
    info = json.loads(_run(["docker", "inspect", gateway_env.gateway_container]).stdout)[0]
    image = info["Config"]["Image"]
    network = next(iter(info["NetworkSettings"]["Networks"].keys()))
    env_args: list[str] = []
    for line in info["Config"]["Env"]:
        if line.startswith(("DATABASE_URL=", "REDIS_URL=", "LITELLM_URL=", "LITELLM_API_KEY=", "OLLAMA_URL=", "OTEL_EXPORTER_OTLP_ENDPOINT=")):
            env_args.extend(["-e", line])
    env_args.extend(["-e", f"DEMO_PROVISION_TOKEN={PROVISION_TOKEN}"])

    name = f"plato-test-gw-prov-{secrets.token_hex(4)}"
    port = _free_port()
    try:
        _run([
            "docker", "run", "-d", "--rm", "--name", name, "--network", network,
            "-p", f"127.0.0.1:{port}:8000",
            *env_args,
            image,
        ])
        url = f"http://127.0.0.1:{port}"
        _wait_http(f"{url}/healthz")
        yield url, name
    finally:
        _run(["docker", "rm", "-f", name], check=False)


def test_provision_endpoint_disabled_when_token_unset(gateway_env: GatewayEnv):
    r = httpx.post(
        f"{gateway_env.gateway_url}/internal/demo/tenants",
        json={"role": "A", "run_id": "run-2"},
        headers={"X-Demo-Provision-Token": PROVISION_TOKEN},
        timeout=5.0,
    )
    assert r.status_code == 404


def test_provision_rejects_missing_or_wrong_token(provision_gateway: tuple[str, str]):
    url, _ = provision_gateway

    r_missing = httpx.post(
        f"{url}/internal/demo/tenants",
        json={"role": "A", "run_id": "run-2"},
        timeout=5.0,
    )
    assert r_missing.status_code == 401

    r_wrong = httpx.post(
        f"{url}/internal/demo/tenants",
        json={"role": "A", "run_id": "run-2"},
        headers={"X-Demo-Provision-Token": "wrong-token"},
        timeout=5.0,
    )
    assert r_wrong.status_code == 401


@pytest.mark.parametrize(
    "payload",
    [
        {"role": "C", "run_id": "run-2"},
        {"role": "A", "run_id": ""},
        {"role": "A", "run_id": "INVALID UPPER"},
        {"role": "A", "run_id": "../escape"},
        {"role": "A", "run_id": "a" * 42},
        {"run_id": "run-2"},
        {"role": "A"},
    ],
)
def test_provision_validates_role_and_run_id(provision_gateway: tuple[str, str], payload: dict):
    url, _ = provision_gateway
    r = httpx.post(
        f"{url}/internal/demo/tenants",
        json=payload,
        headers={"X-Demo-Provision-Token": PROVISION_TOKEN},
        timeout=5.0,
    )
    assert r.status_code == 422


def test_provision_creates_exact_profiles_preserves_existing_and_authenticates(
    gateway_env: GatewayEnv,
    provision_gateway: tuple[str, str],
):
    url, container = provision_gateway

    # Seed an existing tenant with usage and verify provisioning leaves it untouched.
    old_id, old_key = gateway_env.create_tenant("existing-tenant-run1", models=["local-llama3"])
    old_chat = httpx.post(
        f"{gateway_env.gateway_url}/v1/chat/completions",
        headers={"X-API-Key": old_key},
        json={"model": "local-llama3", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
        timeout=10.0,
    )
    assert old_chat.status_code == 200
    old_usage_before = gateway_env.usage_rows(old_id)
    assert len(old_usage_before) == 1

    headers = {"X-Demo-Provision-Token": PROVISION_TOKEN}
    res_a = httpx.post(f"{url}/internal/demo/tenants", json={"role": "A", "run_id": "run-2"}, headers=headers, timeout=5.0)
    res_b = httpx.post(f"{url}/internal/demo/tenants", json={"role": "B", "run_id": "run-2"}, headers=headers, timeout=5.0)
    res_a2 = httpx.post(f"{url}/internal/demo/tenants", json={"role": "A", "run_id": "run-2"}, headers=headers, timeout=5.0)

    assert res_a.status_code == 201
    assert res_b.status_code == 201
    assert res_a2.status_code == 201

    a = res_a.json()
    b = res_b.json()
    a2 = res_a2.json()

    assert a["role"] == "A"
    assert a["run_id"] == "run-2"
    assert a["name"].startswith("demo-run-2-a-")
    assert a["api_key"].startswith("plato_")
    assert a["allowed_models"] == ["local-llama3"]
    assert a["daily_budget_pence"] == "100.0000"
    assert a["req_capacity"] == 20
    assert a["token_capacity"] == 450

    assert b["role"] == "B"
    assert b["run_id"] == "run-2"
    assert b["name"].startswith("demo-run-2-b-")
    assert b["api_key"].startswith("plato_")
    assert b["allowed_models"] == ["local-llama3", "local-llama3-simulated"]
    assert b["daily_budget_pence"] == "0.3500"
    assert b["req_capacity"] == 20
    assert b["token_capacity"] == 10000

    # Unique across repeated calls for the same role and run_id.
    assert a2["tenant_id"] != a["tenant_id"]
    assert a2["name"] != a["name"]
    assert a2["api_key"] != a["api_key"]

    # Confirm exact DB policy parameters (including refill rates and rolling token budget).
    row_a = gateway_env.psql(
        f"SELECT daily_token_budget, daily_budget_pence, req_capacity, req_refill_per_sec, token_capacity, token_refill_per_sec "
        f"FROM tenants WHERE id = '{a['tenant_id']}';"
    )
    assert row_a == "100000|100.0000|20|1|450|0.05"

    row_b = gateway_env.psql(
        f"SELECT daily_token_budget, daily_budget_pence, req_capacity, req_refill_per_sec, token_capacity, token_refill_per_sec "
        f"FROM tenants WHERE id = '{b['tenant_id']}';"
    )
    assert row_b == "100000|0.3500|20|1|10000|100"

    # Existing tenant and its usage history remain intact.
    assert gateway_env.usage_rows(old_id) == old_usage_before

    # Provisioned keys authenticate immediately on /v1/chat/completions.
    chat_a = httpx.post(
        f"{url}/v1/chat/completions",
        headers={"X-API-Key": a["api_key"]},
        json={"model": "local-llama3", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 32},
        timeout=10.0,
    )
    assert chat_a.status_code == 200

    # Tenant A policy rejects oversized token request (429 token bucket).
    chat_a_over = httpx.post(
        f"{url}/v1/chat/completions",
        headers={"X-API-Key": a["api_key"]},
        json={"model": "local-llama3", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 512},
        timeout=10.0,
    )
    assert chat_a_over.status_code == 429
    assert chat_a_over.json()["error"]["bucket"] == "tokens"

    # Tenant B policy allows local-llama3-simulated chat.
    chat_b = httpx.post(
        f"{url}/v1/chat/completions",
        headers={"X-API-Key": b["api_key"]},
        json={"model": "local-llama3-simulated", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 32},
        timeout=10.0,
    )
    assert chat_b.status_code == 200

    # Secrets must not appear in provisioning gateway logs.
    time.sleep(0.1)
    logs = _run(["docker", "logs", container], check=False)
    combined_logs = logs.stdout + "\n" + logs.stderr
    assert PROVISION_TOKEN not in combined_logs
    assert a["api_key"] not in combined_logs
    assert b["api_key"] not in combined_logs
    assert a2["api_key"] not in combined_logs
