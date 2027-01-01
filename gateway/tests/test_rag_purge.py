"""Integration tests for issue #26: scoped operator purge preserves sibling and other-Tenant indexes."""
from __future__ import annotations

import json

import httpx

from conftest import GatewayEnv, _run


def _upload(base_url: str, api_key: str, index: str, filename: str, content: bytes) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/rag/indices/{index}/documents",
        headers={"X-API-Key": api_key},
        files={"file": (filename, content, "text/plain")},
        timeout=30.0,
    )


def _run_purge(gateway_env: GatewayEnv, *args: str) -> dict:
    res = _run(["docker", "exec", gateway_env.gateway_container, "python", "-m", "gateway.rag_purge", *args])
    return json.loads(res.stdout.strip())


def test_scoped_operator_purge_preserves_other_tenant_and_sibling_index(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")
    _, key_b = gateway_env.create_tenant("tenant-b")

    assert _upload(gateway_env.gateway_url, key_a, "handbook", "keep.txt", b"Tenant A keep document.").status_code == 201
    assert _upload(gateway_env.gateway_url, key_a, "handbook", "drop.txt", b"Tenant A drop document.").status_code == 201
    assert _upload(gateway_env.gateway_url, key_a, "sibling", "sib.txt", b"Tenant A sibling index document.").status_code == 201
    assert _upload(gateway_env.gateway_url, key_b, "handbook", "b.txt", b"Tenant B handbook document.").status_code == 201

    # Dry-run single document reports counts without deleting
    dry = _run_purge(gateway_env, "--tenant", "tenant-a", "--index", "handbook", "--document", "drop.txt", "--dry-run")
    assert dry == {
        "tenant": "tenant-a", "index": "handbook", "document": "drop.txt",
        "mode": "dry_run", "indices_matched": 0, "documents_matched": 1, "chunks_matched": 1,
    }

    # Confirm single-document purge removes only drop.txt
    purged_doc = _run_purge(gateway_env, "--tenant", "tenant-a", "--index", "handbook", "--document", "drop.txt", "--confirm")
    assert purged_doc["mode"] == "purged" and purged_doc["documents_matched"] == 1 and purged_doc["chunks_matched"] == 1

    qa_after_doc = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "document"},
    )
    assert qa_after_doc.status_code == 200
    assert [r["filename"] for r in qa_after_doc.json()["results"]] == ["keep.txt"]

    # Confirm full index purge on Tenant A's `handbook` removes it while preserving A's `sibling` and B's `handbook`
    purged_idx = _run_purge(gateway_env, "--tenant", "tenant-a", "--index", "handbook", "--confirm")
    assert purged_idx["mode"] == "purged" and purged_idx["indices_matched"] == 1 and purged_idx["documents_matched"] == 1

    qa_missing = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "document"},
    )
    assert qa_missing.status_code == 404

    qa_sibling = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/sibling/query",
        headers={"X-API-Key": key_a},
        json={"q": "sibling"},
    )
    assert qa_sibling.status_code == 200
    assert [r["filename"] for r in qa_sibling.json()["results"]] == ["sib.txt"]

    qb_intact = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_b},
        json={"q": "handbook"},
    )
    assert qb_intact.status_code == 200
    assert [r["filename"] for r in qb_intact.json()["results"]] == ["b.txt"]
