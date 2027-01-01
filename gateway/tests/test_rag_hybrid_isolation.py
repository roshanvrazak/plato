"""Integration tests for issue #23: hybrid retrieval (dense + keyword RRF) and
pre-fusion SQL branch isolation across Tenants and sibling RAG Indexes.
"""
from __future__ import annotations

import asyncio
import subprocess

import asyncpg
import httpx

from conftest import GatewayEnv


def _upload(base_url: str, api_key: str, index: str, filename: str, content: bytes) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/rag/indices/{index}/documents",
        headers={"X-API-Key": api_key},
        files={"file": (filename, content, "text/plain")},
        timeout=30.0,
    )


def _pg_ip(container_name: str) -> str:
    return subprocess.check_output(
        ["docker", "inspect", "-f", "{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}", container_name],
        text=True,
    ).strip()


def test_keyword_branch_contributes_to_rrf_without_exposing_scores(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")

    # Configure orthogonal vectors so dense similarity alone favours semantic-only.txt,
    # while lexical FTS favours keyword-exact.txt.
    gateway_env.configure_upstream(
        embed_overrides={
            "QUERY_MARKER": [1.0, 0.0, 0.0],
            "SEMANTIC_DOC": [0.99, 0.14, 0.0],
            "KEYWORD_DOC": [0.0, 1.0, 0.0],
            "NOISE_DOC": [0.5, 0.5, 0.0],
        }
    )

    assert _upload(
        gateway_env.gateway_url, key_a, "handbook", "semantic-only.txt",
        b"SEMANTIC_DOC conceptual guidance about employee onboarding.",
    ).status_code == 201
    assert _upload(
        gateway_env.gateway_url, key_a, "handbook", "keyword-exact.txt",
        b"KEYWORD_DOC zebraquartz escalation zebraquartz procedure zebraquartz.",
    ).status_code == 201
    assert _upload(
        gateway_env.gateway_url, key_a, "handbook", "noise.txt",
        b"NOISE_DOC unrelated cafeteria menu schedule.",
    ).status_code == 201

    resp = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "QUERY_MARKER zebraquartz", "top_k": 3},
        timeout=15.0,
    )
    assert resp.status_code == 200, resp.text
    results = resp.json()["results"]
    assert len(results) == 3

    # Both semantic-only (dense #1) and keyword-exact (lexical #1) outrank noise (#2 dense, absent lexical)
    top_two = {results[0]["filename"], results[1]["filename"]}
    assert top_two == {"semantic-only.txt", "keyword-exact.txt"}, results
    assert results[2]["filename"] == "noise.txt", results

    # Fusion scores remain internal
    for item in results:
        assert set(item.keys()) == {"document_id", "filename", "revision", "position", "text"}


def test_pre_fusion_dense_and_keyword_branches_enforce_tenant_and_sibling_isolation(gateway_env: GatewayEnv):
    from gateway import rag

    id_a, key_a = gateway_env.create_tenant("tenant-a")
    id_b, key_b = gateway_env.create_tenant("tenant-b")
    _, key_c = gateway_env.create_tenant("tenant-c")

    # Seed STRONGEST dense AND lexical matches in Tenant B's `handbook` AND in Tenant A's sibling `sibling`.
    # Tenant A's own `handbook` has positive but weaker matches.
    query_vec = [1.0, 0.0, 0.0] + [0.0] * 765
    gateway_env.configure_upstream(
        embed_overrides={
            "OUT_OF_SCOPE_B": [1.0, 0.0, 0.0],
            "OUT_OF_SCOPE_SIBLING": [1.0, 0.0, 0.0],
            "OWN_A": [0.7, 0.7, 0.0],
            "OWN_B": [0.8, 0.6, 0.0],
            "ISOLATION_PROBE": [1.0, 0.0, 0.0],
        }
    )

    assert _upload(
        gateway_env.gateway_url, key_a, "handbook", "a-handbook.txt",
        b"OWN_A sapphirelantern quarterly review notes.",
    ).status_code == 201
    assert _upload(
        gateway_env.gateway_url, key_a, "sibling", "a-sibling.txt",
        b"OUT_OF_SCOPE_SIBLING sapphirelantern sapphirelantern sapphirelantern confidential.",
    ).status_code == 201
    assert _upload(
        gateway_env.gateway_url, key_b, "handbook", "b-handbook.txt",
        b"OUT_OF_SCOPE_B OWN_B sapphirelantern sapphirelantern sapphirelantern secret.",
    ).status_code == 201

    idx_a = gateway_env.psql(f"SELECT id FROM rag_indices WHERE tenant_id = '{id_a}' AND name = 'handbook';")
    idx_b = gateway_env.psql(f"SELECT id FROM rag_indices WHERE tenant_id = '{id_b}' AND name = 'handbook';")
    assert idx_a and idx_b and idx_a != idx_b

    # Verify ACTUAL SQL branches BEFORE fusion using a direct Postgres connection
    pg_ip = _pg_ip(gateway_env.pg_container)
    query_pg = rag._format_pgvector(query_vec)

    async def inspect_branches():
        conn = await asyncpg.connect(f"postgresql://plato:plato@{pg_ip}:5432/plato")
        try:
            dense_a = await rag.fetch_dense_candidates(conn, id_a, idx_a, query_pg, 20)
            kw_a = await rag.fetch_keyword_candidates(conn, id_a, idx_a, "sapphirelantern", 20)
            dense_b = await rag.fetch_dense_candidates(conn, id_b, idx_b, query_pg, 20)
            kw_b = await rag.fetch_keyword_candidates(conn, id_b, idx_b, "sapphirelantern", 20)
            return dense_a, kw_a, dense_b, kw_b
        finally:
            await conn.close()

    dense_a, kw_a, dense_b, kw_b = asyncio.run(inspect_branches())

    # Positive own-index matches in BOTH branches for Tenant A and Tenant B
    assert [r["filename"] for r in dense_a] == ["a-handbook.txt"], dense_a
    assert [r["filename"] for r in kw_a] == ["a-handbook.txt"], kw_a
    assert all(str(r["tenant_id"]) == id_a and str(r["index_id"]) == idx_a for r in dense_a + kw_a)

    assert [r["filename"] for r in dense_b] == ["b-handbook.txt"], dense_b
    assert [r["filename"] for r in kw_b] == ["b-handbook.txt"], kw_b
    assert all(str(r["tenant_id"]) == id_b and str(r["index_id"]) == idx_b for r in dense_b + kw_b)

    # Verify authenticated HTTP results remain strictly scoped
    qa = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "ISOLATION_PROBE sapphirelantern", "top_k": 10},
    )
    qb = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_b},
        json={"q": "ISOLATION_PROBE sapphirelantern", "top_k": 10},
    )
    qc_handbook = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_c},
        json={"q": "ISOLATION_PROBE sapphirelantern", "top_k": 10},
    )
    qc_other = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/does-not-exist/query",
        headers={"X-API-Key": key_c},
        json={"q": "ISOLATION_PROBE sapphirelantern", "top_k": 10},
    )

    assert qa.status_code == 200 and [r["filename"] for r in qa.json()["results"]] == ["a-handbook.txt"]
    assert qb.status_code == 200 and [r["filename"] for r in qb.json()["results"]] == ["b-handbook.txt"]
    assert qc_handbook.status_code == 404 and qc_other.status_code == 404
    assert qc_handbook.json() == qc_other.json()

    # No public diagnostics endpoint exposed
    assert httpx.get(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/candidates",
        headers={"X-API-Key": key_a},
    ).status_code == 404


def test_stopword_only_query_does_not_fail(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")
    assert _upload(gateway_env.gateway_url, key_a, "handbook", "doc.txt", b"Some handbook policy text.").status_code == 201
    for q in ("the and of", "!!! ??? & |", "handbook & policy: (v1)!"):
        r = httpx.post(
            f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
            headers={"X-API-Key": key_a},
            json={"q": q},
        )
        assert r.status_code == 200, (q, r.text)
        assert len(r.json()["results"]) == 1
