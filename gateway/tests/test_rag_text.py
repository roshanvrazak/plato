"""Integration tests for issue #21: text Document upload and cosine retrieval."""
from __future__ import annotations

import httpx

from conftest import GatewayEnv


def _upload(
    base_url: str,
    api_key: str,
    index: str,
    filename: str,
    content: bytes,
    content_type: str = "text/plain",
    expected_revision: str | None = None,
) -> httpx.Response:
    data = {}
    if expected_revision is not None:
        data["expected_revision"] = expected_revision
    return httpx.post(
        f"{base_url}/v1/rag/indices/{index}/documents",
        headers={"X-API-Key": api_key},
        files={"file": (filename, content, content_type)},
        data=data,
        timeout=30.0,
    )


def test_text_upload_creates_index_and_retrieves_ranked_chunks(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")

    doc_text = (
        "Alpha onboarding checklist for rotating hardware security keys.\n\n"
        "Billing invoices are reconciled on the fifth working day of each month."
    )
    resp = _upload(gateway_env.gateway_url, key_a, "handbook", "Guide.txt", doc_text.encode("utf-8"))
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["index"] == "handbook"
    assert body["filename"] == "Guide.txt"
    assert body["revision"] == 1
    assert body["chunk_count"] >= 1
    assert body["outcome"] == "created"
    assert body["document_id"]

    # Case-sensitive filename: guide.txt is a distinct Document in the same index
    resp2 = _upload(gateway_env.gateway_url, key_a, "handbook", "guide.txt", b"Lowercase guide covers vacation carryover.")
    assert resp2.status_code == 201, resp2.text
    assert resp2.json()["document_id"] != body["document_id"]

    # Default top_k (5) and trimmed query string
    qresp = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "  hardware security keys  "},
        timeout=15.0,
    )
    assert qresp.status_code == 200, qresp.text
    qbody = qresp.json()
    assert qbody["index"] == "handbook"
    assert len(qbody["results"]) == 2
    top = qbody["results"][0]
    assert top["document_id"] == body["document_id"]
    assert top["filename"] == "Guide.txt"
    assert top["revision"] == 1
    assert top["position"] == 0
    assert "hardware security keys" in top["text"]
    assert "score" not in top
    assert "rrf_score" not in top

    # Explicit top_k = 1
    q1 = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "vacation carryover", "top_k": 1},
        timeout=15.0,
    )
    assert q1.status_code == 200
    assert len(q1.json()["results"]) == 1
    assert q1.json()["results"][0]["filename"] == "guide.txt"


def test_rag_auth_and_same_named_tenant_isolation_and_uniform_404(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")
    _, key_b = gateway_env.create_tenant("tenant-b")
    _, key_c = gateway_env.create_tenant("tenant-c")

    # Missing / invalid API keys rejected on both endpoints
    for hdrs in ({}, {"X-API-Key": "plato_invalid"}):
        assert httpx.post(
            f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
            headers=hdrs,
            json={"q": "policy"},
        ).status_code == 401
        assert httpx.post(
            f"{gateway_env.gateway_url}/v1/rag/indices/handbook/documents",
            headers=hdrs,
            files={"file": ("a.txt", b"secret", "text/plain")},
        ).status_code == 401

    assert _upload(gateway_env.gateway_url, key_a, "handbook", "a.txt", b"Alpha secret turbine blueprint.").status_code == 201
    assert _upload(gateway_env.gateway_url, key_b, "handbook", "b.txt", b"Bravo orchard pruning calendar.").status_code == 201

    qa = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "orchard pruning turbine blueprint"},
    )
    qb = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_b},
        json={"q": "orchard pruning turbine blueprint"},
    )
    assert qa.status_code == 200 and [r["filename"] for r in qa.json()["results"]] == ["a.txt"]
    assert qb.status_code == 200 and [r["filename"] for r in qb.json()["results"]] == ["b.txt"]

    # Uniform 404 whether another Tenant owns the name or nobody owns it
    missing_other_tenants = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_c},
        json={"q": "turbine"},
    )
    missing_nobody = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/nonexistent/query",
        headers={"X-API-Key": key_c},
        json={"q": "turbine"},
    )
    assert missing_other_tenants.status_code == 404
    assert missing_nobody.status_code == 404
    assert missing_other_tenants.json() == missing_nobody.json()


def test_upload_and_query_validation_and_limits(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a", req_capacity=50)

    # Invalid index names -> 422
    for bad_idx in ("Handbook", "bad_name!", "a.b", "-start", "end-"):
        r = httpx.post(
            f"{gateway_env.gateway_url}/v1/rag/indices/{bad_idx}/query",
            headers={"X-API-Key": key_a},
            json={"q": "hello"},
        )
        assert r.status_code == 422, (bad_idx, r.text)
        assert r.json()["detail"]["code"] == "invalid_index_name"

    # Path traversal / non-leaf filenames -> 422
    for bad_name in ("sub/file.txt", "..\\file.txt", ".."):
        r = _upload(gateway_env.gateway_url, key_a, "docs", bad_name, b"hello world")
        assert r.status_code == 422, (bad_name, r.text)
        assert r.json()["detail"]["code"] == "invalid_filename"

    # Unsupported media -> 415
    r = _upload(gateway_env.gateway_url, key_a, "docs", "pic.png", b"\x89PNG", "image/png")
    assert r.status_code == 415
    assert r.json()["detail"]["code"] == "unsupported_media_type"

    # Non-multipart content type -> 415
    r = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/docs/documents",
        headers={"X-API-Key": key_a, "Content-Type": "application/json"},
        json={"text": "nope"},
    )
    assert r.status_code == 415

    # Invalid UTF-8 -> 422
    r = _upload(gateway_env.gateway_url, key_a, "docs", "bad.txt", b"\xff\xfe\xfd", "text/plain")
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "invalid_utf8"

    # Whitespace-only -> 422
    r = _upload(gateway_env.gateway_url, key_a, "docs", "blank.txt", b"   \n\t  ", "text/plain")
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "no_extractable_text"

    # > 50,000 chars -> 413
    r = _upload(gateway_env.gateway_url, key_a, "docs", "big.txt", (b"a" * 50_001), "text/plain")
    assert r.status_code == 413
    assert r.json()["detail"]["code"] == "text_too_large"

    # > 5 MiB file -> 413
    r = _upload(gateway_env.gateway_url, key_a, "docs", "huge.txt", (b"a" * (5 * 1024 * 1024 + 1)), "text/plain")
    assert r.status_code == 413
    assert r.json()["detail"]["code"] in ("file_too_large", "request_too_large")

    # Pre-multipart request cap triggered by oversized body even with bogus boundary
    oversized_raw = b"x" * (5 * 1024 * 1024 + 300 * 1024)
    r = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/docs/documents",
        headers={
            "X-API-Key": key_a,
            "Content-Type": "multipart/form-data; boundary=fakeboundary",
        },
        content=oversized_raw,
        timeout=30.0,
    )
    assert r.status_code == 413
    assert r.json()["detail"]["code"] == "request_too_large"

    # None of those rejected uploads created an index
    assert gateway_env.psql("SELECT COUNT(*) FROM rag_indices;") == "0"

    # Query validation -> 422
    for bad_body in (
        {},
        {"q": "   "},
        {"q": "x" * 1001},
        {"q": "ok", "top_k": 0},
        {"q": "ok", "top_k": 21},
        {"q": "ok", "top_k": True},
        {"q": "ok", "top_k": "5"},
    ):
        r = httpx.post(
            f"{gateway_env.gateway_url}/v1/rag/indices/docs/query",
            headers={"X-API-Key": key_a},
            json=bad_body,
        )
        assert r.status_code == 422, (bad_body, r.text)


def test_query_empty_index_returns_200_empty_list(gateway_env: GatewayEnv):
    id_a, key_a = gateway_env.create_tenant("tenant-a")
    # Create an empty index row directly to confirm 200 [] is distinguishable from 404
    gateway_env.psql(f"INSERT INTO rag_indices (tenant_id, name) VALUES ('{id_a}', 'empty-idx');")
    r = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/empty-idx/query",
        headers={"X-API-Key": key_a},
        json={"q": "anything"},
    )
    assert r.status_code == 200
    assert r.json() == {"index": "empty-idx", "results": []}


def test_postgres_rejects_inconsistent_tenant_and_index_ownership(gateway_env: GatewayEnv):
    id_a, key_a = gateway_env.create_tenant("tenant-a")
    id_b, _ = gateway_env.create_tenant("tenant-b")

    resp = _upload(gateway_env.gateway_url, key_a, "handbook", "a.txt", b"Tenant A owns this document.")
    assert resp.status_code == 201
    doc_a = resp.json()["document_id"]
    idx_a = gateway_env.psql(f"SELECT id FROM rag_indices WHERE tenant_id = '{id_a}' AND name = 'handbook';")

    # Inserting a document owned by Tenant B into Tenant A's index must fail FK check
    bad_doc = gateway_env.psql_raw(
        f"INSERT INTO rag_documents (tenant_id, index_id, filename, content_sha256, media_type, revision, chunk_count) "
        f"VALUES ('{id_b}', '{idx_a}', 'evil.txt', 'abc', 'text/plain', 1, 0);"
    )
    assert bad_doc.returncode != 0
    assert "foreign key" in bad_doc.stderr.lower()

    # Inserting a chunk owned by Tenant B referencing Tenant A's index/doc must fail FK check
    zeros = "[" + ",".join(["0"] * 768) + "]"
    bad_chunk = gateway_env.psql_raw(
        f"INSERT INTO rag_chunks (tenant_id, index_id, document_id, revision, position, content, embedding) "
        f"VALUES ('{id_b}', '{idx_a}', '{doc_a}', 1, 99, 'spoofed', '{zeros}'::vector);"
    )
    assert bad_chunk.returncode != 0
    assert "foreign key" in bad_chunk.stderr.lower()


def test_chunk_limit_enforced_with_unit_check():
    from gateway import rag
    from gateway.settings import settings

    # Build text whose packed paragraphs exceed rag_max_chunks (100) via tiny chunk size test
    orig_size, orig_overlap, orig_max = settings.rag_chunk_size, settings.rag_chunk_overlap, settings.rag_max_chunks
    try:
        settings.rag_chunk_size = 10
        settings.rag_chunk_overlap = 0
        settings.rag_max_chunks = 3
        try:
            rag.chunk_text("word1 word2 word3 word4 word5 word6 word7 word8 word9 word10")
            assert False, "Expected 413 chunk_limit_exceeded"
        except Exception as exc:
            assert exc.status_code == 413
            assert exc.detail["code"] == "chunk_limit_exceeded"
    finally:
        settings.rag_chunk_size = orig_size
        settings.rag_chunk_overlap = orig_overlap
        settings.rag_max_chunks = orig_max
