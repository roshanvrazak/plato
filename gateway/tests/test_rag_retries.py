"""Integration tests for issue #22: idempotent retries, atomic replacement, and races."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import asyncpg
import httpx

from conftest import GatewayEnv


def _upload(
    base_url: str,
    api_key: str,
    index: str,
    filename: str,
    content: bytes,
    expected_revision: int | None = None,
) -> httpx.Response:
    data = {}
    if expected_revision is not None:
        data["expected_revision"] = str(expected_revision)
    return httpx.post(
        f"{base_url}/v1/rag/indices/{index}/documents",
        headers={"X-API-Key": api_key},
        files={"file": (filename, content, "text/plain")},
        data=data,
        timeout=30.0,
    )


def test_identical_retry_is_noop_even_with_older_revision(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")
    v1 = b"Version one discusses solar inverter warranty coverage."
    v2 = b"Version two updates battery thermal runaway safeguards."

    r1 = _upload(gateway_env.gateway_url, key_a, "handbook", "policy.txt", v1)
    assert r1.status_code == 201
    doc_id = r1.json()["document_id"]
    chunks_v1 = r1.json()["chunk_count"]

    # Retry v1 immediately with no expected_revision -> 200 noop, no extra embed call
    before_embeds = gateway_env.upstream_stats()["embed_count"]
    r_retry = _upload(gateway_env.gateway_url, key_a, "handbook", "policy.txt", v1)
    assert r_retry.status_code == 200
    assert r_retry.json() == {
        "index": "handbook",
        "document_id": doc_id,
        "filename": "policy.txt",
        "revision": 1,
        "chunk_count": chunks_v1,
        "outcome": "noop",
    }
    assert gateway_env.upstream_stats()["embed_count"] == before_embeds

    # Replace with v2 using expected_revision=1
    r2 = _upload(gateway_env.gateway_url, key_a, "handbook", "policy.txt", v2, expected_revision=1)
    assert r2.status_code == 200
    assert r2.json()["document_id"] == doc_id
    assert r2.json()["revision"] == 2
    assert r2.json()["outcome"] == "replaced"

    # Delayed retry of v2 with older expected_revision=1 -> 200 noop keeping revision 2
    before_embeds2 = gateway_env.upstream_stats()["embed_count"]
    r_retry_old = _upload(gateway_env.gateway_url, key_a, "handbook", "policy.txt", v2, expected_revision=1)
    assert r_retry_old.status_code == 200
    assert r_retry_old.json()["document_id"] == doc_id
    assert r_retry_old.json()["revision"] == 2
    assert r_retry_old.json()["chunk_count"] == r2.json()["chunk_count"]
    assert r_retry_old.json()["outcome"] == "noop"
    assert gateway_env.upstream_stats()["embed_count"] == before_embeds2

    # Only current chunks retained (no revision 1 rows left)
    revs = gateway_env.psql(f"SELECT DISTINCT revision FROM rag_chunks WHERE document_id = '{doc_id}';")
    assert revs == "2"

    # Delayed retry of OLD bytes (v1) with stale revision -> 412 with current_revision=2, v2 intact
    r_stale = _upload(gateway_env.gateway_url, key_a, "handbook", "policy.txt", v1, expected_revision=1)
    assert r_stale.status_code == 412
    assert r_stale.json()["detail"]["code"] == "revision_conflict"
    assert r_stale.json()["detail"]["current_revision"] == 2

    # Missing expected_revision on different bytes -> 409 with current_revision=2
    r_missing = _upload(gateway_env.gateway_url, key_a, "handbook", "policy.txt", b"Completely different v3.")
    assert r_missing.status_code == 409
    assert r_missing.json()["detail"]["code"] == "revision_required"
    assert r_missing.json()["detail"]["current_revision"] == 2

    # Confirm v2 is still searchable and v1 is gone
    q = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "battery thermal runaway"},
    )
    assert q.status_code == 200
    assert len(q.json()["results"]) == 1
    assert q.json()["results"][0]["revision"] == 2
    assert "thermal runaway" in q.json()["results"][0]["text"]
    assert "solar inverter" not in q.json()["results"][0]["text"]


def test_failed_first_upload_leaves_no_index_and_failed_replacement_keeps_previous(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")

    # Failed first upload leaves no index
    gateway_env.configure_upstream(embed_mode="http_error", embed_status=503)
    r_fail1 = _upload(gateway_env.gateway_url, key_a, "fresh-idx", "first.txt", b"Should not persist.")
    assert r_fail1.status_code == 503
    assert gateway_env.psql("SELECT COUNT(*) FROM rag_indices;") == "0"
    assert gateway_env.psql("SELECT COUNT(*) FROM rag_documents;") == "0"
    assert gateway_env.psql("SELECT COUNT(*) FROM rag_chunks;") == "0"

    # Successful upload creates rev 1
    gateway_env.configure_upstream(embed_mode="ok")
    r_ok = _upload(gateway_env.gateway_url, key_a, "fresh-idx", "first.txt", b"Original version alpha beacon.")
    assert r_ok.status_code == 201
    doc_id = r_ok.json()["document_id"]

    # Failed replacement (embedding failure) keeps rev 1 searchable
    gateway_env.configure_upstream(embed_mode="http_error", embed_status=500)
    r_fail2 = _upload(
        gateway_env.gateway_url,
        key_a,
        "fresh-idx",
        "first.txt",
        b"Broken replacement content.",
        expected_revision=1,
    )
    assert r_fail2.status_code == 503

    gateway_env.configure_upstream(embed_mode="ok")
    q = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/fresh-idx/query",
        headers={"X-API-Key": key_a},
        json={"q": "alpha beacon"},
    )
    assert q.status_code == 200
    assert len(q.json()["results"]) == 1
    assert q.json()["results"][0]["document_id"] == doc_id
    assert q.json()["results"][0]["revision"] == 1
    assert "alpha beacon" in q.json()["results"][0]["text"]


def test_schema_retains_no_raw_files_or_revision_history(gateway_env: GatewayEnv):
    cols = gateway_env.psql(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'rag_documents' ORDER BY ordinal_position;"
    ).splitlines()
    for forbidden in ("raw_bytes", "raw_content", "file_bytes", "body", "blob"):
        assert forbidden not in cols


def test_concurrent_same_revision_replacements_commit_exactly_once(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")
    r1 = _upload(gateway_env.gateway_url, key_a, "race-idx", "shared.txt", b"Initial revision one.")
    assert r1.status_code == 201
    doc_id = r1.json()["document_id"]

    # Slow embedding slightly so both requests truly overlap on the server
    gateway_env.configure_upstream(embed_delay_s=0.3)

    def send(payload: bytes) -> httpx.Response:
        return _upload(gateway_env.gateway_url, key_a, "race-idx", "shared.txt", payload, expected_revision=1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(send, b"Competing candidate A content.")
        f2 = pool.submit(send, b"Competing candidate B content.")
        res1, res2 = f1.result(), f2.result()

    statuses = sorted([res1.status_code, res2.status_code])
    assert statuses in ([200, 412], [200, 503]), (res1.status_code, res1.text, res2.status_code, res2.text)

    winner = res1 if res1.status_code == 200 else res2
    assert winner.json()["document_id"] == doc_id
    assert winner.json()["revision"] == 2
    assert winner.json()["outcome"] == "replaced"
    assert gateway_env.psql(f"SELECT revision FROM rag_documents WHERE id = '{doc_id}';") == "2"
    assert gateway_env.psql(f"SELECT COUNT(DISTINCT revision) FROM rag_chunks WHERE document_id = '{doc_id}';") == "1"


def test_db_publish_race_returns_one_200_and_one_412(gateway_env: GatewayEnv):
    """Directly verify the transactional advisory lock + FOR UPDATE revision check
    when two different replacements reach _publish_document simultaneously."""
    from fastapi import HTTPException

    from gateway import db, rag
    from gateway.auth import Tenant
    from gateway.settings import settings

    id_a, key_a = gateway_env.create_tenant("tenant-a")
    r1 = _upload(gateway_env.gateway_url, key_a, "db-race", "doc.txt", b"Base revision one.")
    assert r1.status_code == 201

    # Query Postgres host IP/port via docker inspect so we can open a pool straight from the test process
    import subprocess
    pg_ip = subprocess.check_output(
        ["docker", "inspect", "-f", "{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}", gateway_env.pg_container],
        text=True,
    ).strip()

    async def run_race():
        orig_url = settings.database_url
        settings.database_url = f"postgresql://plato:plato@{pg_ip}:5432/plato"
        try:
            await db.init_pool()
            tenant = Tenant(
                id=id_a, name="tenant-a", allowed_models=["local-llama3"],
                daily_token_budget=100000, daily_budget_pence=100,
                req_capacity=20, req_refill_per_sec=2,
                token_capacity=10000, token_refill_per_sec=100,
            )
            vec = [0.0] * 768
            vec[0] = 1.0

            async def publish(label: str):
                try:
                    res = await rag._publish_document(
                        tenant=tenant, index_name="db-race", filename="doc.txt",
                        content_sha256=f"sha-{label}", media_type="text/plain",
                        chunks=[f"Winner is {label}"], embeddings=[vec], expected_revision=1,
                    )
                    return res.status_code, res.revision, label
                except HTTPException as exc:
                    return exc.status_code, exc.detail["current_revision"], label

            return await asyncio.gather(publish("A"), publish("B"))
        finally:
            await db.close_pool()
            settings.database_url = orig_url

    outcomes = asyncio.run(run_race())
    codes = sorted(o[0] for o in outcomes)
    assert codes == [200, 412], outcomes
    assert all(o[1] == 2 for o in outcomes), outcomes
