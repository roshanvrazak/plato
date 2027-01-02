from __future__ import annotations

import asyncio
import glob
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from playwright.sync_api import sync_playwright
from pypdf import PdfReader
from starlette.datastructures import Headers, UploadFile
from starlette.formparsers import MultiPartParser

from fastapi.testclient import TestClient

from ui.gateway_client import GatewayClient, GatewayUpstreamError
from ui.main import create_app
from ui.samples import DEFAULT_RAG_QUERY, DEMO_INDEX_NAME, get_sample, list_samples
from ui.settings import Settings

PASSPHRASE = "presenter-rag-passphrase"
KEY_A = "plato-rag-secret-key-a"
KEY_B = "plato-rag-secret-key-b"
PROVISION_TOKEN = "plato-rag-provision-token"


@dataclass
class StoredDoc:
    document_id: str
    filename: str
    media_type: str
    content_sha256: str
    revision: int
    chunks: list[str]


@dataclass
class RecordedRagRequest:
    method: str
    path: str
    headers: dict[str, str]
    json_body: dict[str, Any] | None = None
    filename: str | None = None
    file_bytes: bytes | None = None
    file_content_type: str | None = None


class FakeRagGatewayServer:
    """Stateful fake matching gateway/rag.py's exact HTTP contract."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[RecordedRagRequest] = []
        self.docs: dict[tuple[str, str], dict[str, StoredDoc]] = {}
        self.next_override: tuple[int, dict[str, str], dict[str, Any] | str] | None = None
        self.fail_counter = 0
        self._req_seq = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send(self, status: int, payload: dict[str, Any] | str, headers: dict[str, str]) -> None:
                if isinstance(payload, dict):
                    body_bytes = json.dumps(payload).encode("utf-8")
                    ctype = "application/json"
                else:
                    body_bytes = payload.encode("utf-8")
                    ctype = "text/plain; charset=utf-8"
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body_bytes)))
                for hk, hv in headers.items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body_bytes)

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/v1/usage/summary":
                    self._send(404, {"detail": "not found"}, {})
                    return
                api_key = self.headers.get("X-API-Key", "")
                tenant = "A" if api_key == KEY_A else ("B" if api_key == KEY_B else None)
                if tenant is None:
                    self._send(401, {"detail": "Invalid API key"}, {})
                    return
                self._send(
                    200,
                    {
                        "tenant_id": f"tenant-{tenant.lower()}",
                        "tenant_name": f"demo-{tenant.lower()}",
                        "window": "europe_london_day",
                        "day_start_utc": "2026-01-15T00:00:00+00:00",
                        "currency": "GBP_pence",
                        "spent_today_pence": "0.0000",
                        "daily_budget_pence": "100.0000" if tenant == "A" else "0.3500",
                        "request_count": 0,
                        "simulated_request_count": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "latest_request_id": None,
                        "has_simulated_usage": False,
                        "pricing_note": "Simulated local spend only; zero provider billing.",
                    },
                    {},
                )

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                lower_headers = {k.lower(): v for k, v in self.headers.items()}
                api_key = lower_headers.get("x-api-key", "")
                tenant = "A" if api_key == KEY_A else ("B" if api_key == KEY_B else None)

                with outer.lock:
                    outer._req_seq += 1
                    seq = outer._req_seq
                    override = outer.next_override
                    outer.next_override = None

                base_headers = {
                    "X-Request-Id": f"req-rag-{tenant or 'x'}-{seq}",
                    "X-Trace-Id": f"0123456789abcdef0123456789ab{seq:04d}",
                }

                if tenant is None:
                    self._send(401, {"detail": "Invalid API key"}, base_headers)
                    return

                parts = self.path.strip("/").split("/")
                if len(parts) == 5 and parts[:3] == ["v1", "rag", "indices"] and parts[4] == "documents":
                    index_name = parts[3]
                    async def _parse() -> tuple[str | None, bytes | None, str | None]:
                        async def _stream():
                            yield raw
                        form = await MultiPartParser(
                            Headers(lower_headers),
                            _stream(),
                            max_files=5,
                            max_fields=10,
                        ).parse()
                        try:
                            files = [v for k, v in form.multi_items() if k == "file" and isinstance(v, UploadFile)]
                            if len(files) != 1:
                                return None, None, None
                            f = files[0]
                            return f.filename, await f.read(), f.content_type
                        finally:
                            await form.close()

                    filename, file_bytes, file_ctype = asyncio.run(_parse())
                    with outer.lock:
                        outer.requests.append(
                            RecordedRagRequest(
                                method="POST",
                                path=self.path,
                                headers=lower_headers,
                                filename=filename,
                                file_bytes=file_bytes,
                                file_content_type=file_ctype,
                            )
                        )
                    if override is not None:
                        st, hdrs, body = override
                        self._send(st, body, {**base_headers, **hdrs})
                        return
                    if not filename or file_bytes is None:
                        self._send(422, {"detail": {"code": "invalid_upload", "message": "Missing file"}}, base_headers)
                        return

                    if file_ctype == "application/pdf":
                        reader = PdfReader(io.BytesIO(file_bytes), strict=True)
                        text = "\n\n".join((p.extract_text() or "").strip() for p in reader.pages).strip()
                    else:
                        text = file_bytes.decode("utf-8").strip()
                    digest = hashlib.sha256(file_bytes).hexdigest()

                    with outer.lock:
                        idx_docs = outer.docs.setdefault((tenant, index_name), {})
                        existing = idx_docs.get(filename)
                        if existing is not None:
                            if existing.content_sha256 == digest:
                                self._send(
                                    200,
                                    {
                                        "index": index_name,
                                        "document_id": existing.document_id,
                                        "filename": existing.filename,
                                        "revision": existing.revision,
                                        "chunk_count": len(existing.chunks),
                                        "outcome": "noop",
                                    },
                                    base_headers,
                                )
                                return
                            self._send(
                                409,
                                {"detail": {"code": "revision_required", "message": "expected_revision required"}},
                                base_headers,
                            )
                            return
                        doc = StoredDoc(
                            document_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{tenant}:{index_name}:{filename}")),
                            filename=filename,
                            media_type=file_ctype or "application/octet-stream",
                            content_sha256=digest,
                            revision=1,
                            chunks=[text],
                        )
                        idx_docs[filename] = doc
                    self._send(
                        201,
                        {
                            "index": index_name,
                            "document_id": doc.document_id,
                            "filename": doc.filename,
                            "revision": doc.revision,
                            "chunk_count": len(doc.chunks),
                            "outcome": "created",
                        },
                        base_headers,
                    )
                    return

                if len(parts) == 5 and parts[:3] == ["v1", "rag", "indices"] and parts[4] == "query":
                    index_name = parts[3]
                    parsed = json.loads(raw.decode("utf-8")) if raw else None
                    with outer.lock:
                        outer.requests.append(
                            RecordedRagRequest(
                                method="POST",
                                path=self.path,
                                headers=lower_headers,
                                json_body=parsed if isinstance(parsed, dict) else None,
                            )
                        )
                    if override is not None:
                        st, hdrs, body = override
                        self._send(st, body, {**base_headers, **hdrs})
                        return
                    if not isinstance(parsed, dict) or not isinstance(parsed.get("q"), str) or not parsed["q"].strip():
                        self._send(
                            422,
                            {"detail": {"code": "invalid_query", "message": "Field 'q' must be a string"}},
                            base_headers,
                        )
                        return
                    top_k = parsed.get("top_k", 5)
                    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= 20):
                        self._send(
                            422,
                            {"detail": {"code": "invalid_query", "message": "Invalid top_k"}},
                            base_headers,
                        )
                        return
                    with outer.lock:
                        idx_docs = outer.docs.get((tenant, index_name))
                        if not idx_docs:
                            self._send(
                                404,
                                {"detail": {"code": "index_not_found", "message": "RAG index not found"}},
                                base_headers,
                            )
                            return
                        q_terms = set(parsed["q"].lower().split())
                        scored = []
                        for doc in idx_docs.values():
                            for pos, chunk_text in enumerate(doc.chunks):
                                overlap = sum(1 for t in q_terms if t.strip("?.,!") in chunk_text.lower())
                                scored.append((overlap, doc.filename, doc, pos, chunk_text))
                        scored.sort(key=lambda item: (-item[0], item[1]))
                        results = [
                            {
                                "document_id": item[2].document_id,
                                "filename": item[2].filename,
                                "revision": item[2].revision,
                                "position": item[3],
                                "text": item[4],
                            }
                            for item in scored[:top_k]
                        ]
                    self._send(200, {"index": index_name, "results": results}, base_headers)
                    return

                self._send(404, {"detail": "Not found"}, base_headers)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def fake_rag_gateway():
    server = FakeRagGatewayServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


def test_samples_are_deterministic_isolated_and_pdf_extractable():
    assert DEMO_INDEX_NAME == "handbook"
    assert DEFAULT_RAG_QUERY == "What is the review window?"

    a_txt_1 = get_sample("A", "text")
    a_txt_2 = get_sample("A", "text")
    a_pdf = get_sample("A", "pdf")
    b_txt = get_sample("B", "text")
    b_pdf = get_sample("B", "pdf")

    # Deterministic bytes and filenames across calls within a run.
    assert a_txt_1 == a_txt_2
    assert a_txt_1.filename == "onboarding-tenant-a.txt"
    assert a_pdf.filename == "operations-tenant-a.pdf"
    assert b_txt.filename == "onboarding-tenant-b.txt"
    assert b_pdf.filename == "operations-tenant-b.pdf"

    # Both tenants share the same index name, but own distinct content.
    for sample in (a_txt_1, a_pdf, b_txt, b_pdf):
        assert sample.index_name == "handbook"
    assert {s.filename for s in list_samples("A")} == {
        "onboarding-tenant-a.txt",
        "operations-tenant-a.pdf",
    }
    assert {s.filename for s in list_samples("B")} == {
        "onboarding-tenant-b.txt",
        "operations-tenant-b.pdf",
    }
    assert a_txt_1.content_bytes != b_txt.content_bytes
    assert a_pdf.content_bytes != b_pdf.content_bytes

    # Text samples are valid UTF-8 with distinct tenant markers and review windows.
    a_txt_str = a_txt_1.content_bytes.decode("utf-8")
    b_txt_str = b_txt.content_bytes.decode("utf-8")
    assert "Tenant A" in a_txt_str and "30 days" in a_txt_str and "maple-30" in a_txt_str
    assert "Tenant B" not in a_txt_str
    assert "Tenant B" in b_txt_str and "90 days" in b_txt_str and "birch-90" in b_txt_str
    assert "Tenant A" not in b_txt_str

    # PDF samples are valid %PDF-1.4 and extract cleanly with pypdf (strict=True).
    for sample, expected_tokens, forbidden_tokens in (
        (a_pdf, ("Tenant A", "handbook", "45 days", "cedar-45"), ("Tenant B", "birch-90", "spruce-120")),
        (b_pdf, ("Tenant B", "handbook", "120 days", "spruce-120"), ("Tenant A", "maple-30", "cedar-45")),
    ):
        assert sample.media_type == "application/pdf"
        assert sample.content_bytes.startswith(b"%PDF-1.4")
        assert b"%%EOF" in sample.content_bytes
        reader = PdfReader(io.BytesIO(sample.content_bytes), strict=True)
        assert len(reader.pages) == 1
        extracted = reader.pages[0].extract_text() or ""
        for tok in expected_tokens:
            assert tok in extracted, f"Missing {tok!r} in {sample.filename}: {extracted!r}"
        for tok in forbidden_tokens:
            assert tok not in extracted, f"Unexpected {tok!r} in {sample.filename}: {extracted!r}"

    with pytest.raises(ValueError):
        get_sample("A", "docx")  # type: ignore[arg-type]


def test_gateway_client_rag_upload_and_query_contract(fake_rag_gateway):
    sample = get_sample("A", "pdf")

    async def _run():
        client = GatewayClient(fake_rag_gateway.url)
        try:
            missing = await client.rag_query(
                api_key=KEY_A,
                index_name=DEMO_INDEX_NAME,
                query=DEFAULT_RAG_QUERY,
                top_k=5,
            )
            created = await client.rag_upload_document(
                api_key=KEY_A,
                index_name=DEMO_INDEX_NAME,
                filename=sample.filename,
                content_bytes=sample.content_bytes,
                media_type=sample.media_type,
            )
            retry = await client.rag_upload_document(
                api_key=KEY_A,
                index_name=DEMO_INDEX_NAME,
                filename=sample.filename,
                content_bytes=sample.content_bytes,
                media_type=sample.media_type,
            )
            found = await client.rag_query(
                api_key=KEY_A,
                index_name=DEMO_INDEX_NAME,
                query=DEFAULT_RAG_QUERY,
                top_k=3,
            )
            return missing, created, retry, found
        finally:
            await client.aclose()

    missing, created, retry, found = asyncio.run(_run())
    assert missing.status_code == 404
    assert missing.json_body["detail"]["code"] == "index_not_found"
    assert missing.request_id == "req-rag-A-1"
    assert missing.trace_id is not None

    assert created.status_code == 201
    assert created.json_body["outcome"] == "created"
    assert created.json_body["revision"] == 1

    assert retry.status_code == 200
    assert retry.json_body["outcome"] == "noop"
    assert retry.json_body["revision"] == 1
    assert retry.json_body["document_id"] == created.json_body["document_id"]

    assert found.status_code == 200
    assert len(found.json_body["results"]) == 1
    assert "cedar-45" in found.json_body["results"][0]["text"]

    reqs = fake_rag_gateway.state.requests if hasattr(fake_rag_gateway, "state") else fake_rag_gateway.requests
    assert reqs[0].path == "/v1/rag/indices/handbook/query"
    assert reqs[0].headers["x-api-key"] == KEY_A
    assert reqs[0].json_body == {"q": DEFAULT_RAG_QUERY, "top_k": 5}
    assert reqs[1].path == "/v1/rag/indices/handbook/documents"
    assert reqs[1].filename == sample.filename
    assert reqs[1].file_bytes == sample.content_bytes
    assert reqs[1].file_content_type == "application/pdf"
    assert reqs[3].json_body == {"q": DEFAULT_RAG_QUERY, "top_k": 3}

    async def _run_down():
        client = GatewayClient("http://127.0.0.1:1")
        try:
            with pytest.raises(GatewayUpstreamError):
                await client.rag_query(api_key=KEY_A, index_name=DEMO_INDEX_NAME, query="test")
        finally:
            await client.aclose()

    asyncio.run(_run_down())


def _make_settings(gateway_url: str) -> Settings:
    return Settings(
        _env_file=None,
        gateway_url=gateway_url,
        demo_passphrase=PASSPHRASE,
        demo_tenant_a_key=KEY_A,
        demo_tenant_b_key=KEY_B,
        demo_provision_token=PROVISION_TOKEN,
        cookie_secure=False,
    )


def _assert_no_secrets(text: str) -> None:
    for secret in (KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE):
        assert secret not in text, f"Secret leaked: {secret[:8]}..."


def test_rag_api_auth_validation_isolation_dedup_and_redaction(fake_rag_gateway):
    app = create_app(_make_settings(fake_rag_gateway.url))
    with TestClient(app) as client:
        # Unauthenticated requests rejected.
        assert client.post("/api/rag/upload", json={"tenant": "A", "run_id": "run-1", "sample_kind": "text"}).status_code == 401
        assert client.post("/api/rag/query", json={"tenant": "A", "run_id": "run-1", "query": DEFAULT_RAG_QUERY}).status_code == 401

        login = client.post("/api/login", json={"passphrase": PASSPHRASE})
        assert login.status_code == 200
        run_id = login.json()["run_id"]

        # Tenant mismatch and stale run_id rejected without hitting gateway.
        assert client.post("/api/rag/upload", json={"tenant": "B", "run_id": run_id, "sample_kind": "text"}).status_code == 409
        assert client.post("/api/rag/query", json={"tenant": "B", "run_id": run_id, "query": DEFAULT_RAG_QUERY}).status_code == 409
        assert client.post("/api/rag/upload", json={"tenant": "A", "run_id": "run-stale", "sample_kind": "text"}).status_code == 409
        assert client.post("/api/rag/query", json={"tenant": "A", "run_id": "run-stale", "query": DEFAULT_RAG_QUERY}).status_code == 409

        # Invalid payloads rejected cleanly.
        assert client.post("/api/rag/upload", json={"tenant": "A", "run_id": run_id, "sample_kind": "xlsx"}).status_code == 422
        assert client.post("/api/rag/query", json={"tenant": "A", "run_id": run_id, "query": "   "}).status_code == 422
        assert client.post("/api/rag/query", json={"tenant": "A", "run_id": run_id, "query": "x" * 1001}).status_code == 422
        assert client.post("/api/rag/query", json={"tenant": "A", "run_id": run_id, "query": "ok", "top_k": 11}).status_code == 422
        assert len(fake_rag_gateway.requests) == 0

        # Active reset guard blocks RAG operations with 409.
        app.state.sessions._session.reset_in_progress = True
        assert client.post("/api/rag/upload", json={"tenant": "A", "run_id": run_id, "sample_kind": "text"}).status_code == 409
        assert client.post("/api/rag/query", json={"tenant": "A", "run_id": run_id, "query": DEFAULT_RAG_QUERY}).status_code == 409
        app.state.sessions._session.reset_in_progress = False
        assert len(fake_rag_gateway.requests) == 0

        # Upload Tenant A text sample -> 201 created.
        up1 = client.post("/api/rag/upload", json={"tenant": "A", "run_id": run_id, "sample_kind": "text"})
        assert up1.status_code == 201
        _assert_no_secrets(up1.text)
        b1 = up1.json()
        assert b1["ok"] is True
        assert b1["index"] == "handbook"
        assert b1["filename"] == "onboarding-tenant-a.txt"
        assert b1["revision"] == 1
        assert b1["chunk_count"] == 1
        assert b1["outcome"] == "created"
        assert b1["request_id"]
        assert b1["trace_id"]
        assert not app.state.sessions._session.active_ops

        # Retry identical Tenant A text upload -> 200 noop, same document_id & revision.
        up2 = client.post("/api/rag/upload", json={"tenant": "A", "run_id": run_id, "sample_kind": "text"})
        assert up2.status_code == 200
        b2 = up2.json()
        assert b2["ok"] is True
        assert b2["outcome"] == "noop"
        assert b2["revision"] == 1
        assert b2["document_id"] == b1["document_id"]

        # Switch to Tenant B before uploading -> 404 index_not_found, zero Tenant A results.
        assert client.post("/api/tenant", json={"tenant": "B"}).status_code == 200
        q_b_missing = client.post("/api/rag/query", json={"tenant": "B", "run_id": run_id, "query": DEFAULT_RAG_QUERY})
        assert q_b_missing.status_code == 404
        _assert_no_secrets(q_b_missing.text)
        mb = q_b_missing.json()
        assert mb["ok"] is False
        assert mb["error_code"] == "index_not_found"
        assert "handbook" in mb["error"]
        assert "Tenant B" in mb["error"]
        assert "results" not in mb or mb["results"] == []

        # Upload Tenant B PDF -> 201 created, query returns only Tenant B content.
        up_b = client.post("/api/rag/upload", json={"tenant": "B", "run_id": run_id, "sample_kind": "pdf"})
        assert up_b.status_code == 201
        assert up_b.json()["filename"] == "operations-tenant-b.pdf"
        q_b = client.post("/api/rag/query", json={"tenant": "B", "run_id": run_id, "query": DEFAULT_RAG_QUERY, "top_k": 5})
        assert q_b.status_code == 200
        _assert_no_secrets(q_b.text)
        qb_results = q_b.json()["results"]
        assert len(qb_results) == 1
        assert qb_results[0]["filename"] == "operations-tenant-b.pdf"
        assert qb_results[0]["revision"] == 1
        assert qb_results[0]["position"] == 0
        assert "spruce-120" in qb_results[0]["text"]
        assert "maple-30" not in qb_results[0]["text"]

        # Upstream 429 preserves Retry-After and redacts secrets.
        fake_rag_gateway.next_override = (
            429,
            {"Retry-After": "12"},
            {"error": {"type": "rate_limit_exceeded", "message": f"Denied {KEY_B} {PROVISION_TOKEN}"}},
        )
        limited = client.post("/api/rag/query", json={"tenant": "B", "run_id": run_id, "query": DEFAULT_RAG_QUERY})
        assert limited.status_code == 429
        assert limited.headers.get("retry-after") == "12"
        _assert_no_secrets(limited.text)
        assert limited.json()["retry_after"] == "12"
        assert "[REDACTED]" in limited.json()["error"]

        # Upstream 200 echoing secret inside chunk text is redacted.
        fake_rag_gateway.next_override = (
            200,
            {},
            {
                "index": "handbook",
                "results": [
                    {
                        "document_id": "doc-1",
                        "filename": "ops.txt",
                        "revision": 1,
                        "position": 0,
                        "text": f"Leaked {KEY_B} and {PASSPHRASE}",
                    }
                ],
            },
        )
        echoed = client.post("/api/rag/query", json={"tenant": "B", "run_id": run_id, "query": DEFAULT_RAG_QUERY})
        assert echoed.status_code == 200
        _assert_no_secrets(echoed.text)
        assert "[REDACTED]" in echoed.json()["results"][0]["text"]


def test_rag_api_gateway_unreachable_returns_502():
    app = create_app(_make_settings("http://127.0.0.1:1"))
    with TestClient(app) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]
        up = client.post("/api/rag/upload", json={"tenant": "A", "run_id": run_id, "sample_kind": "text"})
        assert up.status_code == 502
        _assert_no_secrets(up.text)
        assert up.json()["ok"] is False
        assert up.json()["error"] == "Gateway unavailable"

        q = client.post("/api/rag/query", json={"tenant": "A", "run_id": run_id, "query": DEFAULT_RAG_QUERY})
        assert q.status_code == 502
        _assert_no_secrets(q.text)
        assert q.json()["ok"] is False
        assert q.json()["error"] == "Gateway unavailable"


def test_rag_upload_and_query_redact_retry_after_header(fake_rag_gateway):
    app = create_app(_make_settings(fake_rag_gateway.url))
    with TestClient(app) as client:
        run_id = client.post("/api/login", json={"passphrase": PASSPHRASE}).json()["run_id"]

        fake_rag_gateway.next_override = (
            429,
            {"Retry-After": f"wait-{KEY_A}"},
            {"error": {"type": "rate_limit_exceeded", "message": "Slow down"}},
        )
        up = client.post("/api/rag/upload", json={"tenant": "A", "run_id": run_id, "sample_kind": "text"})
        assert up.status_code == 429
        _assert_no_secrets(up.headers.get("retry-after", ""))
        _assert_no_secrets(up.text)
        assert "[REDACTED]" in up.headers.get("retry-after", "")

        fake_rag_gateway.next_override = (
            429,
            {"Retry-After": f"wait-{PROVISION_TOKEN}"},
            {"error": {"type": "rate_limit_exceeded", "message": "Slow down"}},
        )
        q = client.post("/api/rag/query", json={"tenant": "A", "run_id": run_id, "query": DEFAULT_RAG_QUERY})
        assert q.status_code == 429
        _assert_no_secrets(q.headers.get("retry-after", ""))
        _assert_no_secrets(q.text)
        assert "[REDACTED]" in q.headers.get("retry-after", "")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{url}/healthz", timeout=1.0)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"UI server did not become ready at {url}")


def _launch_chromium(playwright):
    candidates = [
        *sorted(
            glob.glob(str(Path.home() / ".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell")),
            reverse=True,
        ),
        *sorted(
            glob.glob(str(Path.home() / ".cache/ms-playwright/chromium-*/chrome-linux*/chrome")),
            reverse=True,
        ),
        "/usr/bin/chromium",
    ]
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return playwright.chromium.launch(headless=True, executable_path=path)
    return playwright.chromium.launch(headless=True)


def _assert_no_client_secrets(page) -> None:
    html = page.evaluate("() => document.documentElement.outerHTML")
    local_dump = page.evaluate("() => JSON.stringify(Object.entries(window.localStorage))")
    session_dump = page.evaluate("() => JSON.stringify(Object.entries(window.sessionStorage))")
    cookie_dump = repr(page.context.cookies())
    for secret in (KEY_A, KEY_B, PROVISION_TOKEN, PASSPHRASE):
        assert secret not in html, f"Secret leaked in DOM: {secret[:8]}"
        assert secret not in local_dump, f"Secret leaked in localStorage: {secret[:8]}"
        assert secret not in session_dump, f"Secret leaked in sessionStorage: {secret[:8]}"
        assert secret not in cookie_dump, f"Secret leaked in cookies: {secret[:8]}"


def test_rag_browser_upload_dedup_query_and_tenant_isolation(fake_rag_gateway):
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "GATEWAY_URL": fake_rag_gateway.url,
        "DEMO_PASSPHRASE": PASSPHRASE,
        "DEMO_TENANT_A_KEY": KEY_A,
        "DEMO_TENANT_B_KEY": KEY_B,
        "DEMO_PROVISION_TOKEN": PROVISION_TOKEN,
        "COOKIE_SECURE": "false",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "ui.main:app", "--host", "127.0.0.1", "--port", str(port)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_ready(base_url)
        with sync_playwright() as p:
            browser = _launch_chromium(p)
            try:
                page = browser.new_page()
                console_errors: list[str] = []
                page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
                page.on("pageerror", lambda exc: console_errors.append(str(exc)))

                page.goto(base_url, wait_until="networkidle")
                page.fill("#passphrase-input", PASSPHRASE)
                page.click("#login-btn")
                page.locator("#workspace-view").wait_for(state="visible")

                # Open Step 03 (Retrieval).
                page.click('button[data-step="2"]')
                assert page.locator("#active-title").inner_text() == "Retrieval"
                assert "handbook" in page.locator("#active-panel").inner_text()
                assert "onboarding-tenant-a.txt" in page.locator("#active-panel").inner_text()
                assert "operations-tenant-a.pdf" in page.locator("#active-panel").inner_text()

                # Upload Tenant A text sample -> 201 Document indexed, v1.
                page.click("#rag-upload-text-btn")
                page.locator("#rag-upload-result .status").filter(has_text="201 Document indexed").wait_for(state="visible")
                up_text = page.locator("#rag-upload-result").inner_text()
                assert "onboarding-tenant-a.txt" in up_text
                assert "v1" in up_text

                # Retry identical upload -> 200 Already indexed, preserves v1.
                page.click("#rag-upload-text-btn")
                page.locator("#rag-upload-result .status").filter(has_text="200 Already indexed").wait_for(state="visible")
                assert "v1" in page.locator("#rag-upload-result").inner_text()

                # Upload Tenant A PDF sample -> 201 Document indexed.
                page.click("#rag-upload-pdf-btn")
                page.locator("#rag-upload-result .status").filter(has_text="201 Document indexed").wait_for(state="visible")
                assert "operations-tenant-a.pdf" in page.locator("#rag-upload-result").inner_text()

                # Query handbook for Tenant A -> sees both Tenant A chunks with revision & refs.
                page.click("#rag-search-btn")
                page.locator("#rag-query-result .chunk-card").first.wait_for(state="visible")
                assert page.locator("#rag-query-result .chunk-card").count() == 2
                qa_text = page.locator("#rag-query-result").inner_text()
                assert "maple-30" in qa_text
                assert "cedar-45" in qa_text
                assert "onboarding-tenant-a.txt" in qa_text
                assert "operations-tenant-a.pdf" in qa_text
                assert "v1" in qa_text
                assert "chunk 0" in qa_text

                # Switch to Tenant B before uploading -> query returns 404, zero Tenant A chunks.
                page.click('button[data-tenant="B"]')
                page.locator("#position").filter(has_text="Tenant B").wait_for(state="visible")
                assert "onboarding-tenant-b.txt" in page.locator("#active-panel").inner_text()
                assert page.locator("#rag-query-result .chunk-card").count() == 0
                assert "maple-30" not in page.locator("#active-panel").inner_text()

                page.click("#rag-search-btn")
                page.locator("#rag-query-result .status.rejected").filter(has_text="404").wait_for(state="visible")
                b_missing_text = page.locator("#rag-query-result").inner_text()
                assert "handbook" in b_missing_text
                assert "Tenant B" in b_missing_text
                assert "maple-30" not in b_missing_text
                assert "cedar-45" not in b_missing_text

                # Upload Tenant B text sample & search -> only Tenant B content appears.
                page.click("#rag-upload-text-btn")
                page.locator("#rag-upload-result .status").filter(has_text="201 Document indexed").wait_for(state="visible")
                page.fill("#rag-query-input", "What is the review window for onboarding?")
                page.click("#rag-search-btn")
                page.locator("#rag-query-result .chunk-card").first.wait_for(state="visible")
                assert page.locator("#rag-query-result .chunk-card").count() == 1
                qb_text = page.locator("#rag-query-result").inner_text()
                assert "birch-90" in qb_text
                assert "onboarding-tenant-b.txt" in qb_text
                assert "maple-30" not in qb_text
                assert "cedar-45" not in qb_text

                # Sidebar reflects latest real request evidence.
                sidebar_text = page.locator("#evidence-sidebar").inner_text()
                assert "req-rag-B-" in sidebar_text

                # Verify XSS safety: chunk text containing HTML tags renders literally.
                fake_rag_gateway.next_override = (
                    200,
                    {},
                    {
                        "index": "handbook",
                        "results": [
                            {
                                "document_id": "doc-xss",
                                "filename": "xss.txt",
                                "revision": 2,
                                "position": 1,
                                "text": "<img id='xss-probe' src=x onerror=alert(1)>",
                            }
                        ],
                    },
                )
                page.click("#rag-search-btn")
                page.locator("#rag-query-result .chunk-card").filter(has_text="xss.txt").wait_for(state="visible")
                assert page.locator("#xss-probe").count() == 0
                assert "<img id='xss-probe' src=x onerror=alert(1)>" in page.locator("#rag-query-result").inner_text()

                _assert_no_client_secrets(page)
                # Only the intentional Tenant B 404 index_not_found fetch should log a console error.
                unexpected_console_errors = [
                    msg for msg in console_errors if "404 (Not Found)" not in msg
                ]
                assert not unexpected_console_errors, f"Unexpected console/page errors: {unexpected_console_errors}"
                assert len(console_errors) == 1, f"Expected exactly 1 console error (404 index_not_found), got: {console_errors}"
            finally:
                browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
