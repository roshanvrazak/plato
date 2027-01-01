"""Integration tests for issue #24: text-extractable PDF upload, retrieval, and limits."""
from __future__ import annotations

import io

import httpx
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from conftest import GatewayEnv


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_text_pdf(pages: list[str], *, password: str | None = None) -> bytes:
    """Build a valid multi-page text-extractable PDF using pure pypdf."""
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for page_text in pages:
        page = writer.add_blank_page(width=612, height=792)
        font_ref = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref}),
        })
        if page_text:
            lines = []
            y = 740
            for line in page_text.splitlines():
                lines.append(f"BT /F1 12 Tf 50 {y} Td ({_pdf_escape(line)}) Tj ET")
                y -= 16
            stream = DecodedStreamObject()
            stream.set_data("\n".join(lines).encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password is not None:
        writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _upload_pdf(
    base_url: str,
    api_key: str,
    index: str,
    filename: str,
    content: bytes,
    content_type: str = "application/pdf",
    expected_revision: int | None = None,
) -> httpx.Response:
    data = {}
    if expected_revision is not None:
        data["expected_revision"] = str(expected_revision)
    return httpx.post(
        f"{base_url}/v1/rag/indices/{index}/documents",
        headers={"X-API-Key": api_key},
        files={"file": (filename, content, content_type)},
        data=data,
        timeout=30.0,
    )


def test_pdf_upload_and_retrieval_returns_source_reference(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")
    pdf_bytes = make_text_pdf([
        "Plato incident runbook for regional failover drill.",
        "Escalate amber alerts to the duty commander within fifteen minutes.",
    ])

    r = _upload_pdf(gateway_env.gateway_url, key_a, "handbook", "runbook.pdf", pdf_bytes)
    assert r.status_code == 201, r.text
    meta = r.json()
    assert meta["index"] == "handbook"
    assert meta["filename"] == "runbook.pdf"
    assert meta["revision"] == 1
    assert meta["chunk_count"] >= 1
    assert meta["outcome"] == "created"
    doc_id = meta["document_id"]

    # Retrieve via the exact same query endpoint
    q = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/handbook/query",
        headers={"X-API-Key": key_a},
        json={"q": "duty commander amber alerts"},
    )
    assert q.status_code == 200, q.text
    results = q.json()["results"]
    assert len(results) >= 1
    top = results[0]
    assert top["document_id"] == doc_id
    assert top["filename"] == "runbook.pdf"
    assert top["revision"] == 1
    assert top["position"] == 0
    assert "duty commander" in top["text"]

    # Identical PDF retry is a no-op
    r_retry = _upload_pdf(gateway_env.gateway_url, key_a, "handbook", "runbook.pdf", pdf_bytes)
    assert r_retry.status_code == 200
    assert r_retry.json()["outcome"] == "noop"
    assert r_retry.json()["document_id"] == doc_id


def test_pdf_rejections_leave_no_index_and_preserve_existing_content(gateway_env: GatewayEnv):
    _, key_a = gateway_env.create_tenant("tenant-a")

    # Corrupt PDF -> 422
    r_corrupt = _upload_pdf(gateway_env.gateway_url, key_a, "pdfs", "broken.pdf", b"%PDF-1.4 garbage bytes")
    assert r_corrupt.status_code == 422, r_corrupt.text
    assert r_corrupt.json()["detail"]["code"] == "invalid_pdf"

    # Non-PDF bytes claiming application/pdf -> 422
    r_fake = _upload_pdf(gateway_env.gateway_url, key_a, "pdfs", "fake.pdf", b"not a pdf at all")
    assert r_fake.status_code == 422, r_fake.text
    assert r_fake.json()["detail"]["code"] == "invalid_pdf"

    # Encrypted PDF -> 422
    enc_pdf = make_text_pdf(["Secret encrypted content."], password="secret")
    r_enc = _upload_pdf(gateway_env.gateway_url, key_a, "pdfs", "enc.pdf", enc_pdf)
    assert r_enc.status_code == 422, r_enc.text
    assert r_enc.json()["detail"]["code"] == "pdf_encrypted"

    # Textless PDF -> 422
    blank_pdf = make_text_pdf(["", ""])
    r_blank = _upload_pdf(gateway_env.gateway_url, key_a, "pdfs", "scan.pdf", blank_pdf)
    assert r_blank.status_code == 422, r_blank.text
    assert r_blank.json()["detail"]["code"] == "no_extractable_text"

    # > 25 pages -> 413
    too_many_pages = make_text_pdf([f"Page {i} text content." for i in range(1, 27)])
    r_pages = _upload_pdf(gateway_env.gateway_url, key_a, "pdfs", "long.pdf", too_many_pages)
    assert r_pages.status_code == 413, r_pages.text
    assert r_pages.json()["detail"]["code"] == "too_many_pages"

    # > 50,000 extracted characters -> 413 (under 25 pages)
    long_line = "X" * 80
    big_pages = ["\n".join([long_line] * 40) for _ in range(17)]  # ~54,400 chars
    big_text_pdf = make_text_pdf(big_pages)
    r_chars = _upload_pdf(gateway_env.gateway_url, key_a, "pdfs", "dense.pdf", big_text_pdf)
    assert r_chars.status_code == 413, r_chars.text
    assert r_chars.json()["detail"]["code"] == "text_too_large"

    # Unsupported media -> 415
    r_unsup = _upload_pdf(gateway_env.gateway_url, key_a, "pdfs", "sheet.xlsx", b"PK\x03\x04", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    assert r_unsup.status_code == 415
    assert r_unsup.json()["detail"]["code"] == "unsupported_media_type"

    # None of the rejected first PDFs created an index
    assert gateway_env.psql("SELECT COUNT(*) FROM rag_indices;") == "0"

    # Now upload a valid PDF, then verify rejected replacement leaves it unchanged
    valid_pdf = make_text_pdf(["Baseline valid quartz telemetry guide."])
    r_ok = _upload_pdf(gateway_env.gateway_url, key_a, "pdfs", "guide.pdf", valid_pdf)
    assert r_ok.status_code == 201
    doc_id = r_ok.json()["document_id"]

    r_bad_replace = _upload_pdf(
        gateway_env.gateway_url, key_a, "pdfs", "guide.pdf", enc_pdf, expected_revision=1
    )
    assert r_bad_replace.status_code == 422
    assert r_bad_replace.json()["detail"]["code"] == "pdf_encrypted"

    q = httpx.post(
        f"{gateway_env.gateway_url}/v1/rag/indices/pdfs/query",
        headers={"X-API-Key": key_a},
        json={"q": "quartz telemetry"},
    )
    assert q.status_code == 200
    assert len(q.json()["results"]) == 1
    assert q.json()["results"][0]["document_id"] == doc_id
    assert q.json()["results"][0]["revision"] == 1
    assert "quartz telemetry" in q.json()["results"][0]["text"]
