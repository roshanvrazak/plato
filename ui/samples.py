from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .session import TenantRole

SampleKind = Literal["text", "pdf"]

DEMO_INDEX_NAME = "handbook"
DEFAULT_RAG_QUERY = "What is the review window?"


@dataclass(frozen=True)
class SampleDoc:
    tenant: TenantRole
    kind: SampleKind
    filename: str
    media_type: str
    content_bytes: bytes
    index_name: str = DEMO_INDEX_NAME
    summary: str = ""


def _pdf_escape(text: str) -> bytes:
    escaped = (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )
    return escaped.encode("latin-1")


def _build_minimal_pdf(lines: list[str]) -> bytes:
    """Build a deterministic, spec-compliant single-page PDF 1.4 with extractable text."""
    stream_lines = [b"BT", b"/F1 12 Tf", b"16 TL", b"50 750 Td"]
    for idx, line in enumerate(lines):
        if idx > 0:
            stream_lines.append(b"T*")
        stream_lines.append(b"(" + _pdf_escape(line) + b") Tj")
    stream_lines.append(b"ET")
    content_stream = b"\n".join(stream_lines) + b"\n"

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n"
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\n"
            b"endobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(content_stream)} >>\nstream\n".encode("ascii")
            + content_stream
            + b"endstream\nendobj\n"
        ),
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


_SAMPLES: dict[tuple[TenantRole, SampleKind], SampleDoc] = {
    ("A", "text"): SampleDoc(
        tenant="A",
        kind="text",
        filename="onboarding-tenant-a.txt",
        media_type="text/plain",
        content_bytes=(
            "Tenant A Handbook — Onboarding Policy\n\n"
            "This synthetic handbook document belongs exclusively to Tenant A.\n"
            "For Tenant A onboarding submissions, the standard review window is 30 days.\n"
            "Reference token: maple-30.\n"
            "Escalations after the 30-day review window go to the Tenant A operations desk.\n"
        ).encode("utf-8"),
        summary="Tenant A onboarding policy (30 days, maple-30)",
    ),
    ("A", "pdf"): SampleDoc(
        tenant="A",
        kind="pdf",
        filename="operations-tenant-a.pdf",
        media_type="application/pdf",
        content_bytes=_build_minimal_pdf([
            "Tenant A Handbook - Operations Addendum",
            "This synthetic PDF belongs exclusively to Tenant A.",
            "For Tenant A operations exceptions, the review window is 45 days.",
            "Reference token: cedar-45.",
            "Contact the Tenant A handbook owner before closing a review.",
        ]),
        summary="Tenant A operations PDF (45 days, cedar-45)",
    ),
    ("B", "text"): SampleDoc(
        tenant="B",
        kind="text",
        filename="onboarding-tenant-b.txt",
        media_type="text/plain",
        content_bytes=(
            "Tenant B Handbook — Onboarding Policy\n\n"
            "This synthetic handbook document belongs exclusively to Tenant B.\n"
            "For Tenant B onboarding submissions, the standard review window is 90 days.\n"
            "Reference token: birch-90.\n"
            "Escalations after the 90-day review window go to the Tenant B compliance desk.\n"
        ).encode("utf-8"),
        summary="Tenant B onboarding policy (90 days, birch-90)",
    ),
    ("B", "pdf"): SampleDoc(
        tenant="B",
        kind="pdf",
        filename="operations-tenant-b.pdf",
        media_type="application/pdf",
        content_bytes=_build_minimal_pdf([
            "Tenant B Handbook - Operations Addendum",
            "This synthetic PDF belongs exclusively to Tenant B.",
            "For Tenant B operations exceptions, the review window is 120 days.",
            "Reference token: spruce-120.",
            "Contact the Tenant B handbook owner before closing a review.",
        ]),
        summary="Tenant B operations PDF (120 days, spruce-120)",
    ),
}


def get_sample(tenant: TenantRole, kind: SampleKind) -> SampleDoc:
    key = (tenant, kind)
    if key not in _SAMPLES:
        raise ValueError(f"Unknown sample ({tenant!r}, {kind!r})")
    return _SAMPLES[key]


def list_samples(tenant: TenantRole) -> list[SampleDoc]:
    return [get_sample(tenant, "text"), get_sample(tenant, "pdf")]
