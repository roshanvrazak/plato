from __future__ import annotations

import asyncio
import hashlib
import io
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import HTTPException, Request, status
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartParser

from . import db
from .auth import Tenant
from .observability import log, tracer
from .settings import settings

INDEX_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,61}[a-z0-9])?$")
TEXT_MEDIA_TYPES = frozenset({"text/plain", "text/markdown"})
TEXT_EXTENSIONS = frozenset({".txt", ".md"})
PDF_MEDIA_TYPE = "application/pdf"

MAX_CONCURRENT_EMBED_PER_TENANT = 1
MAX_CONCURRENT_EMBED_PER_GATEWAY = 2


class EmbeddingGate:
    """In-process, zero-queue admission control for single-gateway embedding work."""

    def __init__(
        self,
        max_per_tenant: int = MAX_CONCURRENT_EMBED_PER_TENANT,
        max_per_gateway: int = MAX_CONCURRENT_EMBED_PER_GATEWAY,
    ) -> None:
        self._max_per_tenant = max_per_tenant
        self._max_per_gateway = max_per_gateway
        self._active_total = 0
        self._active_by_tenant: dict[str, int] = {}

    @property
    def active_total(self) -> int:
        return self._active_total

    def active_for(self, tenant_id: str) -> int:
        return self._active_by_tenant.get(tenant_id, 0)

    def try_acquire(self, tenant_id: str) -> bool:
        if self._active_total >= self._max_per_gateway:
            return False
        tenant_active = self._active_by_tenant.get(tenant_id, 0)
        if tenant_active >= self._max_per_tenant:
            return False
        self._active_total += 1
        self._active_by_tenant[tenant_id] = tenant_active + 1
        return True

    def release(self, tenant_id: str) -> None:
        tenant_active = self._active_by_tenant.get(tenant_id, 0)
        if tenant_active <= 1:
            self._active_by_tenant.pop(tenant_id, None)
        else:
            self._active_by_tenant[tenant_id] = tenant_active - 1
        if self._active_total > 0:
            self._active_total -= 1

    @asynccontextmanager
    async def slot(self, tenant_id: str):
        if not self.try_acquire(tenant_id):
            raise _rag_error(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "embedding_saturated",
                "Embedding capacity is currently saturated; retry shortly",
            )
        try:
            yield
        finally:
            self.release(tenant_id)


_embed_gate = EmbeddingGate()
_embed_client: httpx.AsyncClient | None = None


def init_client() -> None:
    global _embed_client
    read_timeout = max(65.0, settings.rag_upload_timeout_seconds + 5.0)
    _embed_client = httpx.AsyncClient(
        base_url=settings.ollama_url,
        timeout=httpx.Timeout(connect=5.0, read=read_timeout, write=10.0, pool=5.0),
    )


async def close_client() -> None:
    global _embed_client
    if _embed_client is not None:
        await _embed_client.aclose()
        _embed_client = None


def _rag_error(status_code: int, code: str, message: str, **extra: Any) -> HTTPException:
    detail: dict[str, Any] = {"code": code, "message": message}
    detail.update(extra)
    return HTTPException(status_code=status_code, detail=detail)


def validate_index_name(name: str) -> str:
    if not INDEX_NAME_RE.match(name):
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_index_name",
            "Index name must be 1-63 lowercase URL-safe characters (a-z, 0-9, -, _)",
        )
    return name


def validate_filename(filename: str | None) -> str:
    if not filename or len(filename) > 255:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_filename",
            "Filename must be a non-empty leaf name of at most 255 characters",
        )
    if filename in (".", ".."):
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_filename",
            "Filename must be a leaf name",
        )
    if "/" in filename or "\\" in filename or any(ord(ch) < 32 or ord(ch) == 127 for ch in filename):
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_filename",
            "Filename must not contain path separators or control characters",
        )
    return filename


def _normalize_media_type(content_type: str | None) -> str:
    if not content_type:
        return "application/octet-stream"
    return content_type.split(";", 1)[0].strip().lower()


def _detect_media_type(filename: str, part_content_type: str | None) -> str:
    declared = _normalize_media_type(part_content_type)
    lower_name = filename.lower()
    if declared in TEXT_MEDIA_TYPES:
        return declared
    if declared == PDF_MEDIA_TYPE:
        return PDF_MEDIA_TYPE
    if declared == "application/octet-stream":
        if lower_name.endswith(".pdf"):
            return PDF_MEDIA_TYPE
        if any(lower_name.endswith(ext) for ext in TEXT_EXTENSIONS):
            return "text/markdown" if lower_name.endswith(".md") else "text/plain"
    raise _rag_error(
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        "unsupported_media_type",
        "Only UTF-8 text and text-extractable PDF uploads are supported",
    )


def _extract_pdf_text(raw: bytes) -> str:
    if not raw.startswith(b"%PDF-"):
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_pdf",
            "Uploaded PDF is unreadable or malformed",
        )
    try:
        reader = PdfReader(io.BytesIO(raw), strict=False)
    except (PdfReadError, ValueError, OSError, KeyError, TypeError) as exc:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_pdf",
            "Uploaded PDF is unreadable or malformed",
        ) from exc

    if reader.is_encrypted:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "pdf_encrypted",
            "Encrypted PDFs are not supported",
        )

    try:
        page_count = len(reader.pages)
    except Exception as exc:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_pdf",
            "Uploaded PDF is unreadable or malformed",
        ) from exc

    if page_count > settings.rag_max_pdf_pages:
        raise _rag_error(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "too_many_pages",
            f"PDF exceeds the {settings.rag_max_pdf_pages}-page limit",
        )

    parts: list[str] = []
    total_chars = 0
    for page in reader.pages:
        try:
            page_text = (page.extract_text() or "").replace("\x00", "")
        except Exception as exc:
            raise _rag_error(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                "invalid_pdf",
                "Failed to extract text from PDF",
            ) from exc
        if page_text.strip():
            parts.append(page_text.strip())
            total_chars += len(page_text.strip()) + 2
            if total_chars - 2 > settings.rag_max_chars:
                raise _rag_error(
                    status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    "text_too_large",
                    f"Extracted text exceeds the {settings.rag_max_chars}-character limit",
                )

    combined = "\n\n".join(parts)
    if not combined.strip():
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "no_extractable_text",
            "Uploaded PDF contains no extractable text",
        )
    if len(combined) > settings.rag_max_chars:
        raise _rag_error(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "text_too_large",
            f"Extracted text exceeds the {settings.rag_max_chars}-character limit",
        )
    return combined


def _extract_text(raw: bytes, media_type: str) -> str:
    if len(raw) == 0:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "no_extractable_text",
            "Uploaded file is empty",
        )
    if media_type == PDF_MEDIA_TYPE:
        return _extract_pdf_text(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_utf8",
            "Uploaded text file must be valid UTF-8",
        ) from exc
    if "\x00" in text:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_utf8",
            "Uploaded text file contains NUL bytes",
        )
    if not text.strip():
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "no_extractable_text",
            "Uploaded file contains no extractable text",
        )
    if len(text) > settings.rag_max_chars:
        raise _rag_error(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "text_too_large",
            f"Extracted text exceeds the {settings.rag_max_chars}-character limit",
        )
    return text


def _split_long_block(block: str, chunk_size: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    start = 0
    length = len(block)
    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            ws = block.rfind(" ", start + chunk_size // 2, end)
            if ws > start:
                end = ws
        piece = block[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        next_start = max(start + 1, end - overlap)
        while next_start < length and block[next_start].isspace():
            next_start += 1
        start = next_start
    return pieces


def chunk_text(text: str) -> list[str]:
    chunk_size = settings.rag_chunk_size
    overlap = settings.rag_chunk_overlap
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_block(para, chunk_size, overlap))
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    if not chunks:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "no_extractable_text",
            "Uploaded file contains no extractable text",
        )
    if len(chunks) > settings.rag_max_chunks:
        raise _rag_error(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "chunk_limit_exceeded",
            f"Document exceeds the {settings.rag_max_chunks}-chunk limit",
        )
    return chunks


def _format_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.8g}" for v in vec) + "]"


async def embed_texts(texts: list[str], tenant_id: str | None = None) -> list[list[float]]:
    if tenant_id is not None:
        async with _embed_gate.slot(tenant_id):
            return await _embed_texts_unchecked(texts)
    return await _embed_texts_unchecked(texts)


async def _embed_texts_unchecked(texts: list[str]) -> list[list[float]]:
    if _embed_client is None:
        raise _rag_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "embedding_unavailable",
            "Embedding service is not initialized",
        )
    try:
        resp = await _embed_client.post(
            "/api/embed",
            json={"model": settings.embedding_model, "input": texts},
        )
    except httpx.HTTPError as exc:
        raise _rag_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "embedding_unavailable",
            "Embedding service is unavailable",
        ) from exc

    if resp.status_code != 200:
        raise _rag_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "embedding_unavailable",
            "Embedding service returned an error",
        )
    try:
        payload = resp.json()
        embeddings = payload["embeddings"]
    except (ValueError, KeyError, TypeError) as exc:
        raise _rag_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "embedding_unavailable",
            "Embedding service returned an invalid response",
        ) from exc

    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise _rag_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "embedding_unavailable",
            "Embedding response count mismatch",
        )
    expected_dim = settings.embedding_dim
    validated: list[list[float]] = []
    for vec in embeddings:
        if not isinstance(vec, list) or len(vec) != expected_dim:
            raise _rag_error(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "embedding_unavailable",
                "Embedding vector dimension mismatch",
            )
        try:
            validated.append([float(v) for v in vec])
        except (TypeError, ValueError) as exc:
            raise _rag_error(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "embedding_unavailable",
                "Embedding vector contains non-numeric values",
            ) from exc
    return validated


async def read_capped_body(request: Request) -> bytes:
    max_bytes = settings.rag_max_request_bytes
    cl_header = request.headers.get("content-length")
    if cl_header is not None:
        try:
            cl = int(cl_header)
        except ValueError as exc:
            raise _rag_error(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                "invalid_content_length",
                "Invalid Content-Length header",
            ) from exc
        if cl < 0:
            raise _rag_error(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                "invalid_content_length",
                "Invalid Content-Length header",
            )
        if cl > max_bytes:
            raise _rag_error(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                "request_too_large",
                f"Request body exceeds the {max_bytes}-byte limit",
            )

    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_bytes:
            raise _rag_error(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                "request_too_large",
                f"Request body exceeds the {max_bytes}-byte limit",
            )
        buf.extend(chunk)
    return bytes(buf)


async def _bytes_stream(raw: bytes):
    yield raw


@dataclass
class ParsedUpload:
    filename: str
    content_type: str | None
    raw_bytes: bytes
    expected_revision: int | None


async def parse_upload_request(request: Request) -> ParsedUpload:
    content_type = _normalize_media_type(request.headers.get("content-type"))
    if content_type != "multipart/form-data":
        raise _rag_error(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "unsupported_media_type",
            "Upload must use multipart/form-data",
        )

    raw_body = await read_capped_body(request)
    form = await MultiPartParser(
        request.headers,
        _bytes_stream(raw_body),
        max_files=5,
        max_fields=10,
    ).parse()
    try:
        files = [v for k, v in form.multi_items() if k == "file" and isinstance(v, UploadFile)]
        extra_files = [v for k, v in form.multi_items() if k != "file" and isinstance(v, UploadFile)]
        if extra_files or len(files) != 1:
            raise _rag_error(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                "invalid_upload",
                "Exactly one 'file' multipart field is required",
            )
        upload = files[0]
        filename = validate_filename(upload.filename)
        raw_bytes = await upload.read(settings.rag_max_file_bytes + 1)
        if len(raw_bytes) > settings.rag_max_file_bytes:
            raise _rag_error(
                status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                "file_too_large",
                f"File exceeds the {settings.rag_max_file_bytes}-byte limit",
            )

        expected_revision: int | None = None
        rev_values = [v for k, v in form.multi_items() if k == "expected_revision" and isinstance(v, str)]
        if len(rev_values) > 1:
            raise _rag_error(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                "invalid_expected_revision",
                "expected_revision must be provided at most once",
            )
        if rev_values and rev_values[0].strip() != "":
            try:
                expected_revision = int(rev_values[0].strip())
            except ValueError as exc:
                raise _rag_error(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "invalid_expected_revision",
                    "expected_revision must be a positive integer",
                ) from exc
            if expected_revision < 1:
                raise _rag_error(
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    "invalid_expected_revision",
                    "expected_revision must be a positive integer",
                )

        return ParsedUpload(
            filename=filename,
            content_type=upload.content_type,
            raw_bytes=raw_bytes,
            expected_revision=expected_revision,
        )
    finally:
        await form.close()


@dataclass
class UploadResult:
    index: str
    document_id: str
    filename: str
    revision: int
    chunk_count: int
    outcome: str
    status_code: int


@dataclass
class RetrievedChunk:
    document_id: str
    filename: str
    revision: int
    position: int
    text: str


async def _publish_document(
    tenant: Tenant,
    index_name: str,
    filename: str,
    content_sha256: str,
    media_type: str,
    chunks: list[str],
    embeddings: list[list[float]],
    expected_revision: int | None,
) -> UploadResult:
    lock_key = f"rag:{tenant.id}:{index_name}:{filename}"
    async with db.conn() as c:
        async with c.transaction():
            await c.execute("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", lock_key)
            idx_row = await c.fetchrow(
                """
                INSERT INTO rag_indices (tenant_id, name)
                VALUES ($1, $2)
                ON CONFLICT (tenant_id, name) DO UPDATE SET name = EXCLUDED.name
                RETURNING id
                """,
                tenant.id,
                index_name,
            )
            index_id = idx_row["id"]

            doc_row = await c.fetchrow(
                """
                SELECT id, content_sha256, revision, chunk_count
                FROM rag_documents
                WHERE tenant_id = $1 AND index_id = $2 AND filename = $3
                FOR UPDATE
                """,
                tenant.id,
                index_id,
                filename,
            )
            if doc_row is not None:
                if doc_row["content_sha256"] == content_sha256:
                    return UploadResult(
                        index=index_name,
                        document_id=str(doc_row["id"]),
                        filename=filename,
                        revision=int(doc_row["revision"]),
                        chunk_count=int(doc_row["chunk_count"]),
                        outcome="noop",
                        status_code=status.HTTP_200_OK,
                    )
                current_rev = int(doc_row["revision"])
                if expected_revision is None:
                    raise _rag_error(
                        status.HTTP_409_CONFLICT,
                        "revision_required",
                        "expected_revision is required to replace an existing document",
                        current_revision=current_rev,
                    )
                if expected_revision != current_rev:
                    raise _rag_error(
                        status.HTTP_412_PRECONDITION_FAILED,
                        "revision_conflict",
                        "expected_revision does not match the current revision",
                        current_revision=current_rev,
                    )

                new_rev = current_rev + 1
                doc_id = doc_row["id"]
                await c.execute(
                    """
                    UPDATE rag_documents
                    SET content_sha256 = $1,
                        media_type = $2,
                        revision = $3,
                        chunk_count = $4,
                        updated_at = NOW()
                    WHERE tenant_id = $5 AND index_id = $6 AND id = $7
                    """,
                    content_sha256,
                    media_type,
                    new_rev,
                    len(chunks),
                    tenant.id,
                    index_id,
                    doc_id,
                )
                await c.execute(
                    "DELETE FROM rag_chunks WHERE tenant_id = $1 AND index_id = $2 AND document_id = $3",
                    tenant.id,
                    index_id,
                    doc_id,
                )
                chunk_rows = [
                    (tenant.id, index_id, doc_id, new_rev, pos, text, _format_pgvector(vec))
                    for pos, (text, vec) in enumerate(zip(chunks, embeddings))
                ]
                await c.executemany(
                    """
                    INSERT INTO rag_chunks (
                        tenant_id, index_id, document_id, revision, position, content, embedding
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7::vector)
                    """,
                    chunk_rows,
                )
                return UploadResult(
                    index=index_name,
                    document_id=str(doc_id),
                    filename=filename,
                    revision=new_rev,
                    chunk_count=len(chunks),
                    outcome="replaced",
                    status_code=status.HTTP_200_OK,
                )

            new_doc = await c.fetchrow(
                """
                INSERT INTO rag_documents (
                    tenant_id, index_id, filename, content_sha256, media_type, revision, chunk_count
                )
                VALUES ($1, $2, $3, $4, $5, 1, $6)
                RETURNING id, revision, chunk_count
                """,
                tenant.id,
                index_id,
                filename,
                content_sha256,
                media_type,
                len(chunks),
            )
            doc_id = new_doc["id"]
            chunk_rows = [
                (tenant.id, index_id, doc_id, 1, pos, text, _format_pgvector(vec))
                for pos, (text, vec) in enumerate(zip(chunks, embeddings))
            ]
            await c.executemany(
                """
                INSERT INTO rag_chunks (
                    tenant_id, index_id, document_id, revision, position, content, embedding
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7::vector)
                """,
                chunk_rows,
            )
            return UploadResult(
                index=index_name,
                document_id=str(doc_id),
                filename=filename,
                revision=int(new_doc["revision"]),
                chunk_count=int(new_doc["chunk_count"]),
                outcome="created",
                status_code=status.HTTP_201_CREATED,
            )


async def upload_document(tenant: Tenant, index_name: str, upload: ParsedUpload) -> UploadResult:
    index_name = validate_index_name(index_name)
    media_type = _detect_media_type(upload.filename, upload.content_type)

    with tracer.start_as_current_span("rag.upload") as span:
        span.set_attribute("plato.tenant.id", tenant.id)
        span.set_attribute("plato.tenant.name", tenant.name)
        span.set_attribute("rag.index", index_name)
        span.set_attribute("rag.media_type", media_type)
        span.set_attribute("rag.byte_size", len(upload.raw_bytes))

        try:
            async with asyncio.timeout(settings.rag_upload_timeout_seconds):
                text = await asyncio.to_thread(_extract_text, upload.raw_bytes, media_type)
                chunks = chunk_text(text)
                content_sha256 = hashlib.sha256(upload.raw_bytes).hexdigest()
                span.set_attribute("rag.chunk_count", len(chunks))

                # Fast-path check before calling embeddings: identical retries are no-ops,
                # and missing/stale expected_revision on different bytes fails fast.
                async with db.conn() as c:
                    existing = await c.fetchrow(
                        """
                        SELECT d.id, d.content_sha256, d.revision, d.chunk_count
                        FROM rag_documents d
                        JOIN rag_indices i
                          ON i.id = d.index_id
                         AND i.tenant_id = d.tenant_id
                        WHERE i.tenant_id = $1 AND i.name = $2 AND d.filename = $3
                        """,
                        tenant.id,
                        index_name,
                        upload.filename,
                    )
                if existing is not None:
                    if existing["content_sha256"] == content_sha256:
                        result = UploadResult(
                            index=index_name,
                            document_id=str(existing["id"]),
                            filename=upload.filename,
                            revision=int(existing["revision"]),
                            chunk_count=int(existing["chunk_count"]),
                            outcome="noop",
                            status_code=status.HTTP_200_OK,
                        )
                        span.set_attribute("rag.outcome", result.outcome)
                        span.set_attribute("rag.revision", result.revision)
                        log.info(
                            "rag.upload.completed",
                            tenant=tenant.name,
                            index=index_name,
                            outcome=result.outcome,
                            revision=result.revision,
                            chunk_count=result.chunk_count,
                            media_type=media_type,
                        )
                        return result
                    current_rev = int(existing["revision"])
                    if upload.expected_revision is None:
                        raise _rag_error(
                            status.HTTP_409_CONFLICT,
                            "revision_required",
                            "expected_revision is required to replace an existing document",
                            current_revision=current_rev,
                        )
                    if upload.expected_revision != current_rev:
                        raise _rag_error(
                            status.HTTP_412_PRECONDITION_FAILED,
                            "revision_conflict",
                            "expected_revision does not match the current revision",
                            current_revision=current_rev,
                        )

                embeddings = await embed_texts(chunks, tenant_id=tenant.id)
                result = await _publish_document(
                    tenant=tenant,
                    index_name=index_name,
                    filename=upload.filename,
                    content_sha256=content_sha256,
                    media_type=media_type,
                    chunks=chunks,
                    embeddings=embeddings,
                    expected_revision=upload.expected_revision,
                )
        except TimeoutError as exc:
            span.set_attribute("rag.error_code", "rag_deadline_exceeded")
            log.warning("rag.upload.timeout", tenant=tenant.name, index=index_name)
            raise _rag_error(
                status.HTTP_504_GATEWAY_TIMEOUT,
                "rag_deadline_exceeded",
                "Upload processing deadline exceeded",
            ) from exc
        except HTTPException as exc:
            code = exc.detail.get("code", "rag_error") if isinstance(exc.detail, dict) else "rag_error"
            span.set_attribute("rag.error_code", code)
            log.warning(
                "rag.upload.rejected",
                tenant=tenant.name,
                index=index_name,
                status_code=exc.status_code,
                error_code=code,
            )
            raise

        span.set_attribute("rag.outcome", result.outcome)
        span.set_attribute("rag.revision", result.revision)
        log.info(
            "rag.upload.completed",
            tenant=tenant.name,
            index=index_name,
            outcome=result.outcome,
            revision=result.revision,
            chunk_count=result.chunk_count,
            media_type=media_type,
        )
        return result


def validate_query_body(body: Any) -> tuple[str, int]:
    if not isinstance(body, dict):
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_query",
            "Request body must be a JSON object",
        )
    raw_q = body.get("q")
    if not isinstance(raw_q, str):
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_query",
            "Field 'q' must be a string",
        )
    q = raw_q.strip()
    if len(q) < 1 or len(q) > 1000:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_query",
            "Trimmed 'q' must be between 1 and 1000 characters",
        )
    raw_top_k = body.get("top_k", 5)
    if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int):
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_query",
            "Field 'top_k' must be an integer between 1 and 20",
        )
    if raw_top_k < 1 or raw_top_k > 20:
        raise _rag_error(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "invalid_query",
            "Field 'top_k' must be an integer between 1 and 20",
        )
    return q, raw_top_k


async def fetch_dense_candidates(
    conn: Any,
    tenant_id: str,
    index_id: str,
    query_embedding_pg: str,
    limit: int,
) -> list[dict[str, Any]]:
    rows = await conn.fetch(
        """
        SELECT c.id, c.tenant_id, c.index_id, c.document_id, d.filename, c.revision,
               c.position, c.content,
               ROW_NUMBER() OVER (ORDER BY c.embedding <=> $1::vector ASC, c.id ASC) AS rnk
        FROM rag_chunks c
        JOIN rag_documents d
          ON d.id = c.document_id
         AND d.index_id = c.index_id
         AND d.tenant_id = c.tenant_id
        WHERE c.tenant_id = $2
          AND c.index_id = $3
        ORDER BY c.embedding <=> $1::vector ASC, c.id ASC
        LIMIT $4
        """,
        query_embedding_pg,
        tenant_id,
        index_id,
        limit,
    )
    return [dict(r) for r in rows]


RRF_K = 60
RETRIEVAL_CANDIDATE_LIMIT = 50


async def fetch_keyword_candidates(
    conn: Any,
    tenant_id: str,
    index_id: str,
    query_text: str,
    limit: int,
) -> list[dict[str, Any]]:
    # Build a safe OR-combined tsquery from plainto_tsquery so distinctive terms
    # still retrieve passages when other query terms are phrased differently;
    # ts_rank_cd naturally promotes chunks matching more query terms.
    rows = await conn.fetch(
        """
        WITH parsed AS (
            SELECT plainto_tsquery('english', $4) AS raw_q
        ),
        or_q AS (
            SELECT CASE
                WHEN numnode(raw_q) > 0
                THEN replace(raw_q::text, ' & ', ' | ')::tsquery
                ELSE NULL::tsquery
            END AS query
            FROM parsed
        )
        SELECT c.id, c.tenant_id, c.index_id, c.document_id, d.filename, c.revision,
               c.position, c.content,
               ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.content_tsv, or_q.query) DESC, c.id ASC) AS rnk
        FROM rag_chunks c
        JOIN rag_documents d
          ON d.id = c.document_id
         AND d.index_id = c.index_id
         AND d.tenant_id = c.tenant_id
        CROSS JOIN or_q
        WHERE c.tenant_id = $1
          AND c.index_id = $2
          AND or_q.query IS NOT NULL
          AND c.content_tsv @@ or_q.query
        ORDER BY ts_rank_cd(c.content_tsv, or_q.query) DESC, c.id ASC
        LIMIT $3
        """,
        tenant_id,
        index_id,
        limit,
        query_text,
    )
    return [dict(r) for r in rows]


def fuse_rrf(
    dense_candidates: list[dict[str, Any]],
    keyword_candidates: list[dict[str, Any]],
    top_k: int,
) -> list[RetrievedChunk]:
    scores: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}
    for branch in (dense_candidates, keyword_candidates):
        for row in branch:
            cid = str(row["id"])
            records[cid] = row
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + int(row["rnk"]))
    ranked_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], records[cid]["filename"], int(records[cid]["position"]), cid),
    )[:top_k]
    return [
        RetrievedChunk(
            document_id=str(records[cid]["document_id"]),
            filename=records[cid]["filename"],
            revision=int(records[cid]["revision"]),
            position=int(records[cid]["position"]),
            text=records[cid]["content"],
        )
        for cid in ranked_ids
    ]


async def query_index(tenant: Tenant, index_name: str, q: str, top_k: int) -> list[RetrievedChunk]:
    index_name = validate_index_name(index_name)
    with tracer.start_as_current_span("rag.query") as span:
        span.set_attribute("plato.tenant.id", tenant.id)
        span.set_attribute("plato.tenant.name", tenant.name)
        span.set_attribute("rag.index", index_name)
        span.set_attribute("rag.top_k", top_k)

        try:
            async with asyncio.timeout(settings.rag_query_timeout_seconds):
                async with db.conn() as c:
                    idx = await c.fetchrow(
                        "SELECT id FROM rag_indices WHERE tenant_id = $1 AND name = $2",
                        tenant.id,
                        index_name,
                    )
                if not idx:
                    raise _rag_error(
                        status.HTTP_404_NOT_FOUND,
                        "index_not_found",
                        "RAG index not found",
                    )
                index_id = idx["id"]

                query_vec = (await embed_texts([q], tenant_id=tenant.id))[0]
                query_vec_pg = _format_pgvector(query_vec)
                cand_limit = max(top_k, RETRIEVAL_CANDIDATE_LIMIT)

                async with db.conn() as c:
                    dense = await fetch_dense_candidates(c, tenant.id, index_id, query_vec_pg, cand_limit)
                    keyword = await fetch_keyword_candidates(c, tenant.id, index_id, q, cand_limit)

                results = fuse_rrf(dense, keyword, top_k)
        except TimeoutError as exc:
            span.set_attribute("rag.error_code", "rag_deadline_exceeded")
            log.warning("rag.query.timeout", tenant=tenant.name, index=index_name)
            raise _rag_error(
                status.HTTP_504_GATEWAY_TIMEOUT,
                "rag_deadline_exceeded",
                "Query processing deadline exceeded",
            ) from exc
        except HTTPException as exc:
            code = exc.detail.get("code", "rag_error") if isinstance(exc.detail, dict) else "rag_error"
            span.set_attribute("rag.error_code", code)
            log.warning(
                "rag.query.rejected",
                tenant=tenant.name,
                index=index_name,
                status_code=exc.status_code,
                error_code=code,
            )
            raise

        span.set_attribute("rag.results_count", len(results))
        log.info(
            "rag.query.completed",
            tenant=tenant.name,
            index=index_name,
            top_k=top_k,
            results_count=len(results),
        )
        return results
