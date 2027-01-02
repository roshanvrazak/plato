from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class GatewayUpstreamError(Exception):
    pass


@dataclass(frozen=True)
class GatewayResponse:
    status_code: int
    json_body: dict[str, Any] | None
    text_body: str
    request_id: str | None
    trace_id: str | None
    retry_after: str | None


def _header_or_none(headers: httpx.Headers, name: str) -> str | None:
    value = headers.get(name)
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _to_gateway_response(response: httpx.Response) -> GatewayResponse:
    raw_text = response.text
    json_body: dict[str, Any] | None = None
    if raw_text:
        try:
            parsed = response.json()
            if isinstance(parsed, dict):
                json_body = parsed
        except ValueError:
            json_body = None

    return GatewayResponse(
        status_code=response.status_code,
        json_body=json_body,
        text_body=raw_text,
        request_id=_header_or_none(response.headers, "x-request-id"),
        trace_id=_header_or_none(response.headers, "x-trace-id"),
        retry_after=_header_or_none(response.headers, "retry-after"),
    )


class GatewayClient:
    def __init__(self, gateway_url: str, *, timeout_seconds: float = 120.0) -> None:
        self._client = httpx.AsyncClient(
            base_url=gateway_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_seconds, connect=10.0),
            follow_redirects=False,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat_completion(self, *, api_key: str, body: dict[str, Any]) -> GatewayResponse:
        payload = {**body, "stream": False}
        try:
            response = await self._client.post(
                "/v1/chat/completions",
                headers={"X-API-Key": api_key},
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise GatewayUpstreamError(f"Gateway request failed: {exc.__class__.__name__}") from None

        return _to_gateway_response(response)

    async def rag_upload_document(
        self,
        *,
        api_key: str,
        index_name: str,
        filename: str,
        content_bytes: bytes,
        media_type: str,
    ) -> GatewayResponse:
        try:
            response = await self._client.post(
                f"/v1/rag/indices/{index_name}/documents",
                headers={"X-API-Key": api_key},
                files={"file": (filename, content_bytes, media_type)},
            )
        except httpx.HTTPError as exc:
            raise GatewayUpstreamError(f"Gateway request failed: {exc.__class__.__name__}") from None

        return _to_gateway_response(response)

    async def rag_query(
        self,
        *,
        api_key: str,
        index_name: str,
        query: str,
        top_k: int = 5,
    ) -> GatewayResponse:
        try:
            response = await self._client.post(
                f"/v1/rag/indices/{index_name}/query",
                headers={"X-API-Key": api_key},
                json={"q": query, "top_k": top_k},
            )
        except httpx.HTTPError as exc:
            raise GatewayUpstreamError(f"Gateway request failed: {exc.__class__.__name__}") from None

        return _to_gateway_response(response)
