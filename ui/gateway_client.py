from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx


class GatewayUpstreamError(Exception):
    pass


@dataclass(frozen=True)
class ProvisionedTenant:
    tenant_id: str
    name: str
    role: str
    run_id: str
    api_key: str = field(repr=False)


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

    async def provision_demo_tenant(
        self,
        *,
        provision_token: str,
        role: str,
        run_id: str,
    ) -> ProvisionedTenant:
        try:
            response = await self._client.post(
                "/internal/demo/tenants",
                headers={"X-Demo-Provision-Token": provision_token},
                json={"role": role, "run_id": run_id},
            )
        except httpx.HTTPError as exc:
            raise GatewayUpstreamError(f"Tenant provisioning failed: {exc.__class__.__name__}") from None

        if response.status_code != 201:
            raise GatewayUpstreamError(
                f"Tenant provisioning for Tenant {role} failed (HTTP {response.status_code})."
            )

        try:
            data = response.json()
        except ValueError:
            raise GatewayUpstreamError(
                f"Tenant provisioning for Tenant {role} returned invalid JSON."
            ) from None

        if not isinstance(data, dict):
            raise GatewayUpstreamError(
                f"Tenant provisioning for Tenant {role} returned an unexpected response."
            )

        tenant_id = data.get("tenant_id")
        api_key = data.get("api_key")
        name = data.get("name", "")
        resp_role = data.get("role", role)
        resp_run_id = data.get("run_id", run_id)

        if (
            not isinstance(tenant_id, str)
            or not tenant_id.strip()
            or not isinstance(api_key, str)
            or not api_key.strip()
            or not isinstance(name, str)
            or resp_role != role
            or resp_run_id != run_id
        ):
            raise GatewayUpstreamError(
                f"Tenant provisioning for Tenant {role} returned incomplete credentials."
            )

        return ProvisionedTenant(
            tenant_id=tenant_id.strip(),
            name=name.strip(),
            role=role,
            run_id=run_id,
            api_key=api_key.strip(),
        )
