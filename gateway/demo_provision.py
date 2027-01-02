from __future__ import annotations

import hmac
import re
import secrets
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import db
from .auth import hash_api_key
from .observability import log
from .settings import settings

DemoRole = Literal["A", "B"]

RUN_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")


@dataclass(frozen=True)
class DemoTenantProfile:
    role: DemoRole
    allowed_models: tuple[str, ...]
    req_capacity: int
    req_refill_per_sec: Decimal
    token_capacity: int
    token_refill_per_sec: Decimal
    daily_token_budget: int
    daily_budget_pence: Decimal


DEMO_TENANT_PROFILES: dict[DemoRole, DemoTenantProfile] = {
    "A": DemoTenantProfile(
        role="A",
        allowed_models=("local-llama3",),
        req_capacity=20,
        req_refill_per_sec=Decimal("1"),
        token_capacity=450,
        token_refill_per_sec=Decimal("0.05"),
        daily_token_budget=100000,
        daily_budget_pence=Decimal("100.0000"),
    ),
    "B": DemoTenantProfile(
        role="B",
        allowed_models=("local-llama3", "local-llama3-simulated"),
        req_capacity=20,
        req_refill_per_sec=Decimal("1"),
        token_capacity=10000,
        token_refill_per_sec=Decimal("100"),
        daily_token_budget=100000,
        daily_budget_pence=Decimal("0.3500"),
    ),
}


class ProvisionTenantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: DemoRole
    run_id: str = Field(pattern=RUN_ID_PATTERN.pattern)


def verify_provision_token(candidate: str | None) -> None:
    configured_secret = settings.demo_provision_token
    configured = configured_secret.get_secret_value().strip() if configured_secret is not None else ""
    if not configured:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")

    supplied = (candidate or "").strip()
    if not supplied or not hmac.compare_digest(
        supplied.encode("utf-8"),
        configured.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid demo provision token",
        )


def parse_provision_request(payload: object) -> ProvisionTenantRequest:
    try:
        return ProvisionTenantRequest.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(include_url=False),
        ) from None


async def provision_demo_tenant(req: ProvisionTenantRequest) -> dict[str, object]:
    profile = DEMO_TENANT_PROFILES[req.role]
    name = f"demo-{req.run_id}-{req.role.lower()}-{secrets.token_hex(4)}"
    api_key = "plato_" + secrets.token_urlsafe(32)
    key_hash = hash_api_key(api_key)

    async with db.conn() as c:
        row = await c.fetchrow(
            """
            INSERT INTO tenants (
                name, api_key_hash, daily_token_budget, allowed_models,
                daily_budget_pence, req_capacity, req_refill_per_sec,
                token_capacity, token_refill_per_sec
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            RETURNING id
            """,
            name,
            key_hash,
            profile.daily_token_budget,
            list(profile.allowed_models),
            profile.daily_budget_pence,
            profile.req_capacity,
            profile.req_refill_per_sec,
            profile.token_capacity,
            profile.token_refill_per_sec,
        )

    tenant_id = str(row["id"])
    log.info(
        "plato.demo_tenant_provisioned",
        tenant_id=tenant_id,
        tenant_name=name,
        role=req.role,
        run_id=req.run_id,
    )
    return {
        "tenant_id": tenant_id,
        "name": name,
        "role": req.role,
        "run_id": req.run_id,
        "api_key": api_key,
        "allowed_models": list(profile.allowed_models),
        "daily_budget_pence": f"{profile.daily_budget_pence:.4f}",
        "req_capacity": profile.req_capacity,
        "token_capacity": profile.token_capacity,
    }
