from contextlib import asynccontextmanager
from fastapi import FastAPI, Depends, Request
from fastapi.responses import JSONResponse
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from . import db, demo_provision, llm, rag
from .auth import Tenant, require_tenant
from .rate_limit import LimitResult, limiter
from .observability import setup_observability, log
from decimal import Decimal
from .budget import check_budget, get_daily_usage_summary
from .pricing import estimate_cost_pence




@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_observability()
    await db.init_pool()
    await limiter.init()
    llm.init_client()
    rag.init_client()
    log.info("plato.startup")
    yield
    await rag.close_client()
    await llm.close_client()
    await limiter.close()
    await db.close_pool()


app = FastAPI(title="plato-gateway", version="0.3.0", lifespan=lifespan)
FastAPIInstrumentor.instrument_app(app)


def _estimate_input_and_output_tokens(body: dict) -> tuple[int, int]:
    """Cheap pre-flight estimate: sum message content length / 4 (chars-per-token rule of thumb)
    plus requested max_tokens. Conservative — we'd rather slightly over-estimate."""
    msg_chars = sum(
        len(m.get("content", ""))
        for m in body.get("messages", [])
        if isinstance(m, dict) and isinstance(m.get("content"), str)
    )
    input_estimate = max(1, msg_chars // 4)
    raw_max = body.get("max_tokens")
    max_out = 512 if raw_max is None else max(0, int(raw_max))
    return input_estimate, max_out


def _request_limit_rejection(result: LimitResult) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        headers={"Retry-After": str(int(result.retry_after_seconds) + 1)},
        content={
            "error": {
                "type": "rate_limit_exceeded",
                "bucket": result.bucket,
                "tokens_remaining": result.tokens_remaining,
                "retry_after_seconds": round(result.retry_after_seconds, 2),
            }
        },
    )


async def _enforce_policies(tenant: Tenant, body: dict) -> JSONResponse | None:
    """Shared pre-flight policy checks executed before contacting the upstream."""
    model = body.get("model")
    llm.check_model_allowed(tenant, model)

    est_input_tokens, max_out_tokens = _estimate_input_and_output_tokens(body)
    est_tokens = est_input_tokens + max_out_tokens

    result = await limiter.check(tenant, est_tokens)
    if not result.allowed:
        return _request_limit_rejection(result)

    tc = await llm.check_token_allowance(tenant)
    if not tc.allowed:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(tc.retry_after_seconds)},
            content={
                "error": {
                    "type": "token_allowance_exceeded",
                    "reason": "rolling_token_budget_exhausted",
                    "tokens_used": tc.tokens_used,
                    "daily_token_budget": tc.daily_token_budget,
                    "retry_after_seconds": tc.retry_after_seconds,
                }
            },
        )

    est_cost = estimate_cost_pence(model or "", est_input_tokens, max_out_tokens)
    bc = await check_budget(tenant, est_cost)
    if not bc.allowed:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(bc.retry_after_seconds)},
            content={
                "error": {
                    "type": "daily_budget_exceeded",
                    "reason": "budget_exhausted",
                    "spent_today_pence": float(bc.spent_today_pence),
                    "budget_pence": float(bc.budget_pence),
                    "estimated_cost_pence": float(bc.estimated_cost_pence),
                    "retry_after_seconds": bc.retry_after_seconds,
                }
            },
        )

    return None


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/v1/usage/summary")
async def usage_summary(tenant: Tenant = Depends(require_tenant)):
    return await get_daily_usage_summary(tenant)


@app.post("/internal/demo/tenants")
async def create_demo_tenant(request: Request):
    demo_provision.verify_provision_token(request.headers.get("x-demo-provision-token"))
    try:
        raw_body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=422,
            content={"detail": "Request body must be valid JSON"},
        )
    req = demo_provision.parse_provision_request(raw_body)
    created = await demo_provision.provision_demo_tenant(req)
    return JSONResponse(status_code=201, content=created)


@app.post("/v1/chat/completions")
async def chat_completions(body: dict, tenant: Tenant = Depends(require_tenant)):
    rejection = await _enforce_policies(tenant, body)
    if rejection is not None:
        return rejection

    if body.get("stream"):
        return await llm.stream_chat_completion(tenant, body)
    data, headers = await llm.chat_completion(tenant, body)
    return JSONResponse(content=data, headers=headers)


@app.post("/v1/rag/indices/{name}/documents")
async def rag_upload_document(
    name: str,
    request: Request,
    tenant: Tenant = Depends(require_tenant),
):
    limit_result = await limiter.check_request_only(tenant)
    if not limit_result.allowed:
        return _request_limit_rejection(limit_result)
    rag.validate_index_name(name)
    upload = await rag.parse_upload_request(request)
    result = await rag.upload_document(tenant, name, upload)
    return JSONResponse(
        status_code=result.status_code,
        content={
            "index": result.index,
            "document_id": result.document_id,
            "filename": result.filename,
            "revision": result.revision,
            "chunk_count": result.chunk_count,
            "outcome": result.outcome,
        },
    )


@app.post("/v1/rag/indices/{name}/query")
async def rag_query(
    name: str,
    request: Request,
    tenant: Tenant = Depends(require_tenant),
):
    limit_result = await limiter.check_request_only(tenant)
    if not limit_result.allowed:
        return _request_limit_rejection(limit_result)
    rag.validate_index_name(name)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=422,
            content={"detail": {"code": "invalid_query", "message": "Request body must be valid JSON"}},
        )
    q, top_k = rag.validate_query_body(body)
    results = await rag.query_index(tenant, name, q, top_k)
    return JSONResponse(
        status_code=200,
        content={
            "index": name,
            "results": [
                {
                    "document_id": r.document_id,
                    "filename": r.filename,
                    "revision": r.revision,
                    "position": r.position,
                    "text": r.text,
                }
                for r in results
            ],
        },
    )