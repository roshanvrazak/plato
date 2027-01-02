from __future__ import annotations

import asyncio
import codecs
from decimal import Decimal, InvalidOperation
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .gateway_client import GatewayClient, GatewayResponse, GatewayUpstreamError
from .samples import DEMO_INDEX_NAME, SampleKind, get_sample
from .session import (
    InvalidPassphraseError,
    SessionBusyError,
    SessionLockedError,
    SessionManager,
    StaleRunError,
    TENANT_CHAT_PRESETS,
    TenantCreds,
    TenantRole,
    UnauthenticatedError,
)
from .settings import Settings, normalize_origin

STATIC_DIR = Path(__file__).resolve().parent / "static"
logger = logging.getLogger(__name__)

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    passphrase: str = ""


class TenantSwitchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tenant: TenantRole


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tenant: TenantRole
    run_id: str
    prompt: str = Field(min_length=1, max_length=8000)
    max_tokens: int | None = Field(default=None, ge=1, le=2048)


class RagUploadRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tenant: TenantRole
    run_id: str
    sample_kind: SampleKind


class RagQueryRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tenant: TenantRole
    run_id: str
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)


class PolicyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tenant: TenantRole
    run_id: str
    prompt: str | None = Field(default=None, max_length=2000)


@dataclass(frozen=True)
class _PolicyPresetSpec:
    model: str
    max_tokens: int
    default_prompt: str
    simulated_price: bool


POLICY_PRESETS: dict[str, _PolicyPresetSpec] = {
    "deny-model": _PolicyPresetSpec(
        model="anthropic/claude-3-5-sonnet-20241022",
        max_tokens=32,
        default_prompt="Policy check: unpermitted model.",
        simulated_price=False,
    ),
    "token-limit": _PolicyPresetSpec(
        model="local-llama3",
        max_tokens=512,
        default_prompt="Policy check: exceed chat token bucket.",
        simulated_price=False,
    ),
    "spend-budget": _PolicyPresetSpec(
        model="local-llama3-simulated",
        max_tokens=256,
        default_prompt="Policy check: exceed London-day spend budget.",
        simulated_price=True,
    ),
}

_SAFE_POLICY_SCALAR_KEYS = (
    "type",
    "bucket",
    "tokens_remaining",
    "reason",
    "spent_today_pence",
    "budget_pence",
    "estimated_cost_pence",
    "tokens_used",
    "daily_token_budget",
    "retry_after_seconds",
)


def _classify_policy_outcome(
    resp: GatewayResponse,
    redact: Callable[[str | None], str | None],
) -> tuple[str, dict[str, Any]]:
    if resp.status_code < 400:
        return "allowed", {}

    data = resp.json_body
    if resp.status_code == 403:
        detail_msg: str | None = None
        if isinstance(data, dict):
            raw_detail = data.get("detail")
            if isinstance(raw_detail, str) and raw_detail:
                detail_msg = raw_detail
            elif isinstance(data.get("error"), dict):
                raw_msg = data["error"].get("message")
                if isinstance(raw_msg, str) and raw_msg:
                    detail_msg = raw_msg
        fields: dict[str, Any] = {}
        if detail_msg:
            fields["detail"] = redact(detail_msg)
        policy_type = "model_denied" if (detail_msg and "model" in detail_msg.lower()) else "forbidden"
        return policy_type, fields

    if resp.status_code == 429 and isinstance(data, dict) and isinstance(data.get("error"), dict):
        err = data["error"]
        fields = {}
        for key in _SAFE_POLICY_SCALAR_KEYS:
            if key not in err:
                continue
            val = err[key]
            if isinstance(val, str):
                fields[key] = redact(val)
            elif isinstance(val, (int, float, bool)):
                fields[key] = val
        err_type = err.get("type")
        bucket = err.get("bucket")
        if err_type == "rate_limit_exceeded":
            if bucket == "tokens":
                return "token_rate_limit", fields
            if bucket == "requests":
                return "request_rate_limit", fields
            return "rate_limit_exceeded", fields
        if err_type == "daily_budget_exceeded":
            return "spend_budget_exceeded", fields
        if err_type == "token_allowance_exceeded":
            return "token_allowance_exceeded", fields
        if isinstance(err_type, str) and err_type:
            return redact(err_type) or "rate_limited", fields
        return "rate_limited", fields

    return "rejected", {}


def _extract_assistant_content(data: dict[str, Any] | None) -> str | None:
    if not data:
        return None
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]
    if isinstance(first.get("text"), str):
        return first["text"]
    return None


def _parse_non_negative_decimal_str(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if not isinstance(value, (str, int, float)):
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        dec = Decimal(raw)
    except InvalidOperation:
        return None
    if not dec.is_finite() or dec < 0:
        return None
    return f"{dec.quantize(Decimal('0.0001')):.4f}"


def _parse_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _extract_error_code(resp: GatewayResponse) -> str | None:
    data = resp.json_body
    if not isinstance(data, dict):
        return None
    detail = data.get("detail")
    if isinstance(detail, dict) and isinstance(detail.get("code"), str) and detail["code"]:
        return detail["code"]
    err = data.get("error")
    if isinstance(err, dict) and isinstance(err.get("type"), str) and err["type"]:
        return err["type"]
    return None


def _extract_error_summary(resp: GatewayResponse) -> tuple[str, str]:
    data = resp.json_body
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            err_type = err.get("type")
            msg = err.get("message")
            if isinstance(msg, str) and msg:
                return msg, resp.text_body
            if isinstance(err_type, str) and err_type:
                return err_type, resp.text_body
        elif isinstance(err, str) and err:
            return err, resp.text_body
        detail = data.get("detail")
        if isinstance(detail, str) and detail:
            return detail, resp.text_body
        if isinstance(detail, dict):
            msg = detail.get("message") or detail.get("code")
            if isinstance(msg, str) and msg:
                return msg, resp.text_body
    fallback = f"Gateway returned HTTP {resp.status_code}"
    return fallback, resp.text_body


def _request_origin(request: Request) -> str | None:
    host = request.headers.get("host")
    if not host:
        return None
    scheme = request.url.scheme or "http"
    return normalize_origin(f"{scheme}://{host}")


def _verify_same_origin(request: Request, settings: Settings) -> None:
    origin_header = request.headers.get("origin")
    if not origin_header:
        return
    try:
        origin = normalize_origin(origin_header)
    except ValueError:
        raise HTTPException(status_code=403, detail="Cross-origin request rejected") from None
    expected = settings.public_origin or _request_origin(request)
    if not origin or not expected or origin != expected:
        raise HTTPException(status_code=403, detail="Cross-origin request rejected")


def _session_cookie_kwargs(settings: Settings) -> dict[str, Any]:
    return {
        "key": settings.cookie_name,
        "httponly": True,
        "samesite": "lax",
        "secure": settings.cookie_secure,
        "path": "/",
    }


def _init_runtime(app: FastAPI, settings: Settings, clock: Callable[[], float]) -> None:
    provision = (
        settings.demo_provision_token.get_secret_value()
        if settings.demo_provision_token is not None
        else None
    )
    app.state.settings = settings
    app.state.sessions = SessionManager(
        passphrase=settings.demo_passphrase.get_secret_value(),
        tenant_a_key=settings.demo_tenant_a_key.get_secret_value(),
        tenant_b_key=settings.demo_tenant_b_key.get_secret_value(),
        idle_timeout_seconds=settings.session_idle_timeout_seconds,
        provision_token=provision,
        clock=clock,
    )
    app.state.gateway = GatewayClient(settings.gateway_url)


def create_app(
    settings: Settings | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "settings", None) is None:
            runtime_settings = Settings()  # type: ignore[call-arg]
            _init_runtime(app, runtime_settings, clock)
        elif getattr(app.state, "gateway", None) is None:
            app.state.gateway = GatewayClient(app.state.settings.gateway_url)
        try:
            yield
        finally:
            gateway: GatewayClient | None = getattr(app.state, "gateway", None)
            if gateway is not None:
                await gateway.aclose()
                app.state.gateway = None

    app = FastAPI(title="plato-evidence-ui", version="0.1.0", lifespan=lifespan)

    if settings is not None:
        _init_runtime(app, settings, clock)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP_HEADER
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if (request.url.path.startswith("/api/") or request.url.path == "/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        return response

    def get_runtime(request: Request) -> tuple[Settings, SessionManager, GatewayClient]:
        return (
            request.app.state.settings,
            request.app.state.sessions,
            request.app.state.gateway,
        )

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/api/session")
    async def get_session(request: Request):
        runtime_settings, sessions, _ = get_runtime(request)
        token = request.cookies.get(runtime_settings.cookie_name)
        return sessions.public_state(token, telemetry_links=runtime_settings.telemetry_links())

    @app.post("/api/login")
    async def login(body: LoginRequest, request: Request):
        runtime_settings, sessions, _ = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        existing_token = request.cookies.get(runtime_settings.cookie_name)
        try:
            _, raw_token = sessions.login(body.passphrase, existing_token=existing_token)
        except InvalidPassphraseError:
            return JSONResponse(status_code=401, content={"detail": "Invalid presenter passphrase"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is already active. Wait for sign-out or session timeout."},
            )

        payload = sessions.public_state(raw_token, telemetry_links=runtime_settings.telemetry_links())
        response = JSONResponse(status_code=200, content=payload)
        response.set_cookie(value=raw_token, **_session_cookie_kwargs(runtime_settings))
        return response

    @app.post("/api/logout")
    async def logout(request: Request):
        runtime_settings, sessions, _ = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            sessions.logout(token)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})

        response = JSONResponse(
            status_code=200,
            content=sessions.public_state(None, telemetry_links={}),
        )
        response.delete_cookie(
            key=runtime_settings.cookie_name,
            path="/",
            httponly=True,
            samesite="lax",
            secure=runtime_settings.cookie_secure,
        )
        return response

    @app.post("/api/tenant")
    async def switch_tenant(body: TenantSwitchRequest, request: Request):
        runtime_settings, sessions, _ = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            sessions.set_tenant(token, body.tenant)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is currently active."},
            )
        except SessionBusyError as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
        return sessions.public_state(token, telemetry_links=runtime_settings.telemetry_links())

    @app.post("/api/runs/fresh")
    async def fresh_run(request: Request):
        runtime_settings, sessions, gateway = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            session, candidate_run_id, candidate_run_number = sessions.begin_reset(token)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is currently active."},
            )
        except SessionBusyError as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})

        committed = False
        try:
            provision_token = (
                runtime_settings.demo_provision_token.get_secret_value().strip()
                if runtime_settings.demo_provision_token is not None
                else ""
            )
            if not provision_token:
                return JSONResponse(
                    status_code=503,
                    content={"detail": "Fresh demo run provisioning is not configured on this server."},
                )

            try:
                prov_a = await gateway.provision_demo_tenant(
                    provision_token=provision_token,
                    role="A",
                    run_id=candidate_run_id,
                )
                sessions.register_ephemeral_secret(prov_a.api_key)
                prov_b = await gateway.provision_demo_tenant(
                    provision_token=provision_token,
                    role="B",
                    run_id=candidate_run_id,
                )
                sessions.register_ephemeral_secret(prov_b.api_key)
            except GatewayUpstreamError as exc:
                safe_detail = sessions.redact(str(exc)) or "Provisioning failed."
                return JSONResponse(
                    status_code=502,
                    content={
                        "detail": (
                            f"Could not start a fresh run ({safe_detail}) "
                            "The previous run is still active; you can retry."
                        )
                    },
                )
            except Exception:
                return JSONResponse(
                    status_code=502,
                    content={
                        "detail": (
                            "Could not start a fresh run due to an unexpected provisioning error. "
                            "The previous run is still active; you can retry."
                        )
                    },
                )

            try:
                sessions.commit_reset(
                    session,
                    run_id=candidate_run_id,
                    run_number=candidate_run_number,
                    tenant_a=TenantCreds(
                        role="A",
                        api_key=prov_a.api_key,
                        tenant_id=prov_a.tenant_id,
                        name=prov_a.name,
                    ),
                    tenant_b=TenantCreds(
                        role="B",
                        api_key=prov_b.api_key,
                        tenant_id=prov_b.tenant_id,
                        name=prov_b.name,
                    ),
                )
                committed = True
            except UnauthenticatedError:
                return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})

            return sessions.public_state(token, telemetry_links=runtime_settings.telemetry_links())
        finally:
            if not committed:
                sessions.abort_reset(session)

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request):
        runtime_settings, sessions, gateway = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            session = sessions.require_session(token)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is currently active."},
            )

        prompt = body.prompt.strip()
        if not prompt:
            return JSONResponse(status_code=422, content={"detail": "Prompt must not be empty"})

        if body.tenant != session.active_tenant:
            return JSONResponse(
                status_code=409,
                content={"detail": f"Active tenant is {session.active_tenant}, not {body.tenant}."},
            )

        try:
            op = sessions.start_operation(
                session,
                kind="chat",
                tenant=body.tenant,
                run_id=body.run_id,
            )
        except StaleRunError as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
        except SessionBusyError as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})

        preset = TENANT_CHAT_PRESETS[body.tenant]
        creds = session.tenants[body.tenant]
        max_tokens = body.max_tokens if body.max_tokens is not None else preset.default_max_tokens
        upstream_body = {
            "model": preset.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": False,
        }

        try:
            gw_resp = await gateway.chat_completion(api_key=creds.api_key, body=upstream_body)
        except GatewayUpstreamError as exc:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "status_code": 502,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "request_id": None,
                    "trace_id": None,
                    "retry_after": None,
                    "model": preset.model,
                    "simulated_price": preset.simulated_price,
                    "content": None,
                    "error": "Gateway unavailable",
                    "raw_detail": sessions.redact(str(exc)),
                },
            )
        finally:
            sessions.finish_operation(session, op.op_id)

        headers: dict[str, str] = {}
        safe_retry_after = sessions.redact(gw_resp.retry_after)
        if safe_retry_after:
            headers["Retry-After"] = safe_retry_after

        if gw_resp.status_code >= 400:
            err_summary, raw_detail = _extract_error_summary(gw_resp)
            return JSONResponse(
                status_code=gw_resp.status_code,
                headers=headers,
                content={
                    "ok": False,
                    "status_code": gw_resp.status_code,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "request_id": sessions.redact(gw_resp.request_id),
                    "trace_id": sessions.redact(gw_resp.trace_id),
                    "retry_after": safe_retry_after,
                    "model": preset.model,
                    "simulated_price": preset.simulated_price,
                    "content": None,
                    "error": sessions.redact(err_summary),
                    "raw_detail": sessions.redact(raw_detail),
                },
            )

        content = _extract_assistant_content(gw_resp.json_body)
        return JSONResponse(
            status_code=gw_resp.status_code,
            headers=headers,
            content={
                "ok": True,
                "status_code": gw_resp.status_code,
                "tenant": body.tenant,
                "run_id": op.run_id,
                "request_id": sessions.redact(gw_resp.request_id),
                "trace_id": sessions.redact(gw_resp.trace_id),
                "retry_after": safe_retry_after,
                "model": preset.model,
                "simulated_price": preset.simulated_price,
                "content": sessions.redact(content),
                "error": None,
                "raw_detail": None,
            },
        )

    @app.post("/api/chat/stream")
    async def chat_stream(body: ChatRequest, request: Request):
        runtime_settings, sessions, gateway = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            session = sessions.require_session(token)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is currently active."},
            )

        prompt = body.prompt.strip()
        if not prompt:
            return JSONResponse(status_code=422, content={"detail": "Prompt must not be empty"})

        if body.tenant != session.active_tenant:
            return JSONResponse(
                status_code=409,
                content={"detail": f"Active tenant is {session.active_tenant}, not {body.tenant}."},
            )

        cancel_event = asyncio.Event()
        try:
            op = sessions.start_operation(
                session,
                kind="chat_stream",
                tenant=body.tenant,
                run_id=body.run_id,
                cancel_event=cancel_event,
            )
        except StaleRunError as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
        except SessionBusyError as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})

        preset = TENANT_CHAT_PRESETS[body.tenant]
        creds = session.tenants[body.tenant]
        max_tokens = body.max_tokens if body.max_tokens is not None else preset.default_max_tokens
        upstream_body = {
            "model": preset.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        gw_response: httpx.Response | None = None
        req_id: str | None = None
        trace_id: str | None = None
        retry_after: str | None = None

        open_task = asyncio.create_task(
            gateway.open_chat_stream(api_key=creds.api_key, body=upstream_body)
        )
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, pending = await asyncio.wait(
                {open_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

            if cancel_task in done or cancel_event.is_set():
                if open_task in done and not open_task.cancelled():
                    try:
                        gw_response, _, _, _ = open_task.result()
                    except BaseException:
                        gw_response = None
                return JSONResponse(
                    status_code=409,
                    content={"detail": "Stream cancelled due to tenant switch or sign-out."},
                )

            gw_response, req_id, trace_id, retry_after = open_task.result()
        except GatewayUpstreamError as exc:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "status_code": 502,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "request_id": None,
                    "trace_id": None,
                    "retry_after": None,
                    "model": preset.model,
                    "simulated_price": preset.simulated_price,
                    "content": None,
                    "error": "Gateway unavailable",
                    "raw_detail": sessions.redact(str(exc)),
                },
            )
        finally:
            if open_task.done() and not open_task.cancelled():
                try:
                    gw_response = gw_response or open_task.result()[0]
                except BaseException:
                    pass
            # If we exited via cancel or exception (gw_response not proceeding below), clean up.
            if gw_response is None or cancel_event.is_set():
                with anyio.CancelScope(shield=True):
                    if gw_response is not None:
                        try:
                            await gw_response.aclose()
                        except Exception:
                            pass
                    sessions.finish_operation(session, op.op_id)

        if cancel_event.is_set():
            try:
                with anyio.CancelScope(shield=True):
                    await gw_response.aclose()
            finally:
                sessions.finish_operation(session, op.op_id)
            return JSONResponse(
                status_code=409,
                content={"detail": "Stream cancelled due to tenant switch or sign-out."},
            )

        if gw_response.status_code >= 400:
            try:
                err_bytes = await gw_response.aread()
            finally:
                with anyio.CancelScope(shield=True):
                    try:
                        await gw_response.aclose()
                    finally:
                        sessions.finish_operation(session, op.op_id)

            raw_text = err_bytes.decode("utf-8", errors="replace")
            json_body: dict[str, Any] | None = None
            if raw_text:
                try:
                    parsed = json.loads(raw_text)
                    if isinstance(parsed, dict):
                        json_body = parsed
                except ValueError:
                    json_body = None

            gw_err = GatewayResponse(
                status_code=gw_response.status_code,
                json_body=json_body,
                text_body=raw_text,
                request_id=req_id,
                trace_id=trace_id,
                retry_after=retry_after,
            )
            err_summary, raw_detail = _extract_error_summary(gw_err)

            err_headers: dict[str, str] = {
                "X-Plato-Tenant": body.tenant,
                "X-Plato-Run-Id": op.run_id,
            }
            if retry_after:
                err_headers["Retry-After"] = sessions.redact(retry_after) or ""
            if req_id:
                err_headers["X-Request-Id"] = sessions.redact(req_id) or ""
            if trace_id:
                err_headers["X-Trace-Id"] = sessions.redact(trace_id) or ""

            return JSONResponse(
                status_code=gw_response.status_code,
                headers=err_headers,
                content={
                    "ok": False,
                    "status_code": gw_response.status_code,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "request_id": sessions.redact(req_id),
                    "trace_id": sessions.redact(trace_id),
                    "retry_after": sessions.redact(retry_after),
                    "model": preset.model,
                    "simulated_price": preset.simulated_price,
                    "content": None,
                    "error": sessions.redact(err_summary),
                    "raw_detail": sessions.redact(raw_detail),
                },
            )

        resp_headers: dict[str, str] = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Plato-Tenant": body.tenant,
            "X-Plato-Run-Id": op.run_id,
        }
        if req_id:
            resp_headers["X-Request-Id"] = sessions.redact(req_id) or ""
        if trace_id:
            resp_headers["X-Trace-Id"] = sessions.redact(trace_id) or ""

        async def event_generator():
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            line_buffer = ""
            chunk_iter = gw_response.aiter_bytes().__aiter__()
            cancel_waiter = asyncio.create_task(cancel_event.wait())
            stream_failed = False

            async def _wait_for_disconnect() -> None:
                while not cancel_event.is_set():
                    try:
                        if await request.is_disconnected():
                            return
                    except Exception:
                        return
                    await asyncio.sleep(0.1)

            disconnect_waiter = asyncio.create_task(_wait_for_disconnect())
            next_task: asyncio.Task[bytes] | None = None
            try:
                while not cancel_event.is_set() and not disconnect_waiter.done():
                    if await request.is_disconnected():
                        break
                    next_task = asyncio.create_task(chunk_iter.__anext__())
                    done, pending = await asyncio.wait(
                        {next_task, cancel_waiter, disconnect_waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if cancel_waiter in done or cancel_event.is_set() or disconnect_waiter in done:
                        if next_task in pending:
                            next_task.cancel()
                        await asyncio.gather(next_task, return_exceptions=True)
                        next_task = None
                        break

                    try:
                        raw_chunk = next_task.result()
                    except StopAsyncIteration:
                        break
                    except httpx.HTTPError as exc:
                        stream_failed = True
                        logger.warning(
                            "Upstream chat stream error: %s",
                            sessions.redact(str(exc)),
                        )
                        break
                    finally:
                        next_task = None

                    if not raw_chunk:
                        continue

                    decoded = decoder.decode(raw_chunk)
                    line_buffer += decoded
                    lines = line_buffer.split("\n")
                    line_buffer = lines.pop()
                    if lines:
                        out = "\n".join(sessions.redact(line) or "" for line in lines) + "\n"
                        yield out.encode("utf-8")

                if (
                    not stream_failed
                    and not cancel_event.is_set()
                    and not disconnect_waiter.done()
                    and not await request.is_disconnected()
                ):
                    tail = decoder.decode(b"", final=True)
                    remainder = line_buffer + tail
                    if remainder:
                        yield (sessions.redact(remainder) or "").encode("utf-8")
            except (GeneratorExit, asyncio.CancelledError):
                raise
            except httpx.HTTPError as exc:
                logger.warning(
                    "Upstream chat stream error: %s",
                    sessions.redact(str(exc)),
                )
            finally:
                with anyio.CancelScope(shield=True):
                    if next_task is not None and not next_task.done():
                        next_task.cancel()
                        await asyncio.gather(next_task, return_exceptions=True)
                    for waiter in (cancel_waiter, disconnect_waiter):
                        if not waiter.done():
                            waiter.cancel()
                            await asyncio.gather(waiter, return_exceptions=True)
                    try:
                        await gw_response.aclose()
                    except Exception:
                        pass
                    sessions.finish_operation(session, op.op_id)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers=resp_headers,
        )

    @app.get("/api/evidence/spend")
    async def evidence_spend(tenant: TenantRole, run_id: str, request: Request):
        runtime_settings, sessions, gateway = get_runtime(request)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            session = sessions.require_session(token)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is currently active."},
            )

        if tenant != session.active_tenant or run_id != session.run_id:
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "status": "unavailable",
                    "tenant": tenant,
                    "run_id": run_id,
                    "status_code": 409,
                    "error": "Active tenant or demo run changed.",
                },
            )

        creds = session.tenants[tenant]
        try:
            gw_resp = await gateway.get_usage_summary(api_key=creds.api_key)
        except GatewayUpstreamError:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "status": "unavailable",
                    "tenant": tenant,
                    "run_id": run_id,
                    "status_code": 502,
                    "error": "Gateway unavailable",
                },
            )

        if tenant != session.active_tenant or run_id != session.run_id:
            return JSONResponse(
                status_code=409,
                content={
                    "ok": False,
                    "status": "unavailable",
                    "tenant": tenant,
                    "run_id": run_id,
                    "status_code": 409,
                    "error": "Active tenant or demo run changed during usage read.",
                },
            )

        if gw_resp.status_code >= 400:
            err_summary, _ = _extract_error_summary(gw_resp)
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "status": "unavailable",
                    "tenant": tenant,
                    "run_id": run_id,
                    "status_code": gw_resp.status_code,
                    "error": sessions.redact(err_summary),
                },
            )

        data = gw_resp.json_body
        if not isinstance(data, dict):
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "status": "unavailable",
                    "tenant": tenant,
                    "run_id": run_id,
                    "status_code": gw_resp.status_code,
                    "error": "Gateway returned an invalid usage summary.",
                },
            )

        spent_str = _parse_non_negative_decimal_str(data.get("spent_today_pence"))
        if spent_str is None:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "status": "unavailable",
                    "tenant": tenant,
                    "run_id": run_id,
                    "status_code": gw_resp.status_code,
                    "error": "Gateway returned an incomplete usage summary.",
                },
            )

        budget_str = _parse_non_negative_decimal_str(data.get("daily_budget_pence"))
        req_count = _parse_non_negative_int(data.get("request_count"))
        sim_count = _parse_non_negative_int(data.get("simulated_request_count"))
        in_tokens = _parse_non_negative_int(data.get("input_tokens"))
        out_tokens = _parse_non_negative_int(data.get("output_tokens"))
        raw_latest_req = data.get("latest_request_id")
        latest_req_id = (
            sessions.redact(raw_latest_req.strip())
            if isinstance(raw_latest_req, str) and raw_latest_req.strip()
            else None
        )
        raw_day_start = data.get("day_start_utc")
        day_start_utc = (
            sessions.redact(raw_day_start.strip())
            if isinstance(raw_day_start, str) and raw_day_start.strip()
            else None
        )
        raw_window = data.get("window")
        window = (
            sessions.redact(raw_window.strip())
            if isinstance(raw_window, str) and raw_window.strip()
            else "europe_london_day"
        )
        raw_currency = data.get("currency")
        currency = (
            sessions.redact(raw_currency.strip())
            if isinstance(raw_currency, str) and raw_currency.strip()
            else "GBP_pence"
        )
        raw_note = data.get("pricing_note")
        pricing_note = (
            sessions.redact(raw_note.strip())
            if isinstance(raw_note, str) and raw_note.strip()
            else "Simulated local spend only; zero provider billing."
        )

        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "status": "available",
                "tenant": tenant,
                "run_id": run_id,
                "window": window,
                "day_start_utc": day_start_utc,
                "currency": currency,
                "spent_today_pence": spent_str,
                "daily_budget_pence": budget_str,
                "request_count": req_count,
                "simulated_request_count": sim_count,
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
                "latest_request_id": latest_req_id,
                "has_simulated_usage": bool(data.get("has_simulated_usage", (sim_count or 0) > 0)),
                "pricing_note": pricing_note,
            },
        )

    @app.post("/api/rag/upload")
    async def rag_upload(body: RagUploadRequest, request: Request):
        runtime_settings, sessions, gateway = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            session = sessions.require_session(token)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is currently active."},
            )

        if body.tenant != session.active_tenant:
            return JSONResponse(
                status_code=409,
                content={"detail": "Active tenant changed. Switch back before uploading."},
            )

        try:
            op = sessions.start_operation(
                session,
                kind="rag_upload",
                tenant=body.tenant,
                run_id=body.run_id,
            )
        except (StaleRunError, SessionBusyError) as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})

        sample = get_sample(body.tenant, body.sample_kind)
        creds = session.tenants[body.tenant]
        try:
            gw_resp = await gateway.rag_upload_document(
                api_key=creds.api_key,
                index_name=sample.index_name,
                filename=sample.filename,
                content_bytes=sample.content_bytes,
                media_type=sample.media_type,
            )
        except GatewayUpstreamError:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "status_code": 502,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "index": sample.index_name,
                    "document_id": None,
                    "filename": sample.filename,
                    "revision": None,
                    "chunk_count": None,
                    "outcome": None,
                    "request_id": None,
                    "trace_id": None,
                    "retry_after": None,
                    "error": "Gateway unavailable",
                    "error_code": None,
                },
            )
        finally:
            sessions.finish_operation(session, op.op_id)

        headers: dict[str, str] = {}
        safe_retry_after = sessions.redact(gw_resp.retry_after)
        if safe_retry_after:
            headers["Retry-After"] = safe_retry_after

        if gw_resp.status_code >= 400:
            err_summary, _ = _extract_error_summary(gw_resp)
            err_code = _extract_error_code(gw_resp)
            return JSONResponse(
                status_code=gw_resp.status_code,
                headers=headers,
                content={
                    "ok": False,
                    "status_code": gw_resp.status_code,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "index": sample.index_name,
                    "document_id": None,
                    "filename": sample.filename,
                    "revision": None,
                    "chunk_count": None,
                    "outcome": None,
                    "request_id": sessions.redact(gw_resp.request_id),
                    "trace_id": sessions.redact(gw_resp.trace_id),
                    "retry_after": safe_retry_after,
                    "error": sessions.redact(err_summary),
                    "error_code": sessions.redact(err_code),
                },
            )

        data = gw_resp.json_body or {}
        doc_id = data.get("document_id")
        filename = data.get("filename") if isinstance(data.get("filename"), str) else sample.filename
        outcome = data.get("outcome")
        return JSONResponse(
            status_code=gw_resp.status_code,
            headers=headers,
            content={
                "ok": True,
                "status_code": gw_resp.status_code,
                "tenant": body.tenant,
                "run_id": op.run_id,
                "index": sessions.redact(str(data.get("index") or sample.index_name)),
                "document_id": sessions.redact(str(doc_id)) if doc_id is not None else None,
                "filename": sessions.redact(filename),
                "revision": data.get("revision") if isinstance(data.get("revision"), int) else None,
                "chunk_count": data.get("chunk_count") if isinstance(data.get("chunk_count"), int) else None,
                "outcome": sessions.redact(str(outcome)) if outcome is not None else None,
                "request_id": sessions.redact(gw_resp.request_id),
                "trace_id": sessions.redact(gw_resp.trace_id),
                "retry_after": safe_retry_after,
                "error": None,
                "error_code": None,
            },
        )

    @app.post("/api/rag/query")
    async def rag_query(body: RagQueryRequest, request: Request):
        runtime_settings, sessions, gateway = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            session = sessions.require_session(token)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is currently active."},
            )

        if body.tenant != session.active_tenant:
            return JSONResponse(
                status_code=409,
                content={"detail": "Active tenant changed. Switch back before searching."},
            )

        query = body.query.strip()
        if not query:
            return JSONResponse(status_code=422, content={"detail": "Query must not be empty"})
        if len(query) > 1000:
            return JSONResponse(
                status_code=422,
                content={"detail": "Query must be at most 1000 characters"},
            )

        try:
            op = sessions.start_operation(
                session,
                kind="rag_query",
                tenant=body.tenant,
                run_id=body.run_id,
            )
        except (StaleRunError, SessionBusyError) as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})

        creds = session.tenants[body.tenant]
        try:
            gw_resp = await gateway.rag_query(
                api_key=creds.api_key,
                index_name=DEMO_INDEX_NAME,
                query=query,
                top_k=body.top_k,
            )
        except GatewayUpstreamError:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "status_code": 502,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "index": DEMO_INDEX_NAME,
                    "query": query,
                    "results": [],
                    "request_id": None,
                    "trace_id": None,
                    "retry_after": None,
                    "error": "Gateway unavailable",
                    "error_code": None,
                },
            )
        finally:
            sessions.finish_operation(session, op.op_id)

        headers: dict[str, str] = {}
        safe_retry_after = sessions.redact(gw_resp.retry_after)
        if safe_retry_after:
            headers["Retry-After"] = safe_retry_after

        if gw_resp.status_code >= 400:
            err_summary, _ = _extract_error_summary(gw_resp)
            err_code = _extract_error_code(gw_resp)
            if gw_resp.status_code == 404 and err_code == "index_not_found":
                err_summary = (
                    f"Index '{DEMO_INDEX_NAME}' has not been created for Tenant {body.tenant} yet. "
                    "Upload a sample document first."
                )
            return JSONResponse(
                status_code=gw_resp.status_code,
                headers=headers,
                content={
                    "ok": False,
                    "status_code": gw_resp.status_code,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "index": DEMO_INDEX_NAME,
                    "query": query,
                    "results": [],
                    "request_id": sessions.redact(gw_resp.request_id),
                    "trace_id": sessions.redact(gw_resp.trace_id),
                    "retry_after": safe_retry_after,
                    "error": sessions.redact(err_summary),
                    "error_code": sessions.redact(err_code),
                },
            )

        data = gw_resp.json_body or {}
        raw_results = data.get("results")
        safe_results: list[dict[str, Any]] = []
        if isinstance(raw_results, list):
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                safe_results.append(
                    {
                        "document_id": sessions.redact(str(item.get("document_id", ""))),
                        "filename": sessions.redact(str(item.get("filename", ""))),
                        "revision": item.get("revision") if isinstance(item.get("revision"), int) else None,
                        "position": item.get("position") if isinstance(item.get("position"), int) else None,
                        "text": sessions.redact(str(item.get("text", ""))),
                    }
                )

        return JSONResponse(
            status_code=gw_resp.status_code,
            headers=headers,
            content={
                "ok": True,
                "status_code": gw_resp.status_code,
                "tenant": body.tenant,
                "run_id": op.run_id,
                "index": sessions.redact(str(data.get("index") or DEMO_INDEX_NAME)),
                "query": query,
                "results": safe_results,
                "request_id": sessions.redact(gw_resp.request_id),
                "trace_id": sessions.redact(gw_resp.trace_id),
                "retry_after": safe_retry_after,
                "error": None,
                "error_code": None,
            },
        )

    @app.post("/api/policy/{preset}")
    async def policy_check(preset: str, body: PolicyRequest, request: Request):
        runtime_settings, sessions, gateway = get_runtime(request)
        _verify_same_origin(request, runtime_settings)
        token = request.cookies.get(runtime_settings.cookie_name)
        try:
            session = sessions.require_session(token)
        except UnauthenticatedError:
            return JSONResponse(status_code=401, content={"detail": "Presenter sign-in required"})
        except SessionLockedError:
            return JSONResponse(
                status_code=409,
                content={"detail": "Another presenter session is currently active."},
            )

        spec = POLICY_PRESETS.get(preset)
        if spec is None:
            return JSONResponse(
                status_code=404,
                content={"detail": f"Unknown policy preset '{sessions.redact(preset)}'"},
            )

        if body.tenant != session.active_tenant:
            return JSONResponse(
                status_code=409,
                content={"detail": f"Active tenant is {session.active_tenant}, not {body.tenant}."},
            )

        try:
            op = sessions.start_operation(
                session,
                kind=f"policy:{preset}",
                tenant=body.tenant,
                run_id=body.run_id,
            )
        except (StaleRunError, SessionBusyError) as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})

        prompt = (body.prompt or "").strip() or spec.default_prompt
        creds = session.tenants[body.tenant]
        upstream_body = {
            "model": spec.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": spec.max_tokens,
            "stream": False,
        }

        try:
            gw_resp = await gateway.chat_completion(api_key=creds.api_key, body=upstream_body)
        except GatewayUpstreamError as exc:
            return JSONResponse(
                status_code=502,
                content={
                    "ok": False,
                    "preset": preset,
                    "status_code": 502,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "model": spec.model,
                    "simulated_price": spec.simulated_price,
                    "policy_type": "gateway_unavailable",
                    "policy_fields": {},
                    "retry_after": None,
                    "request_id": None,
                    "trace_id": None,
                    "content": None,
                    "error": "Gateway unavailable",
                    "raw_detail": sessions.redact(str(exc)),
                },
            )
        finally:
            sessions.finish_operation(session, op.op_id)

        headers: dict[str, str] = {}
        safe_retry_after = sessions.redact(gw_resp.retry_after)
        if safe_retry_after:
            headers["Retry-After"] = safe_retry_after

        policy_type, policy_fields = _classify_policy_outcome(gw_resp, sessions.redact)
        if gw_resp.status_code >= 400:
            err_summary, raw_detail = _extract_error_summary(gw_resp)
            return JSONResponse(
                status_code=gw_resp.status_code,
                headers=headers,
                content={
                    "ok": False,
                    "preset": preset,
                    "status_code": gw_resp.status_code,
                    "tenant": body.tenant,
                    "run_id": op.run_id,
                    "model": spec.model,
                    "simulated_price": spec.simulated_price,
                    "policy_type": policy_type,
                    "policy_fields": policy_fields,
                    "retry_after": safe_retry_after,
                    "request_id": sessions.redact(gw_resp.request_id),
                    "trace_id": sessions.redact(gw_resp.trace_id),
                    "content": None,
                    "error": sessions.redact(err_summary),
                    "raw_detail": sessions.redact(raw_detail),
                },
            )

        content = _extract_assistant_content(gw_resp.json_body)
        return JSONResponse(
            status_code=gw_resp.status_code,
            headers=headers,
            content={
                "ok": True,
                "preset": preset,
                "status_code": gw_resp.status_code,
                "tenant": body.tenant,
                "run_id": op.run_id,
                "model": spec.model,
                "simulated_price": spec.simulated_price,
                "policy_type": policy_type,
                "policy_fields": policy_fields,
                "retry_after": safe_retry_after,
                "request_id": sessions.redact(gw_resp.request_id),
                "trace_id": sessions.redact(gw_resp.trace_id),
                "content": sessions.redact(content),
                "error": None,
                "raw_detail": None,
            },
        )

    return app


app = create_app()
