from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .gateway_client import GatewayClient, GatewayResponse, GatewayUpstreamError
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
        if request.url.path.startswith("/api/") or request.url.path == "/":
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
        if gw_resp.retry_after:
            headers["Retry-After"] = gw_resp.retry_after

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
                    "retry_after": sessions.redact(gw_resp.retry_after),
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
                "retry_after": sessions.redact(gw_resp.retry_after),
                "model": preset.model,
                "simulated_price": preset.simulated_price,
                "content": sessions.redact(content),
                "error": None,
                "raw_detail": None,
            },
        )

    return app


app = create_app()
