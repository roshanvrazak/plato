import asyncio
import codecs
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import anyio
import httpx
from fastapi import HTTPException, status
from fastapi.responses import StreamingResponse
from opentelemetry.trace import Status, StatusCode
from .settings import settings
from .auth import Tenant
from . import db
from .budget import budget_spent_gauge
from .observability import (
    tracer,
    input_tokens_counter,
    output_tokens_counter,
    ttft_histogram,
    stream_interruption_counter,
    log,
)
from .pricing import cost_pence, is_simulated_price


_client: httpx.AsyncClient | None = None


@dataclass
class TokenAllowanceCheck:
    allowed: bool
    tokens_used: int
    daily_token_budget: int
    retry_after_seconds: int


def init_client() -> None:
    global _client
    headers = {}
    if settings.litellm_api_key is not None:
        headers["Authorization"] = f"Bearer {settings.litellm_api_key.get_secret_value()}"
    _client = httpx.AsyncClient(
        base_url=settings.litellm_url,
        headers=headers,
        timeout=httpx.Timeout(120.0, connect=10.0),
    )


async def close_client() -> None:
    if _client:
        await _client.aclose()


def check_model_allowed(tenant: Tenant, model: str | None) -> None:
    if model not in tenant.allowed_models:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            f"Model '{model}' not permitted for tenant '{tenant.name}'",
        )


async def check_token_allowance(tenant: Tenant) -> TokenAllowanceCheck:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=1)
    async with db.conn() as c:
        row = await c.fetchrow(
            """
            SELECT
                COALESCE(SUM(input_tokens + output_tokens), 0) AS total,
                MIN(created_at) AS oldest_at
            FROM usage_log
            WHERE tenant_id = $1
              AND status_code < 400
              AND created_at >= $2
            """,
            tenant.id,
            cutoff,
        )
    used = int(row["total"])
    if used >= tenant.daily_token_budget:
        oldest = row["oldest_at"]
        if oldest is not None:
            retry_after = max(1, int((oldest + timedelta(days=1) - now).total_seconds()) + 1)
        else:
            retry_after = 60
        return TokenAllowanceCheck(
            allowed=False,
            tokens_used=used,
            daily_token_budget=tenant.daily_token_budget,
            retry_after_seconds=retry_after,
        )
    return TokenAllowanceCheck(
        allowed=True,
        tokens_used=used,
        daily_token_budget=tenant.daily_token_budget,
        retry_after_seconds=0,
    )


def _trace_id_hex(span) -> str:
    ctx = span.get_span_context()
    if ctx is not None and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return ""


def _parse_sse_data_line(line: str) -> tuple[bool, tuple[int, int] | None]:
    """Parse a single SSE line. Returns (is_done, usage_tuple_or_none)."""
    if not line.startswith("data:"):
        return False, None
    payload = line[5:].strip()
    if not payload:
        return False, None
    if payload == "[DONE]":
        return True, None
    try:
        evt = json.loads(payload)
    except json.JSONDecodeError:
        return False, None
    if not isinstance(evt, dict):
        return False, None
    usage = evt.get("usage")
    if isinstance(usage, dict) and (
        "prompt_tokens" in usage or "completion_tokens" in usage
    ):
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        return False, (in_tok, out_tok)
    return False, None


async def chat_completion(tenant: Tenant, body: dict) -> tuple[dict, dict[str, str]]:
    model = body.get("model")
    request_id = str(uuid.uuid4())
    simulated = is_simulated_price(model or "")

    with tracer.start_as_current_span("llm.completion") as span:
        trace_id = _trace_id_hex(span)
        span.set_attribute("gen_ai.system", "ollama")
        span.set_attribute("gen_ai.request.model", model or "")
        span.set_attribute("plato.tenant.id", tenant.id)
        span.set_attribute("plato.tenant.name", tenant.name)
        span.set_attribute("plato.request_id", request_id)
        span.set_attribute("plato.streaming", False)
        span.set_attribute("plato.pricing.simulated", simulated)

        assert _client is not None
        try:
            response = await _client.post("/v1/chat/completions", json=body)
        except httpx.HTTPError as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            span.set_attribute("error", True)
            await _log_usage(tenant, model, 0, 0, 502, request_id=request_id)
            log.error(
                "plato.completion.error",
                tenant=tenant.name,
                model=model,
                request_id=request_id,
                trace_id=trace_id,
                error=str(exc),
            )
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Upstream request failed: {exc}")

        if response.status_code >= 400:
            span.set_status(Status(StatusCode.ERROR, f"Upstream HTTP {response.status_code}"))
            span.set_attribute("error", True)
            await _log_usage(tenant, model, 0, 0, response.status_code, request_id=request_id)
            log.error(
                "plato.completion.error",
                tenant=tenant.name,
                model=model,
                request_id=request_id,
                trace_id=trace_id,
                status_code=response.status_code,
            )
            raise HTTPException(response.status_code, response.text)

        data = response.json()
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens", 0) or 0)
        output_tokens = int(usage.get("completion_tokens", 0) or 0)
        cost = await _log_usage(tenant, model, input_tokens, output_tokens, 200, request_id=request_id)

        span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
        span.set_attribute("plato.cost_pence", float(cost))
        input_tokens_counter.add(input_tokens, {"tenant": tenant.name, "model": model})
        output_tokens_counter.add(output_tokens, {"tenant": tenant.name, "model": model})
        log.info(
            "plato.completion.completed",
            tenant=tenant.name,
            model=model,
            request_id=request_id,
            trace_id=trace_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_pence=str(cost),
            simulated=simulated,
        )

        headers = {"X-Request-Id": request_id}
        if trace_id:
            headers["X-Trace-Id"] = trace_id
        return data, headers


async def stream_chat_completion(tenant: Tenant, body: dict) -> StreamingResponse:
    """Open an SSE stream to the upstream before committing HTTP 200 headers.

    - Upstream errors before streaming begins return ordinary HTTP error responses.
    - Final reported usage is recorded exactly once (even across duplicate terminal
      events or client disconnects after final totals arrive).
    - Interruptions or failures before final totals emit telemetry and never add
      estimated spend.
    """
    model = body.get("model") or ""
    request_id = str(uuid.uuid4())
    simulated = is_simulated_price(model)
    stream_body = {**body, "stream": True, "stream_options": {"include_usage": True}}

    span = tracer.start_span("llm.completion.stream")
    trace_id = _trace_id_hex(span)
    span.set_attribute("gen_ai.system", "ollama")
    span.set_attribute("gen_ai.request.model", model)
    span.set_attribute("plato.tenant.id", tenant.id)
    span.set_attribute("plato.tenant.name", tenant.name)
    span.set_attribute("plato.request_id", request_id)
    span.set_attribute("plato.streaming", True)
    span.set_attribute("plato.pricing.simulated", simulated)

    assert _client is not None
    req = _client.build_request("POST", "/v1/chat/completions", json=stream_body)
    try:
        response = await _client.send(req, stream=True)
    except httpx.HTTPError as exc:
        span.record_exception(exc)
        span.set_status(Status(StatusCode.ERROR, str(exc)))
        span.set_attribute("error", True)
        span.set_attribute("plato.stream.outcome", "upstream_error")
        stream_interruption_counter.add(1, {"tenant": tenant.name, "model": model, "reason": "upstream_error"})
        await _log_usage(tenant, model, 0, 0, 502, request_id=request_id)
        log.error(
            "plato.stream.error",
            tenant=tenant.name,
            model=model,
            request_id=request_id,
            trace_id=trace_id,
            reason="upstream_error",
            has_final_usage=False,
            error=str(exc),
        )
        span.end()
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Upstream stream failed: {exc}")

    if response.status_code >= 400:
        err_bytes = await response.aread()
        await response.aclose()
        err_text = err_bytes.decode(errors="replace")
        span.set_status(Status(StatusCode.ERROR, f"Upstream HTTP {response.status_code}"))
        span.set_attribute("error", True)
        span.set_attribute("plato.stream.outcome", "upstream_error")
        stream_interruption_counter.add(1, {"tenant": tenant.name, "model": model, "reason": "upstream_error"})
        await _log_usage(tenant, model, 0, 0, response.status_code, request_id=request_id)
        log.error(
            "plato.stream.error",
            tenant=tenant.name,
            model=model,
            request_id=request_id,
            trace_id=trace_id,
            reason="upstream_error",
            status_code=response.status_code,
            has_final_usage=False,
        )
        span.end()
        raise HTTPException(response.status_code, err_text)

    async def event_generator():
        started = time.monotonic()
        first_token_recorded = False
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        line_buffer = ""
        final_usage: tuple[int, int] | None = None
        saw_done = False
        usage_recorded = False
        stream_error = False
        client_disconnected = False

        def process_line(line: str) -> tuple[bool, bool]:
            """Update final_usage / saw_done state from a complete SSE line.
            Returns (is_done, is_content_data)."""
            nonlocal final_usage, saw_done
            stripped = line.rstrip("\r")
            is_done, parsed_usage = _parse_sse_data_line(stripped)
            if parsed_usage is not None:
                final_usage = parsed_usage
            if is_done:
                saw_done = True
                return True, False
            return False, stripped.startswith("data:")

        try:
            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                if saw_done:
                    # Ignore duplicate terminal frames after the first [DONE].
                    continue

                decoded = decoder.decode(chunk)
                line_buffer += decoded
                chunk_has_data = False
                lines = line_buffer.split("\n")
                # Keep trailing partial line in buffer until the next newline or EOF.
                line_buffer = lines.pop()

                forward_done = False
                for line in lines:
                    is_done, is_data = process_line(line)
                    if is_data:
                        chunk_has_data = True
                    if is_done:
                        forward_done = True
                        # Re-emit only up to and including the first [DONE]\n\n.
                        break

                if chunk_has_data and not first_token_recorded:
                    first_token_recorded = True
                    ttft_ms = (time.monotonic() - started) * 1000
                    ttft_histogram.record(ttft_ms, {"tenant": tenant.name, "model": model})
                    span.set_attribute("plato.streaming.ttft_ms", ttft_ms)

                if forward_done:
                    # Emit only the un-yielded portion of `decoded` through the first [DONE] line.
                    done_pos = decoded.find("data: [DONE]")
                    if done_pos == -1:
                        done_pos = decoded.find("data:[DONE]")
                    if done_pos != -1:
                        line_end = decoded.find("\n", done_pos)
                        prefix = decoded[: line_end + 1] if line_end != -1 else decoded + "\n"
                    else:
                        # [DONE] itself was split across chunks; end at the first newline.
                        line_end = decoded.find("\n")
                        prefix = decoded[: line_end + 1] if line_end != -1 else decoded + "\n"
                    if not prefix.endswith("\n\n"):
                        prefix += "\n"
                    yield prefix.encode("utf-8")
                    break

                yield chunk

            # Flush remaining bytes if stream closed without trailing newline.
            tail = decoder.decode(b"", final=True)
            if tail or line_buffer:
                for line in (line_buffer + tail).split("\n"):
                    process_line(line)

        except (GeneratorExit, asyncio.CancelledError):
            client_disconnected = True
            raise
        except httpx.HTTPError as exc:
            stream_error = True
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            span.set_attribute("error", True)
            log.error(
                "plato.stream.error",
                tenant=tenant.name,
                model=model,
                request_id=request_id,
                trace_id=trace_id,
                reason="upstream_stream_error",
                has_final_usage=final_usage is not None,
                error=str(exc),
            )
            raise
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await response.aclose()
                except Exception:
                    pass

                if final_usage is not None and not usage_recorded:
                    in_tok, out_tok = final_usage
                    cost = await _log_usage(tenant, model, in_tok, out_tok, 200, request_id=request_id)
                    usage_recorded = True
                    span.set_attribute("gen_ai.usage.input_tokens", in_tok)
                    span.set_attribute("gen_ai.usage.output_tokens", out_tok)
                    span.set_attribute("plato.cost_pence", float(cost))
                    input_tokens_counter.add(in_tok, {"tenant": tenant.name, "model": model})
                    output_tokens_counter.add(out_tok, {"tenant": tenant.name, "model": model})

                    if client_disconnected:
                        span.set_attribute("plato.stream.interrupted", True)
                        span.set_attribute("plato.stream.outcome", "client_disconnect_after_usage")
                        stream_interruption_counter.add(
                            1, {"tenant": tenant.name, "model": model, "reason": "client_disconnect_after_usage"}
                        )
                        log.warning(
                            "plato.stream.interrupted",
                            tenant=tenant.name,
                            model=model,
                            request_id=request_id,
                            trace_id=trace_id,
                            reason="client_disconnect_after_usage",
                            has_final_usage=True,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cost_pence=str(cost),
                        )
                    else:
                        span.set_attribute("plato.stream.outcome", "completed")
                        log.info(
                            "plato.stream.completed",
                            tenant=tenant.name,
                            model=model,
                            request_id=request_id,
                            trace_id=trace_id,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cost_pence=str(cost),
                            simulated=simulated,
                        )
                elif not usage_recorded:
                    # No final usage totals arrived — do NOT estimate spend.
                    if client_disconnected:
                        reason = "client_disconnect"
                    elif stream_error:
                        reason = "upstream_stream_error"
                    elif not saw_done:
                        reason = "incomplete_stream"
                    else:
                        reason = "missing_usage"

                    span.set_attribute("plato.stream.interrupted", reason != "missing_usage")
                    span.set_attribute("plato.stream.outcome", reason)
                    span.set_attribute("plato.stream.usage_estimated", False)
                    if reason in ("upstream_stream_error", "incomplete_stream"):
                        span.set_attribute("error", True)
                        span.set_status(Status(StatusCode.ERROR, reason))
                    stream_interruption_counter.add(
                        1, {"tenant": tenant.name, "model": model, "reason": reason}
                    )
                    log.warning(
                        "plato.stream.interrupted",
                        tenant=tenant.name,
                        model=model,
                        request_id=request_id,
                        trace_id=trace_id,
                        reason=reason,
                        has_final_usage=False,
                        estimated_spend=False,
                    )

                span.end()

    resp_headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-Request-Id": request_id,
    }
    if trace_id:
        resp_headers["X-Trace-Id"] = trace_id
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=resp_headers,
    )


async def _log_usage(
    tenant: Tenant,
    model: str,
    in_tok: int,
    out_tok: int,
    status_code: int,
    request_id: str | None = None,
) -> Decimal:
    cost = cost_pence(model, in_tok, out_tok) if status_code < 400 else Decimal("0")
    rid = request_id or str(uuid.uuid4())
    async with db.conn() as c:
        await c.execute(
            """
            INSERT INTO usage_log (tenant_id, request_id, model, input_tokens, output_tokens, status_code, cost_pence)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            """,
            tenant.id, rid, model, in_tok, out_tok, status_code, cost,
        )
    if status_code < 400 and cost > 0:
        budget_spent_gauge.add(
            float(cost),
            {
                "tenant": tenant.name,
                "model": model,
                "simulated": is_simulated_price(model),
            },
        )
    return cost
