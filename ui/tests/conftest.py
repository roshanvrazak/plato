from __future__ import annotations

import json
import select
import socket
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any] | None


@dataclass
class StreamScript:
    """Controlled SSE stream script for deterministic streaming tests."""

    chunks: list[tuple[bytes, threading.Event | None]]
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    started: threading.Event = field(default_factory=threading.Event)
    closed: threading.Event = field(default_factory=threading.Event)
    chunks_sent: int = 0
    aborted: bool = False
    wait_after_last_seconds: float = 0.0
    wait_on_abort_event: threading.Event | None = None


@dataclass
class FakeGatewayState:
    requests: list[RecordedRequest] = field(default_factory=list)
    next_status: int = 200
    next_headers: dict[str, str] = field(default_factory=dict)
    next_body: dict[str, Any] | str | None = None
    next_stream: StreamScript | None = None
    fail_on_next: bool = False
    delay_seconds: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
            self.next_status = 200
            self.next_headers = {}
            self.next_body = None
            self.next_stream = None
            self.fail_on_next = False
            self.delay_seconds = 0.0


class FakeGatewayServer:
    def __init__(self) -> None:
        self.state = FakeGatewayState()
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path != "/v1/usage/summary":
                    self.send_response(404)
                    self.end_headers()
                    return
                api_key = self.headers.get("X-API-Key", "")
                tenant_tag = "A" if api_key.endswith("-a") else ("B" if api_key.endswith("-b") else "?")
                payload = {
                    "tenant_id": f"tenant-{tenant_tag.lower()}",
                    "tenant_name": f"demo-{tenant_tag.lower()}",
                    "window": "europe_london_day",
                    "day_start_utc": "2026-01-15T00:00:00+00:00",
                    "currency": "GBP_pence",
                    "spent_today_pence": "0.0000",
                    "daily_budget_pence": "100.0000" if tenant_tag == "A" else "0.3500",
                    "request_count": 0,
                    "simulated_request_count": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "latest_request_id": None,
                    "has_simulated_usage": False,
                    "pricing_note": "Simulated local spend only; zero provider billing.",
                }
                body_bytes = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                self.wfile.write(body_bytes)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    parsed = json.loads(raw.decode("utf-8")) if raw else None
                except json.JSONDecodeError:
                    parsed = None

                lower_headers = {k.lower(): v for k, v in self.headers.items()}
                with state.lock:
                    state.requests.append(
                        RecordedRequest(
                            method="POST",
                            path=self.path,
                            headers=lower_headers,
                            body=parsed,
                        )
                    )
                    status = state.next_status
                    extra_headers = dict(state.next_headers)
                    override_body = state.next_body
                    stream_script = state.next_stream
                    delay = state.delay_seconds
                    state.next_status = 200
                    state.next_headers = {}
                    state.next_body = None
                    state.next_stream = None
                    state.delay_seconds = 0.0

                if delay:
                    threading.Event().wait(delay)

                if stream_script is not None:
                    self._serve_stream(stream_script, lower_headers, extra_headers)
                    return

                if override_body is None:
                    model = parsed.get("model") if isinstance(parsed, dict) else "unknown"
                    api_key = lower_headers.get("x-api-key", "")
                    tenant_tag = "A" if api_key.endswith("-a") else ("B" if api_key.endswith("-b") else "?")
                    payload: dict[str, Any] | str = {
                        "id": f"chatcmpl-fake-{tenant_tag}",
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": f"Fake reply for tenant {tenant_tag} using {model}",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21},
                    }
                    extra_headers.setdefault("X-Request-Id", f"req-fake-{tenant_tag}-1")
                    extra_headers.setdefault("X-Trace-Id", f"0123456789abcdef0123456789abcd0{tenant_tag if tenant_tag in ('A', 'B') else '0'}")
                else:
                    payload = override_body

                if isinstance(payload, dict):
                    body_bytes = json.dumps(payload).encode("utf-8")
                    content_type = "application/json"
                else:
                    body_bytes = payload.encode("utf-8")
                    content_type = "text/plain; charset=utf-8"

                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body_bytes)))
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body_bytes)

            def _serve_stream(
                self,
                script: StreamScript,
                lower_headers: dict[str, str],
                extra_headers: dict[str, str],
            ) -> None:
                api_key = lower_headers.get("x-api-key", "")
                tenant_tag = "A" if api_key.endswith("-a") else ("B" if api_key.endswith("-b") else "?")
                merged = {
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache",
                    "X-Request-Id": f"req-stream-{tenant_tag}-1",
                    "X-Trace-Id": f"abcdef0123456789abcdef012345670{tenant_tag if tenant_tag in ('A', 'B') else '0'}",
                    **extra_headers,
                    **script.headers,
                }
                self.send_response(script.status)
                for hk, hv in merged.items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.flush()
                script.started.set()
                try:
                    for chunk, gate in script.chunks:
                        if gate is not None:
                            waited = 0.0
                            while not gate.is_set() and waited < 10.0:
                                readable, _, _ = select.select([self.connection], [], [], 0.05)
                                if readable:
                                    try:
                                        peek = self.connection.recv(1, socket.MSG_PEEK)
                                    except OSError:
                                        peek = b""
                                    if peek == b"":
                                        script.aborted = True
                                        break
                                waited += 0.05
                            if script.aborted or not gate.is_set():
                                script.aborted = True
                                break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        script.chunks_sent += 1
                    if not script.aborted and script.wait_after_last_seconds > 0:
                        threading.Event().wait(script.wait_after_last_seconds)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    script.aborted = True
                finally:
                    script.closed.set()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def fake_gateway():
    server = FakeGatewayServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()
