from __future__ import annotations

import json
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
class FakeGatewayState:
    requests: list[RecordedRequest] = field(default_factory=list)
    next_status: int = 200
    next_headers: dict[str, str] = field(default_factory=dict)
    next_body: dict[str, Any] | str | None = None
    fail_on_next: bool = False
    delay_seconds: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
            self.next_status = 200
            self.next_headers = {}
            self.next_body = None
            self.fail_on_next = False
            self.delay_seconds = 0.0


class FakeGatewayServer:
    def __init__(self) -> None:
        self.state = FakeGatewayState()
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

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
                    delay = state.delay_seconds
                    state.next_status = 200
                    state.next_headers = {}
                    state.next_body = None
                    state.delay_seconds = 0.0

                if delay:
                    threading.Event().wait(delay)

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
