"""Integration test fixtures running the packaged gateway container against real
Postgres, real Redis, and a controlled HTTP upstream on an isolated Docker network.
"""
from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GATEWAY_DIR = REPO_ROOT / "gateway"
POSTGRES_INIT_DIR = REPO_ROOT / "infra" / "docker-compose" / "postgres-init"

UPSTREAM_SCRIPT = r'''
import hashlib
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {
    "requests": [],
    "embed_requests": [],
    "next_mode": "ok",
    "next_status": 200,
    "next_usage": None,
    "next_chunks": None,
    "embed_mode": "ok",
    "embed_status": 500,
    "embed_delay_s": 0.0,
    "embed_dim": 768,
    "embed_overrides": {},
    "embed_fail_count": 0,
    "embed_active": 0,
    "embed_max_active": 0,
    "embed_lock": threading.Lock(),
}

def reset():
    STATE["requests"] = []
    STATE["embed_requests"] = []
    STATE["next_mode"] = "ok"
    STATE["next_status"] = 200
    STATE["next_usage"] = None
    STATE["next_chunks"] = None
    STATE["embed_mode"] = "ok"
    STATE["embed_status"] = 500
    STATE["embed_delay_s"] = 0.0
    STATE["embed_dim"] = 768
    STATE["embed_overrides"] = {}
    STATE["embed_fail_count"] = 0
    STATE["embed_active"] = 0
    STATE["embed_max_active"] = 0

def deterministic_vector(text: str, dim: int = 768) -> list[float]:
    for needle, vec in STATE["embed_overrides"].items():
        if needle in text:
            if len(vec) < dim:
                return list(vec) + [0.0] * (dim - len(vec))
            return list(vec[:dim])
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    vec = [0.0] * dim
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode() or "{}")

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/__stats":
            self._send_json(200, {
                "count": len(STATE["requests"]),
                "requests": STATE["requests"],
                "embed_count": len(STATE["embed_requests"]),
                "embed_requests": STATE["embed_requests"],
                "embed_active": STATE["embed_active"],
                "embed_max_active": STATE["embed_max_active"],
            })
            return
        if self.path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/__reset":
            reset()
            self._send_json(200, {"ok": True})
            return
        if self.path == "/__config":
            cfg = self._read_json()
            for k in (
                "next_mode", "next_status", "next_usage", "next_chunks",
                "embed_mode", "embed_status", "embed_delay_s", "embed_dim",
                "embed_overrides", "embed_fail_count",
            ):
                if k in cfg:
                    STATE[k] = cfg[k]
            self._send_json(200, {"ok": True})
            return
        if self.path == "/api/embed":
            body = self._read_json()
            inputs = body.get("input", [])
            if isinstance(inputs, str):
                inputs = [inputs]
            with STATE["embed_lock"]:
                STATE["embed_requests"].append({"model": body.get("model"), "count": len(inputs)})
                STATE["embed_active"] += 1
                if STATE["embed_active"] > STATE["embed_max_active"]:
                    STATE["embed_max_active"] = STATE["embed_active"]
                mode = STATE["embed_mode"]
                err_status = STATE["embed_status"]
                delay = STATE["embed_delay_s"]
                dim = STATE["embed_dim"]
                if STATE["embed_fail_count"] > 0:
                    STATE["embed_fail_count"] -= 1
                    mode = "http_error"
            try:
                if delay > 0:
                    time.sleep(delay)
                if mode == "http_error":
                    self._send_json(err_status, {"error": "embedding upstream error"})
                    return
                if mode == "bad_dim":
                    self._send_json(200, {"embeddings": [[0.1, 0.2] for _ in inputs]})
                    return
                if mode == "bad_count":
                    self._send_json(200, {"embeddings": []})
                    return
                if mode == "bad_json":
                    raw = b"not-json"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                vectors = [deterministic_vector(t, dim) for t in inputs]
                self._send_json(200, {"model": body.get("model"), "embeddings": vectors})
                return
            finally:
                with STATE["embed_lock"]:
                    STATE["embed_active"] -= 1
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return

        body = self._read_json()
        STATE["requests"].append({
            "model": body.get("model"),
            "stream": bool(body.get("stream")),
            "stream_options": body.get("stream_options"),
            "auth": self.headers.get("Authorization"),
        })

        mode = STATE["next_mode"]
        status = STATE["next_status"]
        usage = STATE["next_usage"] or {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
        custom_chunks = STATE["next_chunks"]
        # Reset one-shot failure modes after reading so subsequent tests start clean
        if mode != "ok":
            STATE["next_mode"] = "ok"
            STATE["next_status"] = 200
            STATE["next_usage"] = None
            STATE["next_chunks"] = None

        if mode == "http_error":
            self._send_json(status, {"error": {"message": f"upstream error {status}"}})
            return

        if not body.get("stream"):
            self._send_json(200, {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}],
                "usage": usage,
            })
            return

        # Streaming SSE modes
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def send_raw(data: bytes):
            self.wfile.write(data)
            self.wfile.flush()

        def send_event(obj):
            send_raw(f"data: {json.dumps(obj)}\n\n".encode())

        if mode == "stream_split_usage":
            send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                        "choices": [{"index": 0, "delta": {"content": "hel"}, "finish_reason": None}]})
            # Split the usage event right across two writes
            raw = f"data: {json.dumps({'id': 'c1', 'object': 'chat.completion.chunk', 'model': body.get('model'), 'choices': [], 'usage': usage})}\n\n".encode()
            mid = len(raw) // 2
            send_raw(raw[:mid])
            time.sleep(0.05)
            send_raw(raw[mid:])
            send_raw(b"data: [DONE]\n\n")
            return

        if mode == "stream_duplicate_usage":
            send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                        "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]})
            usage_evt = {"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                         "choices": [], "usage": usage}
            send_event(usage_evt)
            send_event(usage_evt)
            send_raw(b"data: [DONE]\n\n")
            send_raw(b"data: [DONE]\n\n")
            return

        if mode == "stream_error_midway":
            send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                        "choices": [{"index": 0, "delta": {"content": "part"}, "finish_reason": None}]})
            time.sleep(0.05)
            # Drop TCP connection abruptly before usage or [DONE]
            self.connection.close()
            return

        if mode == "stream_slow_no_usage":
            send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                        "choices": [{"index": 0, "delta": {"content": "part"}, "finish_reason": None}]})
            try:
                for _ in range(40):
                    time.sleep(0.25)
                    send_raw(b": keepalive\n\n")
            except OSError:
                pass
            return

        if mode == "stream_slow_after_usage":
            send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                        "choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": None}]})
            send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                        "choices": [], "usage": usage})
            try:
                for _ in range(40):
                    time.sleep(0.25)
                    send_raw(b": post-usage-wait\n\n")
            except OSError:
                pass
            return

        if custom_chunks is not None:
            for ch in custom_chunks:
                send_raw(ch.encode())
                time.sleep(0.01)
            return

        # Default ok stream
        send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                    "choices": [{"index": 0, "delta": {"content": "hel"}, "finish_reason": None}]})
        send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                    "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]})
        if (body.get("stream_options") or {}).get("include_usage"):
            send_event({"id": "c1", "object": "chat.completion.chunk", "model": body.get("model"),
                        "choices": [], "usage": usage})
        send_raw(b"data: [DONE]\n\n")

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 4000), Handler).serve_forever()
'''


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def _wait_http(url: str, timeout: float = 40.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {url}")


@dataclass
class GatewayEnv:
    gateway_url: str
    upstream_url: str
    pg_container: str
    gateway_container: str
    redis_container: str
    litellm_key: str

    def reset_upstream(self) -> None:
        httpx.post(f"{self.upstream_url}/__reset", timeout=5.0).raise_for_status()

    def configure_upstream(self, **cfg) -> None:
        httpx.post(f"{self.upstream_url}/__config", json=cfg, timeout=5.0).raise_for_status()

    def upstream_stats(self) -> dict:
        return httpx.get(f"{self.upstream_url}/__stats", timeout=5.0).json()

    def psql(self, sql: str) -> str:
        res = _run([
            "docker", "exec", self.pg_container,
            "psql", "-U", "plato", "-d", "plato", "-t", "-A", "-F", "|", "-c", sql,
        ])
        return res.stdout.strip()

    def reset_state(self) -> None:
        self.psql("TRUNCATE TABLE rag_chunks, rag_documents, rag_indices, usage_log, tenants CASCADE;")
        _run(["docker", "exec", self.redis_container, "redis-cli", "FLUSHALL"])
        self.reset_upstream()

    def psql_raw(self, sql: str) -> subprocess.CompletedProcess:
        return _run([
            "docker", "exec", self.pg_container,
            "psql", "-U", "plato", "-d", "plato", "-v", "ON_ERROR_STOP=1", "-t", "-A", "-F", "|", "-c", sql,
        ], check=False)

    def create_tenant(
        self,
        name: str,
        *,
        budget: int = 100000,
        models: list[str] | None = None,
        daily_budget_pence: str = "100",
        req_capacity: int = 20,
        req_refill_per_sec: str = "2",
        token_capacity: int = 10000,
        token_refill_per_sec: str = "100",
    ) -> tuple[str, str]:
        cmd = [
            "docker", "exec", self.gateway_container,
            "python", "-m", "gateway.cli", name,
            "--budget", str(budget),
            "--daily-budget-pence", daily_budget_pence,
            "--req-capacity", str(req_capacity),
            "--req-refill-per-sec", req_refill_per_sec,
            "--token-capacity", str(token_capacity),
            "--token-refill-per-sec", token_refill_per_sec,
        ]
        for m in (models or ["local-llama3"]):
            cmd.extend(["--model", m])
        res = _run(cmd)
        api_key = ""
        for line in res.stdout.splitlines():
            if line.strip().startswith("plato_"):
                api_key = line.strip()
                break
        assert api_key, f"Failed to parse API key from CLI output:\n{res.stdout}"
        tenant_id = self.psql(f"SELECT id FROM tenants WHERE name = '{name}';")
        assert tenant_id
        return tenant_id, api_key

    def usage_rows(self, tenant_id: str) -> list[dict]:
        out = self.psql(
            "SELECT model, input_tokens, output_tokens, cost_pence, status_code "
            f"FROM usage_log WHERE tenant_id = '{tenant_id}' ORDER BY id;"
        )
        rows = []
        for line in out.splitlines():
            if not line:
                continue
            model, in_tok, out_tok, cost, status_code = line.split("|")
            rows.append({
                "model": model,
                "input_tokens": int(in_tok),
                "output_tokens": int(out_tok),
                "cost_pence": cost,
                "status_code": int(status_code),
            })
        return rows

    def gateway_logs(self) -> str:
        res = _run(["docker", "logs", self.gateway_container], check=False)
        return res.stdout + "\n" + res.stderr


@pytest.fixture(scope="session")
def gateway_env() -> Iterator[GatewayEnv]:
    suffix = secrets.token_hex(4)
    net = f"plato-test-{suffix}"
    pg = f"plato-test-pg-{suffix}"
    rd = f"plato-test-rd-{suffix}"
    up = f"plato-test-up-{suffix}"
    gw = f"plato-test-gw-{suffix}"
    img = f"plato-gateway-test:{suffix}"
    litellm_key = f"sk-test-{secrets.token_hex(12)}"
    gw_port = _free_port()
    up_port = _free_port()

    try:
        _run(["docker", "build", "-t", img, str(GATEWAY_DIR)])
        _run(["docker", "network", "create", net])

        _run([
            "docker", "run", "-d", "--rm", "--name", pg, "--network", net,
            "-e", "POSTGRES_USER=plato",
            "-e", "POSTGRES_PASSWORD=plato",
            "-e", "POSTGRES_DB=plato",
            "-v", f"{POSTGRES_INIT_DIR}:/docker-entrypoint-initdb.d:ro",
            "pgvector/pgvector:pg16",
        ])
        _run([
            "docker", "run", "-d", "--rm", "--name", rd, "--network", net,
            "redis:7-alpine",
        ])
        _run([
            "docker", "run", "-d", "--rm", "--name", up, "--network", net,
            "-p", f"127.0.0.1:{up_port}:4000",
            img, "python", "-c", UPSTREAM_SCRIPT,
        ])

        # Wait for Postgres and Redis
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            r = _run(["docker", "exec", pg, "pg_isready", "-h", "127.0.0.1", "-U", "plato", "-d", "plato"], check=False)
            if r.returncode == 0:
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("Postgres failed to become ready")

        _run([
            "docker", "run", "-d", "--rm", "--name", gw, "--network", net,
            "-p", f"127.0.0.1:{gw_port}:8000",
            "-e", f"DATABASE_URL=postgresql://plato:plato@{pg}:5432/plato",
            "-e", f"REDIS_URL=redis://{rd}:6379/0",
            "-e", f"LITELLM_URL=http://{up}:4000",
            "-e", f"LITELLM_API_KEY={litellm_key}",
            "-e", f"OLLAMA_URL=http://{up}:4000",
            "-e", "OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4317",
            img,
        ])

        gateway_url = f"http://127.0.0.1:{gw_port}"
        upstream_url = f"http://127.0.0.1:{up_port}"
        _wait_http(f"{upstream_url}/healthz")
        _wait_http(f"{gateway_url}/healthz")

        yield GatewayEnv(
            gateway_url=gateway_url,
            upstream_url=upstream_url,
            pg_container=pg,
            gateway_container=gw,
            redis_container=rd,
            litellm_key=litellm_key,
        )
    finally:
        for c in (gw, up, rd, pg):
            _run(["docker", "rm", "-f", c], check=False)
        _run(["docker", "network", "rm", net], check=False)
        _run(["docker", "rmi", "-f", img], check=False)


@pytest.fixture(autouse=True)
def clean_env(gateway_env: GatewayEnv) -> GatewayEnv:
    gateway_env.reset_state()
    return gateway_env
