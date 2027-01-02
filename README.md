# Plato

Plato is a multi-tenant LLM gateway and document retrieval service. It gives clients one API for model access, enforces limits per tenant, and records usage and traces. The Evidence workspace provides a browser interface for chat, document retrieval, and inspecting request outcomes.

## What it does

- **Model access:** An OpenAI-compatible chat completions endpoint supports JSON responses and incremental server-sent events (SSE). LiteLLM routes requests to the model provider.
- **Tenant policies:** API-key authentication selects the tenant. Model allowlists, Redis request and token buckets, a rolling token allowance, and a daily spend budget are checked before the model is called.
- **Hybrid retrieval:** Upload text or text-extractable PDFs to a tenant-owned index. Plato ranks matching passages using vector similarity and PostgreSQL full-text search, then returns the source filename, revision, and chunk position. Retrieval returns passages directly.
- **Usage and observability:** PostgreSQL records reported token usage and cost. OpenTelemetry exports traces and metrics, and Grafana displays recorded spend. The browser can show request and trace IDs when available.

## Run the gateway locally

Requires Docker Engine, Docker Compose v2.24.4 or newer, OpenSSL, and cURL. From the repository root, start a dedicated Compose project:

```bash
export PLATO_LITELLM_KEY="sk-$(openssl rand -hex 24)"
project="plato-local-$(openssl rand -hex 4)"

dc() {
  docker compose -p "$project" \
    -f infra/docker-compose/dev.yaml \
    -f infra/docker-compose/smoke.yaml "$@"
}

dc up -d --build --wait
dc exec -T ollama ollama pull llama3.2:3b
curl -fsS --retry 10 --retry-connrefused http://127.0.0.1:8000/healthz

tenant_key=$(dc exec -T gateway python -m gateway.cli quickstart |
  awk '$1 ~ /^plato_/ { print $1 }')

curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "X-API-Key: $tenant_key" \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-llama3","messages":[{"role":"user","content":"What does an API gateway do?"}],"max_tokens":64}'
```

For retrieval, also run `dc exec -T ollama ollama pull nomic-embed-text`. To stop this Compose project, run `dc down` in the same shell. Its named volumes are preserved.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /healthz` | Gateway health |
| `POST /v1/chat/completions` | Chat completion; set `stream: true` for SSE |
| `POST /v1/rag/indices/{name}/documents` | Ingest a multipart text or PDF upload |
| `POST /v1/rag/indices/{name}/query` | Search an index owned by the authenticated tenant |
| `GET /v1/usage/summary` | Read recorded usage and spend for the tenant’s current Europe/London day |

The `/v1` endpoints use the `X-API-Key` header. See [retrieval examples](docs/rag-quickstart.md) for ingestion, identical retries, versioned replacement, and operator cleanup.

## Architecture and deployment

See the [architecture diagram](docs/architecture.md) for the chat, retrieval, and telemetry paths and the AWS deployment layout.

The repository includes Docker images for the gateway and browser workspace, a [Helm chart](infra/helm/plato-gateway/) for Kubernetes, and [Terraform configuration](infra/terraform/) for AWS infrastructure and state. The AWS deployment layout uses Amazon ECR for container images and Amazon EKS for the application workloads. PostgreSQL, Redis, inference, and telemetry endpoints are configured separately from the application chart.

## Tests

Use Python 3.12. Run the suites separately because they each define their own test fixtures. The gateway integration suite uses Docker for PostgreSQL and Redis; the browser suite needs Chromium.

```bash
python -m pip install -r gateway/requirements.txt -r ui/requirements.txt pytest playwright
python -m playwright install chromium
PYTHONPATH=. python -m pytest gateway/tests/
PYTHONPATH=. python -m pytest ui/tests/
```
