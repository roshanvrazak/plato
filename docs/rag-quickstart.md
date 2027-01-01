# Tenant-Isolated Hybrid RAG Quickstart & Operator Purge

Reproducible Zero-Billing Deployment quickstart for Plato's tenant-isolated hybrid RAG milestone (`roshanvrazak/plato#10`, tickets `#21`–`#26`).

## Prerequisites

- Docker Engine + Docker Compose v2.24+ (supports `ports: !reset []`)
- Local loopback port `8000` (or set `PLATO_DEMO_PORT`, e.g. `8011`)
- ~300 MB free disk for the one-time `nomic-embed-text` local Ollama embedding model download (768-dim)

## Start a Fresh Isolated Compose Stack

Use a dedicated Compose project name so existing volumes (for example `plato-demo_pg-data` or `plato-demo_ollama-data`) are never cleared or modified. If another Plato stack is already occupying the observability host ports (`3000`/`3100`/`3200`/`4317`/`4318`/`9090`), include `infra/docker-compose/rag-smoke.yaml`.

```bash
export PLATO_LITELLM_KEY="sk-plato-rag-$(openssl rand -hex 16)"
export PLATO_DEMO_PORT=8011

docker compose -p plato-rag-smoke \
  -f infra/docker-compose/dev.yaml \
  -f infra/docker-compose/observability.yaml \
  -f infra/docker-compose/demo.yaml \
  -f infra/docker-compose/rag-smoke.yaml \
  up -d --build --wait
```

Wait until the gateway responds on `/healthz`:

```bash
curl -sf "http://127.0.0.1:${PLATO_DEMO_PORT}/healthz"
```

## Pull Local Ollama Embeddings (Zero Billing)

```bash
docker compose -p plato-rag-smoke \
  -f infra/docker-compose/dev.yaml \
  -f infra/docker-compose/observability.yaml \
  -f infra/docker-compose/demo.yaml \
  -f infra/docker-compose/rag-smoke.yaml \
  exec -T ollama ollama pull nomic-embed-text
```

No paid model or embedding API is called.

## Provision Two Tenants

`gateway.cli` flattens single-command Typer apps, so pass the Tenant name directly:

```bash
KEY_A=$(docker compose -p plato-rag-smoke \
  -f infra/docker-compose/dev.yaml \
  -f infra/docker-compose/observability.yaml \
  -f infra/docker-compose/demo.yaml \
  -f infra/docker-compose/rag-smoke.yaml \
  exec -T gateway python -m gateway.cli demo-alpha | awk '/^  plato_/{print $1}')

KEY_B=$(docker compose -p plato-rag-smoke \
  -f infra/docker-compose/dev.yaml \
  -f infra/docker-compose/observability.yaml \
  -f infra/docker-compose/demo.yaml \
  -f infra/docker-compose/rag-smoke.yaml \
  exec -T gateway python -m gateway.cli demo-beta | awk '/^  plato_/{print $1}')
```

## Upload, Retrieve, Retry, and Replace

```bash
# 1. Upload UTF-8 text to Tenant A's `handbook` (201 created)
curl -sS -X POST "http://127.0.0.1:${PLATO_DEMO_PORT}/v1/rag/indices/handbook/documents" \
  -H "X-API-Key: ${KEY_A}" \
  -F "file=@onboarding.txt;type=text/plain"

# 2. Upload text-extractable PDF to Tenant B's same-named `handbook` (201 created)
curl -sS -X POST "http://127.0.0.1:${PLATO_DEMO_PORT}/v1/rag/indices/handbook/documents" \
  -H "X-API-Key: ${KEY_B}" \
  -F "file=@safety.pdf;type=application/pdf"

# 3. Hybrid retrieval (dense cosine + PostgreSQL FTS fused via RRF; scores stay internal)
curl -sS -X POST "http://127.0.0.1:${PLATO_DEMO_PORT}/v1/rag/indices/handbook/query" \
  -H "X-API-Key: ${KEY_A}" \
  -H "Content-Type: application/json" \
  -d '{"q": "how often should I rotate security keys?", "top_k": 3}'

curl -sS -X POST "http://127.0.0.1:${PLATO_DEMO_PORT}/v1/rag/indices/handbook/query" \
  -H "X-API-Key: ${KEY_B}" \
  -H "Content-Type: application/json" \
  -d '{"q": "emergency exit stairwell evacuation", "top_k": 3}'

# 4. Identical retry (200 noop, same document_id/revision/chunk_count)
curl -sS -X POST "http://127.0.0.1:${PLATO_DEMO_PORT}/v1/rag/indices/handbook/documents" \
  -H "X-API-Key: ${KEY_A}" \
  -F "file=@onboarding.txt;type=text/plain"

# 5. Different bytes without expected_revision -> 409 revision_required (includes current_revision)
#    Different bytes with matching expected_revision -> 200 replaced (revision + 1)
#    Delayed identical retry of current bytes with older expected_revision -> 200 noop
#    Stale bytes with older expected_revision -> 412 revision_conflict (includes current_revision)
curl -sS -X POST "http://127.0.0.1:${PLATO_DEMO_PORT}/v1/rag/indices/handbook/documents" \
  -H "X-API-Key: ${KEY_A}" \
  -F "file=@onboarding-v2.txt;type=text/plain" \
  -F "expected_revision=1"
```

## Scoped Operator Purge

Use `python -m gateway.rag_purge` to preview (`--dry-run`) and remove (`--confirm`) either a single Document or an entire RAG Index owned by one Tenant. Composite foreign keys (`ON DELETE CASCADE`) remove only the targeted Tenant's rows while preserving every other Tenant's same-named RAG Index and sibling indexes. Document contents are never printed.

```bash
# Preview an index purge (no deletion)
docker compose -p plato-rag-smoke \
  -f infra/docker-compose/dev.yaml \
  -f infra/docker-compose/observability.yaml \
  -f infra/docker-compose/demo.yaml \
  -f infra/docker-compose/rag-smoke.yaml \
  exec -T gateway python -m gateway.rag_purge \
  --tenant demo-alpha --index handbook --dry-run

# Purge only Tenant A's `handbook` (leaves Tenant B's `handbook` intact)
docker compose -p plato-rag-smoke \
  -f infra/docker-compose/dev.yaml \
  -f infra/docker-compose/observability.yaml \
  -f infra/docker-compose/demo.yaml \
  -f infra/docker-compose/rag-smoke.yaml \
  exec -T gateway python -m gateway.rag_purge \
  --tenant demo-alpha --index handbook --confirm

# Optional single-document purge
docker compose -p plato-rag-smoke \
  -f infra/docker-compose/dev.yaml \
  -f infra/docker-compose/observability.yaml \
  -f infra/docker-compose/demo.yaml \
  -f infra/docker-compose/rag-smoke.yaml \
  exec -T gateway python -m gateway.rag_purge \
  --tenant demo-alpha --index handbook --document onboarding.txt --confirm
```

Equivalent scoped SQL (always run inside a transaction):

```sql
BEGIN;
DELETE FROM rag_indices
WHERE tenant_id = (SELECT id FROM tenants WHERE name = 'demo-alpha')
  AND name = 'handbook';
COMMIT;
```

## Non-Destructive Teardown

Stop containers without deleting volumes (never pass `-v`):

```bash
docker compose -p plato-rag-smoke \
  -f infra/docker-compose/dev.yaml \
  -f infra/docker-compose/observability.yaml \
  -f infra/docker-compose/demo.yaml \
  -f infra/docker-compose/rag-smoke.yaml \
  down
```

## Recorded Smoke Evidence (2027-01-01)

- Automated suite (`PYTHONPATH=. pytest -v gateway/tests/` on Python 3.12.14, packaged Docker gateway image, real `pgvector/pgvector:pg16` with `infra/docker-compose/postgres-init/*.sql`, real `redis:7-alpine`, deterministic `/api/embed` upstream): **40 passed** in 52.48s.
- Fresh isolated real-Ollama Compose stack (`plato-rag-smoke`, `nomic-embed-text:latest` 274 MB, port `8011`):
  - Provisioned `demo-alpha`, `demo-beta`, and `demo-gamma` via `gateway.cli`.
  - `demo-alpha` text upload (`onboarding.txt`): `201 created` (`revision=1`, `chunk_count=1`, `document_id=38a97258-5f1a-43fc-b696-b67ffd3b92af`).
  - `demo-beta` PDF upload (`safety.pdf`): `201 created` (`revision=1`, `chunk_count=1`, `document_id=5d03700a-5cc3-4acd-b222-0a017135de1a`).
  - `demo-alpha` query (`"how often should I rotate security keys?"`): `200`, returned `onboarding.txt`.
  - `demo-beta` query (`"emergency exit stairwell evacuation"`): `200`, returned `safety.pdf`.
  - `demo-gamma` query on `handbook`: `404 {"detail":{"code":"index_not_found","message":"RAG index not found"}}`.
  - Retry & revision flow on `demo-alpha`:
    - Identical v1 retry: `200 noop` (`revision=1`, same `document_id`).
    - Different v2 without `expected_revision`: `409 revision_required` (`current_revision=1`).
    - Valid v2 with `expected_revision=1`: `200 replaced` (`revision=2`, same `document_id`).
    - Delayed identical v2 retry with `expected_revision=1`: `200 noop` (`revision=2`).
    - Stale v1 with `expected_revision=1`: `412 revision_conflict` (`current_revision=2`).
  - Scoped operator purge on `demo-alpha` `handbook`:
    - `--dry-run`: `{"indices_matched":1,"documents_matched":1,"chunks_matched":1}`.
    - `--confirm`: `{"mode":"purged","indices_matched":1,"documents_matched":1,"chunks_matched":1}`.
    - `demo-alpha` query after purge: `404 index_not_found`.
    - `demo-beta` same-named `handbook` query after purge: `200`, returned `safety.pdf`.
- GitHub Actions workflow `.github/workflows/rag-isolation.yml` is committed and YAML-validated locally; no remote push or GitHub Actions run has been triggered yet (awaiting approval to push).
