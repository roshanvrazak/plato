# Plato architecture

Plato separates tenant-facing interaction, model routing, document retrieval, and observability. The gateway is the enforcement point for all tenant requests, whether they come from an API client or the Evidence workspace.

## Request paths

```mermaid
flowchart LR
    Browser["Browser"] -->|Presenter session| UI["Evidence workspace"]
    UI -->|Server-held tenant API key| Gateway["FastAPI gateway"]
    Client["API client"] -->|X-API-Key| Gateway

    Gateway -->|Request and token limits| Redis["Redis"]
    Gateway -->|Tenant settings, usage and spend| Pg["PostgreSQL + pgvector"]
    Gateway -->|Chat completion| LiteLLM["LiteLLM"]
    LiteLLM -->|Local chat inference| Ollama["Ollama"]
    Gateway -->|Document and query embeddings| Ollama
    Gateway -->|Vector and full-text retrieval| Pg

    Gateway -->|Traces and metrics| OTel["OpenTelemetry Collector"]
    OTel --> Tempo["Tempo"]
    OTel --> Prom["Prometheus"]
    Grafana["Grafana"] -->|Trace queries| Tempo
    Grafana -->|Metric queries| Prom
    Grafana -->|Usage and spend queries| Pg
```

### Chat and accounting

1. The gateway authenticates the tenant and checks the requested model against its allowlist.
2. Redis enforces per-tenant request and token buckets. The gateway also checks the rolling token allowance and the spend budget for the Europe/London calendar day.
3. LiteLLM sends an admitted request to the configured model. The gateway returns JSON or forwards incremental SSE.
4. Reported final token counts populate the PostgreSQL usage record. An interrupted stream that never reports final counts adds no estimated spend. The priced local model alias uses simulated rates; the spend check is not an atomic reservation across concurrent requests.

### Document ingestion and retrieval

1. The gateway extracts text from the upload, splits it into chunks, and requests embeddings from Ollama.
2. PostgreSQL stores chunk text, embeddings, and source metadata. Uploading identical bytes again preserves the current Document Version; a replacement requires the expected revision.
3. Queries run vector and keyword searches scoped to the authenticated tenant and its index **before** combining rankings using reciprocal rank fusion. Two tenants can use the same index name without sharing content.

## AWS deployment layout

```mermaid
flowchart LR
    Build["Build gateway and workspace images"] --> ECR["Amazon ECR"]
    Operator["Deployment operator"] --> TF["Terraform"]
    TF --> State["Amazon S3 · Terraform state"]
    TF --> Lock["Amazon DynamoDB · state locking"]
    TF --> ECR
    TF --> EKS
    Operator --> Helm["Helm"]
    Helm --> EKS
    ECR -->|Image digests| EKS

    subgraph EKS["Amazon EKS"]
        UI["Evidence workspace"]
        Gateway["Plato gateway"]
        UI --> Gateway
    end

    Gateway --> Dependencies["Configured PostgreSQL, Redis, inference and telemetry services"]
```

This diagram shows the intended AWS deployment. The Helm chart deploys the gateway and can enable the browser workspace. The operator supplies the dependency endpoints and Kubernetes Secrets. The repository includes AWS backend configuration for S3 state storage and DynamoDB state locking. Provisioning and running the application on managed AWS has not been verified.
