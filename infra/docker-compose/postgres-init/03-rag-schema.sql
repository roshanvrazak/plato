CREATE TABLE IF NOT EXISTS rag_indices (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(id),
    name TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (tenant_id, name),
    UNIQUE (id, tenant_id),
    CHECK (name ~ '^[a-z0-9](?:[a-z0-9_-]{0,61}[a-z0-9])?$')
);

CREATE TABLE IF NOT EXISTS rag_documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(id),
    index_id UUID NOT NULL,
    filename TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    media_type TEXT NOT NULL,
    revision INT NOT NULL DEFAULT 1 CHECK (revision >= 1),
    chunk_count INT NOT NULL DEFAULT 0 CHECK (chunk_count >= 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (index_id, tenant_id) REFERENCES rag_indices(id, tenant_id) ON DELETE CASCADE,
    UNIQUE (index_id, filename),
    UNIQUE (id, index_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id UUID NOT NULL REFERENCES tenants(id),
    index_id UUID NOT NULL,
    document_id UUID NOT NULL,
    revision INT NOT NULL CHECK (revision >= 1),
    position INT NOT NULL CHECK (position >= 0),
    content TEXT NOT NULL,
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding vector(768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (index_id, tenant_id) REFERENCES rag_indices(id, tenant_id) ON DELETE CASCADE,
    FOREIGN KEY (document_id, index_id, tenant_id) REFERENCES rag_documents(id, index_id, tenant_id) ON DELETE CASCADE,
    UNIQUE (document_id, revision, position)
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_scope_pos ON rag_chunks(tenant_id, index_id, document_id, position);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_tsv ON rag_chunks USING GIN (content_tsv);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw ON rag_chunks USING hnsw (embedding vector_cosine_ops);
