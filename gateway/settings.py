from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    database_url: str = "postgresql://plato:plato@localhost:5432/plato"
    litellm_url: str = "http://localhost:4000"
    litellm_api_key: SecretStr | None = None
    demo_provision_token: SecretStr | None = None
    redis_url: str = "redis://localhost:6379/0"
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    log_level: str = "INFO"

    # RAG / local Ollama embedding configuration
    ollama_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768
    rag_max_file_bytes: int = 5 * 1024 * 1024
    rag_max_request_bytes: int = 5 * 1024 * 1024 + 256 * 1024
    rag_max_pdf_pages: int = 25
    rag_max_chars: int = 50_000
    rag_max_chunks: int = 100
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 100
    rag_upload_timeout_seconds: float = 60.0
    rag_query_timeout_seconds: float = 15.0


settings = Settings()
