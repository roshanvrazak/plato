from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    database_url: str = "postgresql://plato:plato@localhost:5432/plato"
    litellm_url: str = "http://localhost:4000"
    litellm_api_key: SecretStr | None = None
    redis_url: str = "redis://localhost:6379/0"
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    log_level: str = "INFO"


settings = Settings()
