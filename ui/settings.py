from __future__ import annotations

from urllib.parse import urlparse

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_origin(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL must be an absolute http:// or https:// origin")
    return f"{parsed.scheme}://{parsed.netloc}".lower()


def _normalize_optional_url(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL must be an absolute http:// or https:// URL")
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gateway_url: str = "http://gateway:8000"
    demo_passphrase: SecretStr
    demo_tenant_a_key: SecretStr
    demo_tenant_b_key: SecretStr
    demo_provision_token: SecretStr | None = None
    session_idle_timeout_seconds: int = 3600
    cookie_secure: bool = False
    cookie_name: str = "plato_demo_session"
    public_origin: str | None = None
    grafana_url: str | None = None
    tempo_url: str | None = None

    @field_validator("gateway_url")
    @classmethod
    def _validate_gateway_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("GATEWAY_URL must be an absolute http:// or https:// URL")
        return cleaned

    @field_validator("demo_passphrase", "demo_tenant_a_key", "demo_tenant_b_key")
    @classmethod
    def _validate_non_empty_secret(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("Required secret configuration must not be empty")
        return value

    @field_validator("session_idle_timeout_seconds")
    @classmethod
    def _validate_idle_timeout(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("SESSION_IDLE_TIMEOUT_SECONDS must be positive")
        return value

    @field_validator("public_origin")
    @classmethod
    def _validate_public_origin(cls, value: str | None) -> str | None:
        return normalize_origin(value)

    @field_validator("grafana_url", "tempo_url")
    @classmethod
    def _validate_optional_link(cls, value: str | None) -> str | None:
        return _normalize_optional_url(value)

    def telemetry_links(self) -> dict[str, str]:
        links: dict[str, str] = {}
        if self.grafana_url:
            links["grafana_url"] = self.grafana_url
        if self.tempo_url:
            links["tempo_url"] = self.tempo_url
        return links
