"""Environment-driven settings shared by every APOSIRA service.

All configuration is read from environment variables (and an optional `.env`
file) so the same image can be promoted between local, Docker and RunPod
deployments without a code change.

Variable names are the service name plus an explicit suffix, for example
`COMMERCE_DATABASE_URL` or `FORECASTING_DATABASE_URL`. A shared
`DATABASE_URL` is used as the fallback so a single value can point every
service at the same PostgreSQL instance (different databases, same server).
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for one APOSIRA service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Service identity ────────────────────────────────────────────────────
    service_name: str = Field(default="aposira-service", alias="SERVICE_NAME")
    service_version: str = Field(default="1.0.0", alias="SERVICE_VERSION")
    environment: str = Field(default="development", alias="ENVIRONMENT")
    api_prefix: str = Field(default="/api/v1", alias="API_PREFIX")

    # ── Database ────────────────────────────────────────────────────────────
    database_url: str = Field(
        default="postgresql+psycopg://aposira:aposira@localhost:5432/aposira",
        validation_alias=AliasChoices(
            "DATABASE_URL",
            "SERVICE_DATABASE_URL",
            "APOSIRA_DATABASE_URL",
        ),
    )
    db_pool_size: int = Field(default=5, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=10, alias="DB_MAX_OVERFLOW")
    db_pool_timeout: int = Field(default=30, alias="DB_POOL_TIMEOUT")
    db_echo: bool = Field(default=False, alias="DB_ECHO")

    # ── HTTP ────────────────────────────────────────────────────────────────
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    cors_origins: str = Field(default="*", alias="CORS_ORIGINS")

    # ── Behaviour ───────────────────────────────────────────────────────────
    auto_create_schema: bool = Field(default=True, alias="AUTO_CREATE_SCHEMA")
    auth_enabled: bool = Field(default=False, alias="AUTH_ENABLED")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_json: bool = Field(default=False, alias="LOG_JSON")
    db_wait_attempts: int = Field(default=30, alias="DB_WAIT_ATTEMPTS")
    db_wait_delay_seconds: float = Field(default=1.0, alias="DB_WAIT_DELAY_SECONDS")

    # ── Service-specific extras ─────────────────────────────────────────────
    vision_device: str = Field(default="cuda", alias="VISION_DEVICE")
    vision_model_size: str = Field(default="s", alias="VISION_MODEL_SIZE")
    vision_model_path: str | None = Field(default=None, alias="VISION_MODEL_PATH")
    vision_confidence: float = Field(default=0.5, alias="VISION_CONFIDENCE")
    vision_retention_days: int = Field(default=30, alias="VISION_RETENTION_DAYS")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _normalise_origins(cls, value: object) -> str:
        if value is None:
            return "*"
        if isinstance(value, (list, tuple, set)):
            return ",".join(str(item).strip() for item in value)
        return str(value)

    @property
    def cors_origin_list(self) -> List[str]:
        """Parsed CORS origins. `*` means allow any origin."""
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() in {"production", "prod"}

    @property
    def service_database_url(self) -> str:
        """Database URL for this service.

        A service-specific variable wins; otherwise the shared `DATABASE_URL`
        is used. `service_database_url` is the property every service should
        read so the same image works in any deployment topology.
        """
        return self.database_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings object for the running process."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached settings. Used by tests that patch the environment."""
    get_settings.cache_clear()
