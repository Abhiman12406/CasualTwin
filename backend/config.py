"""Configuration settings for the CausalTwin FastAPI backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables with ``CAUSALTWIN_`` prefix."""

    model_config = SettingsConfigDict(env_prefix="CAUSALTWIN_", extra="ignore")

    app_name: str = "CausalTwin™ API"
    app_version: str = "0.1.0"
    duckdb_path: Path = Path("data/causaltwin_telemetry.duckdb")
    sqlite_path: Path = Path("data/causaltwin_meta.db")
    allowed_dataset_dir: Path = Path("data/datasets")
    max_upload_bytes: int = 10 * 1024 * 1024
    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    cors_origin_regex: str | None = None
    seed_default_run: bool = True
    default_seed: int = 42

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> list[str]:
        """Accept JSON array, comma-separated URLs, or empty string for ``cors_origins``."""
        if value is None:
            return ["http://localhost:3000", "http://127.0.0.1:3000"]
        if isinstance(value, list):
            return [str(item).strip().rstrip("/") for item in value if str(item).strip()]
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return ["http://localhost:3000", "http://127.0.0.1:3000"]
            if raw.startswith("["):
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(item).strip().rstrip("/") for item in parsed if str(item).strip()]
            return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
        raise ValueError("CAUSALTWIN_CORS_ORIGINS must be a JSON array or comma-separated list.")

    @field_validator("cors_origin_regex", mode="before")
    @classmethod
    def _normalize_cors_regex(cls, value: object) -> str | None:
        """Treat blank ``CAUSALTWIN_CORS_ORIGIN_REGEX`` values as unset."""
        if value is None:
            return None
        raw = str(value).strip()
        return raw or None
