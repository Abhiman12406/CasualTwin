"""Configuration settings for the CausalTwin FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables with ``CAUSALTWIN_`` prefix."""

    model_config = SettingsConfigDict(env_prefix="CAUSALTWIN_", extra="ignore")

    app_name: str = "CausalTwin™ API"
    app_version: str = "0.1.0"
    duckdb_path: Path = Path("data/causaltwin_telemetry.duckdb")
    sqlite_path: Path = Path("data/causaltwin_meta.db")
    allowed_dataset_dir: Path = Path("data/datasets")
    max_upload_bytes: int = 10 * 1024 * 1024
    cors_origins: list[str] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    cors_origin_regex: str | None = None
    seed_default_run: bool = True
    default_seed: int = 42
