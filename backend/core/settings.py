from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.core.schemas import ExecutionMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OMNIDESK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    workspace_root: Path = Field(default_factory=lambda: Path.home() / "OmniDesk_Workspace")
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".omnidesk")
    db_filename: str = "omnidesk.db"
    default_mode: ExecutionMode = ExecutionMode.AUTO
    log_level: str = "INFO"
    daily_budget_usd: float | None = Field(default=None, ge=0)
    models_config: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "config" / "models.toml"
    )
    embedder: Literal["auto", "ollama", "hash"] = "auto"
    ollama_base_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"

    @field_validator("workspace_root", "data_dir")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_filename


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
