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
    whisper_model: str = "base"
    whisper_language: str | None = None
    whisper_threads: int = Field(default=0, ge=0)
    whisper_beam_size: int = Field(default=1, ge=1, le=10)
    whisper_vocabulary: str = ""
    dictation_model: str | None = None
    stt_backend: Literal["cloud", "local"] = "cloud"
    cloud_stt_model: str = "whisper-large-v3-turbo"
    stt_hedge_s: float = Field(default=0.5, ge=0)
    stt_deadline_s: float = Field(default=1.5, gt=0)
    dictation_beam_size: int = Field(default=5, ge=1, le=10)
    tts_voice: str = "af_heart"
    piper_voice: str = "en_US-lessac-medium"
    wake_word: str = "hey_jarvis"
    wake_threshold: float = Field(default=0.5, gt=0, lt=1)
    follow_up_s: float = Field(default=4.0, ge=0)
    dictation_hotkey: str = "ctrl+alt+space"
    duck_factor: float = Field(default=0.2, ge=0, le=1)
    telegram_allowed_users: str = ""
    remote_ws_host: str = "127.0.0.1"
    remote_ws_port: int = Field(default=8766, ge=1, le=65535)
    remote_voice_replies: bool = True
    remote_screenshot_proofs: bool = True
    reasoning: Literal["pipeline", "step"] = "pipeline"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8765, ge=1, le=65535)

    @field_validator("whisper_language", "dictation_model", mode="before")
    @classmethod
    def _blank_is_auto(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def telegram_allowlist(self) -> list[str]:
        return [
            u.strip() for u in self.telegram_allowed_users.replace(";", ",").split(",") if u.strip()
        ]

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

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
