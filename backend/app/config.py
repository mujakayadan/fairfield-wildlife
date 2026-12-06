"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SPECIES_CLASSES: tuple[str, ...] = (
    "bobcat",
    "deer",
    "opossum",
    "raccoon",
    "squirrel",
)


class Settings(BaseSettings):
    """Runtime settings for the Fairfield Wildlife Surveillance backend."""

    model_config = SettingsConfigDict(
        env_prefix="FWSA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Fairfield Wildlife Surveillance API"
    app_version: str = "2.0.0"
    db_path: Path = Path("data/wildlife.db")
    media_dir: Path = Path("media")
    model_path: Path = Path(r"D:\Codes\wildlife\FWSA\models\best.onnx")
    detector_backend: Literal["auto", "onnx", "ultralytics", "mock"] = "auto"
    default_conf: float = Field(default=0.45, ge=0.05, le=0.99)
    iou_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
