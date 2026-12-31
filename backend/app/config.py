"""Runtime settings, read from environment variables with safe defaults.

Secrets never live here. They come from the environment or from the git-ignored .env file.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

# Variables that are already set (for example by Docker) win over the file.
load_dotenv(PROJECT_ROOT / ".env")


def _csv_env(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    model_dir: Path = field(default_factory=lambda: Path(os.getenv("LENDWISE_MODEL_DIR", PROJECT_ROOT / "models")))
    model_file: str = field(default_factory=lambda: os.getenv("LENDWISE_MODEL_FILE", "lendwise_model_production.joblib"))
    clip_bounds_file: str = "clip_bounds.json"

    # The model was trained on euro amounts. RM inputs are converted at a fixed, documented rate.
    myr_per_eur: float = field(default_factory=lambda: float(os.getenv("MYR_PER_EUR", "4.51")))
    fx_source: str = field(default_factory=lambda: os.getenv(
        "FX_SOURCE", "ECB euro reference rate, 3 Dec 2026: 1 EUR = 4.51 MYR"))

    # Every prediction uses the same hour and weekday, so the PD does not depend on when it is made.
    # The defaults are the most common values in the 2018-2023 training loans.
    signed_hour: int = field(default_factory=lambda: int(os.getenv("MODEL_SIGNED_HOUR", "10")))
    signed_weekday: int = field(default_factory=lambda: int(os.getenv("MODEL_SIGNED_WEEKDAY", "3")))  # 1 = Monday

    # For the real timestamps of records and reports.
    timezone: str = field(default_factory=lambda: os.getenv("APP_TIMEZONE", "Asia/Kuala_Lumpur"))
    cors_origins: list[str] = field(default_factory=lambda: _csv_env(
        "CORS_ORIGINS", "http://localhost:3000,http://localhost:5173"))

    @property
    def model_path(self) -> Path:
        return self.model_dir / self.model_file

    @property
    def clip_bounds_path(self) -> Path:
        return self.model_dir / self.clip_bounds_file


def get_settings() -> Settings:
    return Settings()
