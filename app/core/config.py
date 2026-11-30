"""Application configuration loaded from environment variables.

``backend/.env`` is loaded automatically (values already present in the process
environment always win, so ``GROQ_API_KEY=... ./run_linux.sh`` works).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load backend/.env once at import time — never overriding real env vars.
_BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_BACKEND_DIR / ".env", override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _default_device() -> str:
    return os.getenv("DEVICE", "auto").strip().lower() or "auto"


def _default_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    return [o.strip() for o in raw.split(",") if o.strip()]


@dataclass(frozen=True)
class Settings:
    # Server
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "info").lower())

    # Model / weights
    arch: str = field(default_factory=lambda: os.getenv("MODEL_ARCH", "efficientnet_b0"))
    weights_dir: Path = field(
        default_factory=lambda: Path(os.getenv("WEIGHTS_DIR", "") or (Path(__file__).resolve().parents[2] / "weights")).expanduser()
    )
    weights_source_dir: str = field(default_factory=lambda: os.getenv("WEIGHTS_SOURCE_DIR", ""))
    weights_base_url: str = field(default_factory=lambda: os.getenv("WEIGHTS_BASE_URL", "").rstrip("/"))
    fail_on_missing_weights: bool = field(default_factory=lambda: _env_bool("FAIL_ON_MISSING_WEIGHTS", False))

    # Inference
    device: str = field(default_factory=_default_device)
    gradcam_enabled: bool = field(default_factory=lambda: _env_bool("GRADCAM_ENABLED", True))

    # Upload validation
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 20))
    max_pixels: int = field(default_factory=lambda: _env_int("MAX_PIXELS", 40_000_000))

    # CORS
    cors_origins: list[str] = field(default_factory=_default_origins)

    # Conversational AI (Groq) — credentials stay server-side only
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    )
    groq_base_url: str = field(
        default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com").strip()
    )
    groq_timeout: float = field(default_factory=lambda: _env_float("GROQ_TIMEOUT", 45.0))
    groq_max_retries: int = field(default_factory=lambda: _env_int("GROQ_MAX_RETRIES", 2))

    @property
    def chat_enabled(self) -> bool:
        return bool(self.groq_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def weight_files(self) -> dict[str, str]:
        """Modality -> expected weight file name (same convention as the notebook)."""
        return {"CT": f"{self.arch}_CT.h5", "MRI": f"{self.arch}_MRI.h5"}


def load_settings() -> Settings:
    return Settings()
