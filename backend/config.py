"""Backend settings for the CV Assistant MVP modulith.

All config comes from environment variables (12-factor). Local dev loads them
from the repo-root `.env` via docker-compose; production sets them directly in
the Render dashboard.
"""
import os

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    service_name: str = "cv-assistant-mvp"
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    # Render assigns $PORT in production; default matches docker-compose.
    port: int = int(os.getenv("PORT", os.getenv("BACKEND_PORT", "5002")))

    # ─── Database (Neon Postgres / local docker) ──────────────────────
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/cv_assistant",
    )

    # ─── Auth ─────────────────────────────────────────────────────────
    jwt_secret: str = os.getenv("JWT_SECRET", "dev-insecure-secret-change-me")
    jwt_algorithm: str = "HS256"
    jwt_expire_days: int = int(os.getenv("JWT_EXPIRE_DAYS", "7"))

    # ─── Groq LLM (CV extraction + freshness tips) ────────────────────
    groq_api_key: str = os.getenv("CHAT_GROQ_API_KEY", "")
    groq_model: str = os.getenv("CHAT_GROQ_MODEL", "llama-3.3-70b-versatile")
    use_groq: bool = os.getenv("CHAT_USE_GROQ", "False").lower() in ("true", "1", "yes")

    # ─── CORS ─────────────────────────────────────────────────────────
    allowed_origins: str = os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://localhost:4173",
    )

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    class Config:
        case_sensitive = False
        env_file = ".env"
        extra = "ignore"


settings = Settings()
