from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    app_name: str = "AI Financial Risk Copilot"
    app_version: str = "1.0.0"
    llm_provider: str = "groq"
    openai_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    model_name: str = "groq/compound"
    embedding_model: str = "text-embedding-3-small"
    chroma_collection: str = "financial_docs"
    log_level: str = "INFO"
    cors_origins: str = "*"
    upload_max_mb: int = 20

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ):
        # Prefer backend/.env over inherited shell env vars to keep runtime stable.
        return init_settings, dotenv_settings, env_settings, file_secret_settings

    def provider(self) -> str:
        return self.llm_provider.lower().strip()

    def active_api_key(self) -> str:
        provider = self.provider()
        if provider == "openai":
            if not self.openai_api_key:
                raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
            return self.openai_api_key
        if provider == "gemini":
            if not self.google_api_key:
                raise ValueError("GOOGLE_API_KEY is required when LLM_PROVIDER=gemini")
            return self.google_api_key
        if provider == "groq":
            if not self.groq_api_key:
                raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq")
            return self.groq_api_key
        raise ValueError("LLM_PROVIDER must be one of: 'openai', 'gemini', 'groq'")

    def cors_origins_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    def upload_max_bytes(self) -> int:
        return max(1, self.upload_max_mb) * 1024 * 1024


settings = Settings()

# Ensure runtime directories exist.
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
