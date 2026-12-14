"""Central, validated configuration. The ONLY place that reads environment variables."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini"]
ImageProviderChoice = Literal["auto", "huggingface", "gemini", "procedural"]
SearchProviderChoice = Literal["auto", "tavily", "serper", "ddgs"]
EmbeddingProviderChoice = Literal["auto", "gemini", "local"]
PublishMode = Literal["sandbox", "live"]


class ConfigError(RuntimeError):
    """Raised when required configuration (e.g., an API key) is missing."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    gemini_api_key: SecretStr | None = None

    default_provider: Provider = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    max_retries: int = Field(default=3, ge=0, le=10)
    request_timeout_s: float = Field(default=60.0, gt=0)
    output_dir: Path = Path("outputs")
    brand_name: str = "CampaignForge"

    # Image generation
    image_provider: ImageProviderChoice = "auto"
    imagen_model: str = "gemini-3.1-flash-image"
    hf_token: SecretStr | None = None
    hf_image_model: str = "black-forest-labs/FLUX.1-schnell"
    allow_image_fallback: bool = True

    # Web search
    search_provider: SearchProviderChoice = "auto"
    tavily_api_key: SecretStr | None = None
    serper_api_key: SecretStr | None = None

    # Async publishing & OAuth
    publish_mode: PublishMode = "sandbox"
    database_url: str | None = None
    scheduler_poll_seconds: int = Field(default=15, ge=1, le=3600)

    # Pillar 3 & 4: Brand Guidelines RAG & Persistent Brand Memory
    brand_docs_dir: Path = Path("data/brand_docs")
    rag_index_dir: Path = Path("outputs/rag_index")
    embedding_provider: EmbeddingProviderChoice = "auto"
    gemini_embedding_model: str = "gemini-embedding-001"
    rag_chunk_size: int = Field(default=650, ge=150, le=4000)
    rag_chunk_overlap: int = Field(default=100, ge=0, le=1000)
    rag_rrf_k: int = Field(default=60, ge=1, le=200)
    memory_db_url: str | None = None
    short_term_summary_trigger_turns: int = Field(default=6, ge=2, le=50)
    short_term_keep_recent_turns: int = Field(default=4, ge=1, le=20)

    linkedin_access_token: SecretStr | None = None
    linkedin_author_urn: str | None = None
    instagram_access_token: SecretStr | None = None
    instagram_account_id: str | None = None
    instagram_public_image_base_url: str | None = None
    youtube_access_token: SecretStr | None = None
    youtube_channel_id: str | None = None

    def require_key(self, provider: Provider = "gemini") -> str:
        """Return the raw key for an LLM provider, or fail with an actionable message."""
        secret: SecretStr | None = getattr(self, f"{provider}_api_key")
        if secret is None or not secret.get_secret_value().strip():
            raise ConfigError(
                f"Missing {provider.upper()}_API_KEY. Add it to your .env file "
                f"(see .env.example)."
            )
        return secret.get_secret_value()

    def secret_value(self, field_name: str) -> str | None:
        secret: SecretStr | None = getattr(self, field_name, None)
        if secret is None:
            return None
        val = secret.get_secret_value().strip()
        return val or None

    def effective_database_url(self) -> str:
        if self.database_url and self.database_url.strip():
            return self.database_url.strip()
        db_path = (self.output_dir / "scheduler_queue.db").resolve()
        return f"sqlite:///{db_path.as_posix()}"

    def effective_memory_database_url(self) -> str:
        if self.memory_db_url and self.memory_db_url.strip():
            return self.memory_db_url.strip()
        db_path = (self.output_dir / "brand_memory.db").resolve()
        return f"sqlite:///{db_path.as_posix()}"

    def effective_rag_index_dir(self) -> Path:
        if self.rag_index_dir != Path("outputs/rag_index"):
            return self.rag_index_dir
        return self.output_dir / "rag_index"


@lru_cache
def get_settings() -> Settings:
    return Settings()
