import os
from functools import lru_cache
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application configuration and hyperparameter settings."""

    # API Keys
    gemini_api_key: str = Field(default="")

    # Hyperparameters & Configurations
    embedding_model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    chroma_collection_name: str = Field(default="research_corpus")
    chunk_size: int = Field(default=500)
    chunk_overlap: int = Field(default=100)
    top_k_vector: int = Field(default=25)
    top_k_rerank: int = Field(default=5)
    rerank_threshold: float = Field(default=0.35)
    log_level: str = Field(default="INFO")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def validate_keys(self) -> None:
        """Validate required API keys and configuration parameters."""
        if not self.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable is required but missing. "
                "Please set it in your .env file or environment."
            )


@lru_cache()
def get_settings() -> Settings:
    """Cached settings singleton loader."""
    settings = Settings()
    return settings
