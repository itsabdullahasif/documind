"""Centralised configuration loaded from environment variables / .env."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings.

    Values can be overridden via environment variables or a `.env` file.
    DocuMind runs fully offline with free, local components by default --
    no API keys required.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Embeddings (local, via sentence-transformers -- free, runs on CPU)
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Vector store (local, persisted on disk)
    CHROMA_PATH: str = "./data/chroma"
    COLLECTION_NAME: str = "documind"

    # Retrieval / chunking
    TOP_K: int = 4
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    # Network
    BACKEND_URL: str = "http://localhost:8000"


# Module-level singleton; cheap to import everywhere.
settings = Settings()
