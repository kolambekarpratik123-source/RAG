"""Settings. Override any of them with environment variables or a .env file."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    deployment_mode: Literal["standalone", "api"] = "standalone"
    api_url: str = "http://127.0.0.1:8000"
    data_dir: Path = ROOT / "data" / "runtime"
    max_upload_mb: int = 50

    # Retrieval
    embedding_backend: Literal["bge", "hash"] = "bge"  # "hash" needs no model download
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 5
    min_dense_score: float = 0.45  # below this the assistant refuses; tuned for bge-small

    # LLM
    llm_provider: Literal["mock", "gemini", "openai"] = "mock"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # Privacy
    refine_detection: bool = True  # corrections in core/detection_refiner.py
    disambiguation_enabled: bool = False
    disambiguation_low: float = 0.25
    disambiguation_high: float = 0.55
    disambiguation_window_words: int = 15
    allow_remote_disambiguation: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
