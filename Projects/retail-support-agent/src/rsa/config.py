"""Central configuration.

Every knob is an environment variable with a safe default, so the system runs
out of the box in stub mode and needs credentials only for live LLM calls.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RSA_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM ---------------------------------------------------------------
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048
    llm_timeout_s: float = 60.0
    llm_mode: Literal["live", "stub"] = "live"
    llm_input_cost_per_mtok: float = 0.15
    llm_output_cost_per_mtok: float = 0.60

    # --- Embeddings --------------------------------------------------------
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- Retrieval ---------------------------------------------------------
    top_k: int = 5
    candidate_k: int = 25
    rrf_k: int = 60
    min_score: float = 0.0

    # --- Agent -------------------------------------------------------------
    max_steps: int = 10
    max_cost_usd: float = 0.25
    tool_timeout_s: float = 15.0
    tool_retries: int = 2

    # --- Fault injection (exception-path demos) ----------------------------
    fault: str = ""

    # --- Paths -------------------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    trace_dir: Path = Field(default=PROJECT_ROOT / "traces")

    # --- Derived paths -----------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return self._abs(self.data_dir) / "raw"

    @property
    def policies_dir(self) -> Path:
        return self.raw_dir / "policies"

    @property
    def ops_dir(self) -> Path:
        return self.raw_dir / "ops"

    @property
    def index_dir(self) -> Path:
        return self._abs(self.data_dir) / "index"

    @property
    def manifest_path(self) -> Path:
        return self._abs(self.data_dir) / "sources" / "manifest.yaml"

    @property
    def db_path(self) -> Path:
        return self.index_dir / "chunks.sqlite3"

    @property
    def embeddings_path(self) -> Path:
        return self.index_dir / "embeddings.npy"

    @property
    def embedding_ids_path(self) -> Path:
        return self.index_dir / "embedding_ids.json"

    @property
    def ingestion_summary_path(self) -> Path:
        return self.index_dir / "ingestion_summary.json"

    @staticmethod
    def _abs(p: Path) -> Path:
        return p if p.is_absolute() else PROJECT_ROOT / p

    def ensure_dirs(self) -> None:
        for d in (
            self.policies_dir,
            self.ops_dir,
            self.index_dir,
            self._abs(self.trace_dir),
            self.manifest_path.parent,
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    """Drop the cache. Used by tests that mutate the environment."""
    get_settings.cache_clear()
    return get_settings()
