"""Runtime settings, read from environment variables (prefix CONTRACTIQ_)."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"CONTRACTIQ_{name}", default)


def _bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # PostgreSQL in production, e.g. postgresql+psycopg2://user:pass@host/contractiq
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "sqlite:///data/contractiq.db"))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", "data/index")))
    rules_path: Path = field(default_factory=lambda: Path(_env("RULES_PATH", "configs/rules.yaml")))

    # Retrieval. "hashing" embeddings / "lexical" reranker need no model downloads (tests, quick demos).
    embedder: str = field(default_factory=lambda: _env("EMBEDDER", "bge"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker: str = field(default_factory=lambda: _env("RERANKER", "cross-encoder"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "BAAI/bge-reranker-base"))
    bm25_k: int = field(default_factory=lambda: int(_env("BM25_K", "20")))
    dense_k: int = field(default_factory=lambda: int(_env("DENSE_K", "20")))
    rerank_top_n: int = field(default_factory=lambda: int(_env("RERANK_TOP_N", "5")))
    # Calibrated for bge-reranker sigmoid scores: unrelated clauses score < 0.005, relevant ones 0.02-0.95.
    min_evidence_score: float = field(default_factory=lambda: float(_env("MIN_EVIDENCE_SCORE", "0.01")))

    # Answer generation: "hf-local" (transformers), "hf-api" (HF Inference API) or "extractive" (no LLM).
    llm_backend: str = field(default_factory=lambda: _env("LLM_BACKEND", "hf-local"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
    llm_max_new_tokens: int = field(default_factory=lambda: int(_env("LLM_MAX_NEW_TOKENS", "256")))
    max_retrieval_attempts: int = field(default_factory=lambda: int(_env("MAX_RETRIEVAL_ATTEMPTS", "2")))
    min_support_score: float = field(default_factory=lambda: float(_env("MIN_SUPPORT_SCORE", "0.30")))

    torch_threads: int = field(default_factory=lambda: int(_env("TORCH_THREADS", "16")))  # 0 = torch default
    chunk_max_chars: int = field(default_factory=lambda: int(_env("CHUNK_MAX_CHARS", "1500")))


def get_settings() -> Settings:
    return Settings()
