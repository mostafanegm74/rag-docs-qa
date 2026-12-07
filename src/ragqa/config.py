"""Configuration read from environment variables, with sensible defaults.
Run commands from the repo root so the relative default paths resolve."""

import os
from pathlib import Path


def docs_dir() -> Path:
    return Path(os.getenv("RAGQA_DOCS_DIR", "data/docs"))


def eval_path() -> Path:
    return Path(os.getenv("RAGQA_EVAL_PATH", "data/eval/questions.jsonl"))


def reports_dir() -> Path:
    return Path(os.getenv("RAGQA_REPORTS_DIR", "reports"))


def llm_model() -> str:
    return os.getenv("RAGQA_LLM_MODEL", "claude-haiku-5-5")


def min_score() -> float:
    """Below this retrieval score the service abstains instead of guessing."""
    return float(os.getenv("RAGQA_MIN_SCORE", "0.10"))


def retriever_kind() -> str:
    """ "lexical" (default, no extra dependencies) or "dense" (embeddings + lexical, needs the dense extra)."""
    return os.getenv("RAGQA_RETRIEVER", "lexical").strip().lower()


def embed_model() -> str:
    return os.getenv("RAGQA_EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


TOP_K = 3
