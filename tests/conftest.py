from pathlib import Path

import pytest

from ragqa import api
from ragqa.service import RagService

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
EVAL = ROOT / "data" / "eval" / "questions.jsonl"


@pytest.fixture(scope="session")
def service() -> RagService:
    """Service over the bundled sample documents, with no LLM (extractive mode)."""
    return RagService(docs_dir=DOCS, generator=None, min_score=0.10)


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("RAGQA_DOCS_DIR", str(DOCS))
    api.get_service.cache_clear()
    yield TestClient(api.app)
    api.get_service.cache_clear()
