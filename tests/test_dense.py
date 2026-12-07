"""Dense retrieval plumbing, tested with a tiny deterministic encoder (no model download).

These tests check the wiring (shapes, fusion maths, factory, error messages). They say nothing about
the quality of a real embedding model: measure that with `python -m ragqa.evaluate --dense`.
"""

import sys
import zlib

import numpy as np
import pytest

from ragqa import evaluate
from ragqa.chunking import load_corpus
from ragqa.normalize import make_preprocessor
from ragqa.retriever import DenseRetriever, FusionRetriever, HybridRetriever, build_retriever
from tests.conftest import DOCS, EVAL

DIM = 256
PREPROCESS = make_preprocessor(arabic_normalization=True, remove_stopwords=True)


def stub_encoder(texts: list[str]) -> np.ndarray:
    """Hashed bag of normalised words without stopwords: more shared words gives higher cosine similarity."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in PREPROCESS(text).split():
            out[row, zlib.crc32(word.encode()) % DIM] += 1.0
    return out


@pytest.fixture(scope="module")
def chunks():
    return load_corpus(DOCS)


@pytest.fixture(scope="module")
def dense(chunks):
    return DenseRetriever(chunks, encoder=stub_encoder)


def test_dense_scores_are_one_per_chunk_and_within_0_1(dense, chunks):
    scores = dense.scores("passwords must be at least 14 characters")
    assert scores.shape == (len(chunks),)
    assert scores.min() >= 0.0 and scores.max() <= 1.0


def test_dense_search_returns_ranked_hits(dense):
    hits = dense.search("passwords must be at least 14 characters", top_k=3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert hits[0].chunk.source == "it_security.en"


def test_fusion_weight_zero_is_lexical_and_one_is_dense(chunks, dense):
    lexical = HybridRetriever(chunks)
    q = "annual leave days"
    assert np.allclose(FusionRetriever(lexical, dense, 0.0).scores(q), lexical.scores(q))
    assert np.allclose(FusionRetriever(lexical, dense, 1.0).scores(q), dense.scores(q))


def test_fusion_is_the_weighted_average(chunks, dense):
    lexical = HybridRetriever(chunks)
    q = "expense reimbursement"
    fused = FusionRetriever(lexical, dense, 0.3).scores(q)
    assert np.allclose(fused, 0.7 * lexical.scores(q) + 0.3 * dense.scores(q))


def test_fusion_rejects_bad_weight_and_mismatched_chunks(chunks, dense):
    lexical = HybridRetriever(chunks)
    with pytest.raises(ValueError):
        FusionRetriever(lexical, dense, 1.5)
    other = DenseRetriever(chunks[:5], encoder=stub_encoder)
    with pytest.raises(ValueError, match="same chunks"):
        FusionRetriever(lexical, other)


def test_dense_rejects_empty_corpus():
    with pytest.raises(ValueError):
        DenseRetriever([], encoder=stub_encoder)


def test_factory_defaults_to_lexical_and_rejects_unknown(chunks, monkeypatch):
    monkeypatch.delenv("RAGQA_RETRIEVER", raising=False)
    assert isinstance(build_retriever(chunks), HybridRetriever)
    with pytest.raises(ValueError, match="Unknown retriever"):
        build_retriever(chunks, "magic")


def test_dense_without_the_extra_gives_an_actionable_error(chunks, monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes `import fastembed` raise ImportError
    with pytest.raises(ImportError, match=r"\.\[dense\]"):
        build_retriever(chunks, "dense")


def test_suggest_min_score_is_the_midpoint_of_the_gap():
    assert evaluate.suggest_min_score([0.30, 0.25], [0.10, 0.05]) == 0.175
    assert evaluate.suggest_min_score([0.30, 0.08], [0.10, 0.05]) is None


def test_evaluate_can_include_dense_variants(chunks, monkeypatch):
    monkeypatch.setattr(
        evaluate,
        "dense_variants",
        lambda c: {"stub dense": DenseRetriever(c, encoder=stub_encoder)},
    )
    report = evaluate.run(DOCS, EVAL, min_score=0.10, include_dense=True)
    assert "stub dense" in report["variants"]
    assert set(report["variants"]["stub dense"]) >= {"hit@3", "suggested_min_score", "abstain_auc"}
    assert "stub dense" in evaluate.markdown_table(report)
