"""Hybrid lexical retriever: word TF-IDF + character n-gram TF-IDF.

Word n-grams match exact terms; character n-grams (3-5) survive Arabic prefixes and
suffixes, spelling variants and small typos. The final score is a weighted average of
the two cosine similarities.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ragqa import config
from ragqa.chunking import Chunk
from ragqa.normalize import make_preprocessor


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        word_weight: float = 0.5,
        use_normalizer: bool = True,
        remove_stopwords: bool = True,
    ):
        if not chunks:
            raise ValueError("Cannot build an index from zero chunks")
        if not 0.0 <= word_weight <= 1.0:
            raise ValueError("word_weight must be between 0 and 1")
        self.chunks = chunks
        self.word_weight = word_weight
        prep = make_preprocessor(use_normalizer, remove_stopwords)

        self._word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, preprocessor=prep)
        self._char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, preprocessor=prep)
        texts = [c.index_text for c in chunks]
        self._word_matrix = self._word.fit_transform(texts)
        self._char_matrix = self._char.fit_transform(texts)

    def scores(self, query: str) -> np.ndarray:
        # TF-IDF rows are L2-normalised, so a dot product is the cosine similarity.
        word = (self._word_matrix @ self._word.transform([query]).T).toarray().ravel()
        char = (self._char_matrix @ self._char.transform([query]).T).toarray().ravel()
        return self.word_weight * word + (1 - self.word_weight) * char

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        scores = self.scores(query)
        order = np.argsort(-scores)[:top_k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]


Encoder = Callable[[list[str]], np.ndarray]


def _normalise_rows(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


class DenseRetriever:
    """Embedding retriever: cosine similarity between sentence embeddings.

    Embeddings capture meaning, so a question can match a passage that shares no words with it.
    `encoder` is injectable (tests use a tiny deterministic one); by default the optional
    `fastembed` package is used, which runs ONNX models on CPU and downloads the model on first use.
    """

    def __init__(self, chunks: list[Chunk], encoder: Encoder | None = None, model_name: str | None = None):
        if not chunks:
            raise ValueError("Cannot build an index from zero chunks")
        self.chunks = chunks
        if encoder is None:
            encoder_query, encoder_passage = _fastembed_encoders(model_name or config.embed_model())
        else:
            encoder_query = encoder_passage = encoder
        self._encode_query = encoder_query
        self._matrix = _normalise_rows(encoder_passage([c.index_text for c in chunks]))

    def scores(self, query: str) -> np.ndarray:
        q = _normalise_rows(self._encode_query([query]))[0]
        # Cosine similarity can be slightly negative; clip so scores stay comparable with TF-IDF scores.
        return np.clip(self._matrix @ q, 0.0, 1.0)

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        scores = self.scores(query)
        order = np.argsort(-scores)[:top_k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]


def _fastembed_encoders(model_name: str) -> tuple[Encoder, Encoder]:
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:  # pragma: no cover - message is tested via monkeypatch
        raise ImportError('Dense retrieval needs the optional extra: pip install -e ".[dense]"') from exc
    model = TextEmbedding(model_name)

    def query(texts: list[str]) -> np.ndarray:
        return np.vstack(list(model.query_embed(texts)))

    def passage(texts: list[str]) -> np.ndarray:
        return np.vstack(list(model.passage_embed(texts)))

    return query, passage


class FusionRetriever:
    """Weighted average of lexical (TF-IDF) and dense (embedding) scores.

    Lexical scores are strong on exact terms and numbers; dense scores are strong on paraphrases.
    Dense cosine scores usually sit higher and closer together than TF-IDF scores, so the
    abstention threshold (RAGQA_MIN_SCORE) must be re-calibrated: run `python -m ragqa.evaluate --dense`.
    """

    def __init__(self, lexical: HybridRetriever, dense: DenseRetriever, dense_weight: float = 0.5):
        if not 0.0 <= dense_weight <= 1.0:
            raise ValueError("dense_weight must be between 0 and 1")
        if lexical.chunks is not dense.chunks and [c.index_text for c in lexical.chunks] != [
            c.index_text for c in dense.chunks
        ]:
            raise ValueError("lexical and dense retrievers must index the same chunks")
        self.chunks = lexical.chunks
        self.lexical, self.dense, self.dense_weight = lexical, dense, dense_weight

    def scores(self, query: str) -> np.ndarray:
        return (1 - self.dense_weight) * self.lexical.scores(query) + self.dense_weight * self.dense.scores(query)

    def search(self, query: str, top_k: int = 3) -> list[Hit]:
        scores = self.scores(query)
        order = np.argsort(-scores)[:top_k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order]


def build_retriever(chunks: list[Chunk], kind: str | None = None):
    """Factory used by the service. kind: "lexical" (default) or "dense"."""
    kind = (kind or config.retriever_kind()).lower()
    if kind == "lexical":
        return HybridRetriever(chunks)
    if kind == "dense":
        return FusionRetriever(HybridRetriever(chunks), DenseRetriever(chunks))
    raise ValueError(f'Unknown retriever "{kind}". Use "lexical" or "dense".')
