"""RagService ties retrieval, abstention and (optional) generation together."""

from dataclasses import dataclass
from pathlib import Path

from ragqa import config
from ragqa.chunking import load_corpus
from ragqa.generator import ClaudeGenerator
from ragqa.retriever import build_retriever

NOT_FOUND = {
    "en": "I couldn't find this in the documents.",
    "ar": "لم أجد هذه المعلومة في المستندات.",
}


@dataclass
class Source:
    source: str
    heading: str
    score: float
    text: str


@dataclass
class Answer:
    question: str
    answer: str
    mode: str  # "llm" | "extractive" | "abstain"
    sources: list[Source]


def _is_arabic(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum("؀" <= c <= "ۿ" for c in letters) / len(letters) > 0.5


class RagService:
    def __init__(
        self,
        docs_dir: Path | None = None,
        generator: ClaudeGenerator | None = None,
        min_score: float | None = None,
        retriever=None,
    ):
        self.retriever = retriever or build_retriever(load_corpus(docs_dir or config.docs_dir()))
        self.generator = generator
        self.min_score = config.min_score() if min_score is None else min_score

    def ask(self, question: str, top_k: int = config.TOP_K) -> Answer:
        hits = self.retriever.search(question, top_k=top_k)
        if not hits or hits[0].score < self.min_score:
            lang = "ar" if _is_arabic(question) else "en"
            return Answer(question, NOT_FOUND[lang], "abstain", [])

        sources = [Source(h.chunk.source, h.chunk.heading, round(h.score, 4), h.chunk.text) for h in hits]
        if self.generator is not None:
            return Answer(question, self.generator.generate(question, hits), "llm", sources)
        return Answer(question, hits[0].chunk.text, "extractive", sources)
