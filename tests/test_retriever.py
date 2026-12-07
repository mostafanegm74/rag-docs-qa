import pytest

from ragqa.chunking import load_corpus
from ragqa.retriever import HybridRetriever
from tests.conftest import DOCS


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(load_corpus(DOCS))


def test_english_question_finds_the_right_section(retriever):
    top = retriever.search("What is the hotel limit per night in Cairo?", top_k=1)[0]
    assert top.chunk.source == "expenses.en"
    assert "3,500 EGP" in top.chunk.text


def test_arabic_question_finds_the_right_section(retriever):
    top = retriever.search("كم يوم يمكنني العمل فيها عن بعد في الأسبوع؟", top_k=1)[0]
    assert top.chunk.source == "remote_work.ar"


def test_arabic_spelling_variants_still_match(retriever):
    # "اجازه" (no hamza, haa) vs the document's "الإجازة" (hamza, taa marbuta)
    top = retriever.search("اجازه مرضيه", top_k=1)[0]
    assert top.chunk.source == "annual_leave.ar"
    assert top.chunk.heading == "الإجازة المرضية"


def test_results_are_sorted_by_score(retriever):
    scores = [h.score for h in retriever.search("annual leave", top_k=5)]
    assert scores == sorted(scores, reverse=True)


def test_unrelated_question_scores_low(retriever):
    assert retriever.search("How do I cook rice?", top_k=1)[0].score < 0.1


def test_invalid_construction_is_rejected():
    with pytest.raises(ValueError):
        HybridRetriever([])
    with pytest.raises(ValueError):
        HybridRetriever(load_corpus(DOCS), word_weight=1.5)
