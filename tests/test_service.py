from ragqa.service import RagService
from tests.conftest import DOCS


class FakeGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, hits):
        self.calls.append((question, hits))
        return "generated answer [1]"


def test_extractive_mode_returns_best_passage_with_sources(service):
    answer = service.ask("When are approved expense claims paid?")
    assert answer.mode == "extractive"
    assert "25th" in answer.answer
    assert answer.sources[0].source == "expenses.en"
    assert len(answer.sources) == 3


def test_abstains_in_the_language_of_the_question(service):
    en = service.ask("What is the capital of France?")
    ar = service.ask("ما هي عاصمة فرنسا؟")
    assert en.mode == ar.mode == "abstain"
    assert en.sources == ar.sources == []
    assert "couldn't find" in en.answer
    assert "لم أجد" in ar.answer


def test_uses_generator_when_available():
    fake = FakeGenerator()
    svc = RagService(docs_dir=DOCS, generator=fake, min_score=0.10)
    answer = svc.ask("How long is the probation period?", top_k=2)

    assert answer.mode == "llm" and answer.answer == "generated answer [1]"
    question, hits = fake.calls[0]
    assert question == "How long is the probation period?" and len(hits) == 2


def test_generator_is_not_called_when_abstaining():
    fake = FakeGenerator()
    RagService(docs_dir=DOCS, generator=fake, min_score=0.10).ask("How do I cook rice?")
    assert fake.calls == []
