from types import SimpleNamespace

from ragqa.chunking import Chunk
from ragqa.generator import SYSTEM_PROMPT, ClaudeGenerator, build_prompt, default_generator
from ragqa.retriever import Hit

HITS = [
    Hit(Chunk("leave.en", "Leave", "Annual leave", "21 working days per year."), 0.9),
    Hit(Chunk("leave.en", "Leave", "Carry-over", "5 days carry over."), 0.5),
]


class FakeClient:
    def __init__(self):
        self.kwargs = None
        self.messages = self

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="21 days [1]"), SimpleNamespace(type="other")]
        )


def test_prompt_numbers_the_passages_and_ends_with_the_question():
    prompt = build_prompt("How many days?", HITS)
    assert "[1] (Annual leave) 21 working days per year." in prompt
    assert "[2] (Carry-over)" in prompt
    assert prompt.endswith("Question: How many days?")


def test_generator_sends_grounding_prompt_and_returns_text():
    client = FakeClient()
    text = ClaudeGenerator(model="test-model", client=client).generate("How many days?", HITS)

    assert text == "21 days [1]"
    assert client.kwargs["model"] == "test-model"
    assert client.kwargs["system"] == SYSTEM_PROMPT
    assert "ONLY the numbered passages" in SYSTEM_PROMPT
    assert "21 working days" in client.kwargs["messages"][0]["content"]


def test_no_api_key_means_no_generator(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert default_generator() is None
