import pytest

from ragqa.chunking import load_corpus, split_markdown

DOC = """# My Policy

## First
Alpha text here.

## Second
Beta text
on two lines.

## Empty
"""


def test_one_chunk_per_section_with_title_and_heading():
    chunks = split_markdown(DOC, "policy")
    assert [c.heading for c in chunks] == ["First", "Second"]  # empty section skipped
    assert all(c.title == "My Policy" and c.source == "policy" for c in chunks)
    assert chunks[1].text == "Beta text on two lines."


def test_index_text_carries_title_and_heading_context():
    chunk = split_markdown(DOC, "policy")[0]
    assert "My Policy" in chunk.index_text and "First" in chunk.index_text


def test_long_sections_are_windowed_without_losing_words():
    words = [f"word{i}" for i in range(40)]
    doc = "# T\n\n## Long\n" + " ".join(words)
    chunks = split_markdown(doc, "long", max_chars=60, overlap=10)

    assert len(chunks) > 1
    assert all(len(c.text) <= 60 for c in chunks)
    covered = {w for c in chunks for w in c.text.split()}
    assert set(words) <= covered


def test_load_corpus_reads_markdown_files(tmp_path):
    (tmp_path / "a.md").write_text(DOC, encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("x", encoding="utf-8")
    assert {c.source for c in load_corpus(tmp_path)} == {"a"}


def test_load_corpus_fails_loudly_on_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)
