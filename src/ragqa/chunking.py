"""Load markdown documents and split them into searchable chunks."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    source: str  # file stem, e.g. "annual_leave.en"
    title: str  # document title (first "# " line)
    heading: str  # section heading ("## ...")
    text: str  # section body

    @property
    def index_text(self) -> str:
        """What the retriever indexes: title and heading give each chunk its context."""
        return f"{self.title}. {self.heading}. {self.text}"


def _window(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split overly long text into overlapping windows on word boundaries."""
    if len(text) <= max_chars:
        return [text]
    words, pieces, current = text.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > max_chars:
            pieces.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail.split(" ", 1)[-1] + " " + word).strip()
        else:
            current = f"{current} {word}".strip()
    if current:
        pieces.append(current)
    return pieces


def split_markdown(text: str, source: str, max_chars: int = 700, overlap: int = 100) -> list[Chunk]:
    """One chunk per "## " section; sections longer than max_chars are windowed."""
    title, heading, body, sections = source, "", [], []
    for line in text.splitlines():
        if line.startswith("# ") and title == source:
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((heading, " ".join(body).strip()))
            heading, body = line[3:].strip(), []
        else:
            body.append(line.strip())
    sections.append((heading, " ".join(body).strip()))

    chunks = []
    for sec_heading, sec_text in sections:
        if not sec_text:
            continue
        for piece in _window(sec_text, max_chars, overlap):
            chunks.append(Chunk(source=source, title=title, heading=sec_heading, text=piece))
    return chunks


def load_corpus(docs_dir: Path, max_chars: int = 700, overlap: int = 100) -> list[Chunk]:
    paths = sorted(p for p in Path(docs_dir).glob("*") if p.suffix in {".md", ".txt"})
    if not paths:
        raise FileNotFoundError(f"No .md or .txt documents found in {docs_dir}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks += split_markdown(path.read_text(encoding="utf-8"), path.stem, max_chars, overlap)
    return chunks
