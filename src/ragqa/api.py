"""FastAPI service: POST /ask answers a question from the indexed documents."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ragqa import __version__
from ragqa.generator import default_generator
from ragqa.service import RagService

app = FastAPI(
    title="RAG Docs Q&A",
    version=__version__,
    description="Ask questions in Arabic or English about the indexed documents.",
)


STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class SourceOut(BaseModel):
    source: str
    heading: str
    score: float
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    mode: str = Field(description="llm, extractive or abstain")
    sources: list[SourceOut]


@lru_cache(maxsize=1)
def get_service() -> RagService:
    return RagService(generator=default_generator())


Service = Annotated[RagService, Depends(get_service)]


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """A single-page UI for trying the service in a browser."""
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/health")
def health(service: Service) -> dict:
    return {
        "status": "ok",
        "chunks": len(service.retriever.chunks),
        "llm_enabled": service.generator is not None,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, service: Service) -> AskResponse:
    answer = service.ask(request.question, top_k=request.top_k)
    return AskResponse(
        question=answer.question,
        answer=answer.answer,
        mode=answer.mode,
        sources=[SourceOut(**vars(s)) for s in answer.sources],
    )
