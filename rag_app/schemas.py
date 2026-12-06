"""Shared data types passed between the five modules.

Every module talks to the others only through these types, so a module can be
replaced without touching the UI or the evaluation script.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Chunk:
    """A piece of text cut out of a PDF (output of module 1)."""

    id: str
    text: str
    source: str  # file name of the PDF
    page: int  # 1-based page number
    section: str = ""  # nearest heading, if the parser found one


@dataclass
class RetrievedChunk:
    """A chunk returned for a query, with its relevance score (module 2)."""

    chunk: Chunk
    score: float


@dataclass
class Answer:
    """A synthesized answer (module 4).

    `text` cites its sources inline as [1], [2]... where the number is the
    1-based position of the chunk in the retrieved list. `citations` holds the
    ids of the chunks that were actually cited.
    """

    text: str
    citations: list[str] = field(default_factory=list)


@dataclass
class ClaimCheck:
    """One sentence of the answer checked against the document (module 3)."""

    claim: str
    supported: bool
    evidence_chunk_id: str | None = None
    score: float = 0.0


@dataclass
class Verification:
    """Result of the fact-check agent (module 3)."""

    verdict: str  # "supported" | "partial" | "unsupported"
    score: float  # share of claims supported, 0..1
    claims: list[ClaimCheck] = field(default_factory=list)


@dataclass
class StageTrace:
    """What one stage of the pipeline did, shown in the UI's agent trace."""

    name: str
    implementation: str
    seconds: float
    detail: str = ""


@dataclass
class PipelineResult:
    question: str
    retrieved: list[RetrievedChunk]
    answer: Answer
    verification: Verification
    trace: list[StageTrace] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return sum(stage.seconds for stage in self.trace)


# --- Interfaces each module has to satisfy ---------------------------------


class Parser(Protocol):
    def parse(self, pdf_path: str) -> list[Chunk]: ...


class Retriever(Protocol):
    def index(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int = 5) -> list[RetrievedChunk]: ...


class Synthesizer(Protocol):
    def synthesize(self, question: str, retrieved: list[RetrievedChunk]) -> Answer: ...


class FactChecker(Protocol):
    def check(self, answer: Answer, retrieved: list[RetrievedChunk]) -> Verification: ...
